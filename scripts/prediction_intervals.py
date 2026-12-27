"""90% prediction intervals around M4. Exploratory: done after the final test.

    python scripts/prediction_intervals.py tune        # number of trees, on 2023
    python scripts/prediction_intervals.py predict     # both ends, all periods; shows no scores
    python scripts/prediction_intervals.py calibrate   # 2023 only; writes configs/interval_model.json
    python scripts/prediction_intervals.py report      # scores 2024-2025; writes results/interval_*.csv

Needs the feature tables and the saved M4 predictions of final_test.py. M4 itself is unchanged.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import final_test  # noqa: E402
from src.config import CONFIG  # noqa: E402
from src.evaluation.metrics import basin_bootstrap, tuning_score  # noqa: E402
from src.features.masking import basin_folds  # noqa: E402
from src.models import ablation, intervals  # noqa: E402

OUT = ROOT / "data" / "results" / "intervals"
FROZEN_PATH = ROOT / "configs" / "interval_model.json"
PRIMARY, SEED = CONFIG["primary_gap_length"], CONFIG["seed"]
PERIODS = ["validate", "test"]


def quantile_settings(end):
    """M4's settings with a quantile loss."""
    settings = dict(final_test.FROZEN["settings"]["M4"])
    trees = settings.pop("trees")
    return {**settings, "objective": "quantile", "alpha": intervals.QUANTILES[end]}, trees


def tune(ends, threads):
    """Loss on 2023 after every tree_step trees, for the primary gap length."""
    OUT.mkdir(parents=True, exist_ok=True)
    train, rows = final_test.load("train"), final_test.load("validate")
    rows = rows[rows["gap_length"] == PRIMARY]
    features, step = ablation.feature_names("M4"), CONFIG["tuning"]["tree_step"]
    truth, matrix = rows["level"].to_numpy(float), rows[features].to_numpy("float32")
    for end in ends:
        settings, trees = quantile_settings(end)
        booster = ablation.fit(train, features, settings, trees, SEED, threads)
        total, losses = rows[settings["base"]].to_numpy(float), {}
        for start in range(0, trees, step):
            total = total + booster.predict(matrix, start_iteration=start, num_iteration=step)
            loss = intervals.pinball(truth, total, intervals.QUANTILES[end])
            losses[start + step] = tuning_score(intervals.group_mean(rows, loss))
        pd.Series(losses, name="loss").rename_axis("trees").to_csv(OUT / f"tuning_{end}.csv")


def chosen_trees():
    """One number of trees for both ends: the frozen one, or the best on 2023 before freezing."""
    if FROZEN_PATH.exists():
        return json.loads(FROZEN_PATH.read_text())["trees"]
    losses = [pd.read_csv(OUT / f"tuning_{end}.csv", index_col="trees") for end in intervals.QUANTILES]
    return int(sum(losses)["loss"].idxmin())


def predict(ends, splits, threads):
    train, tables = final_test.load("train"), [final_test.load(p) for p in PERIODS]
    trees = chosen_trees()
    for end in ends:
        settings, _ = quantile_settings(end)
        # final_test.predict_split trains the folds. It looks its settings up by model name.
        final_test.FROZEN = {"settings": {"M4": {**settings, "trees": trees}}}
        for split in splits:
            results = final_test.predict_split("M4", split, train, tables, threads)
            for period, values in zip(PERIODS, results):
                (OUT / period).mkdir(parents=True, exist_ok=True)
                np.save(OUT / period / f"{split}_{end}.npy", values)
            print(split, end, "saved", flush=True)


def load_period(period, split):
    """Rows, M4's estimate and the two uncalibrated ends."""
    middle = np.load(final_test.RESULTS / period / f"{split}_M4.npy")
    ends = [np.load(OUT / period / f"{split}_{end}.npy") for end in intervals.QUANTILES]
    return final_test.load(period), middle, *ends


def scores(rows, low, high):
    """Coverage, width and interval score for each gap length and reservoir."""
    truth = rows["level"].to_numpy(float)
    return pd.DataFrame(
        {
            "coverage": intervals.group_mean(rows, (truth >= low) & (truth <= high)),
            "width": intervals.group_mean(rows, high - low),
            "score": intervals.group_mean(rows, intervals.interval_score(truth, low, high)),
        }
    )


def cross_calibrated(method, rows, middle, low, high, folds):
    """Ranges for 2023, each reservoir calibrated on other river basins."""
    fold, ends = rows["res_id"].map(folds).to_numpy(), np.empty((2, len(rows)))
    for number in np.unique(fold):
        inside = fold == number
        shifts = intervals.calibrate(
            method, rows[~inside], middle[~inside], low[~inside], high[~inside]
        )
        ends[:, inside] = intervals.apply(
            method, shifts, rows[inside], middle[inside], low[inside], high[inside]
        )
    return ends


def calibrate():
    if FROZEN_PATH.exists():
        sys.exit(f"{FROZEN_PATH} already exists.")
    folds, tried = basin_folds(final_test.cohort_info()), {}
    data = {split: load_period("validate", split) for split in final_test.SPLITS}
    for method in intervals.METHODS:
        rows = data["temporal"][0]
        result = scores(rows, *cross_calibrated(method, *data["temporal"], folds))
        tried[method] = tuning_score(result["score"].loc[PRIMARY])
        print(f"\n{method}: score {tried[method]:.4f}\n",
              result.groupby("gap_length")[["coverage", "width"]].agg(["mean", "median"]).round(3))
    best = min(tried, key=tried.get)
    shifts = {
        method: {split: intervals.calibrate(method, *data[split]) for split in data}
        for method in dict.fromkeys([best, "fixed"])
    }
    frozen = {"coverage": intervals.COVERAGE, "trees": chosen_trees(), "method": best, "shifts": shifts}
    FROZEN_PATH.write_text(json.dumps(frozen, indent=2) + "\n")
    print("\nChosen:", best)


def final_ranges(period, split, method=None):
    """Rows and the calibrated ends, with the frozen settings."""
    frozen = json.loads(FROZEN_PATH.read_text())
    method = method or frozen["method"]
    shifts = {int(n): shift for n, shift in frozen["shifts"][method][split].items()}
    rows, *ends = load_period(period, split)
    return rows, *intervals.apply(method, shifts, rows, *ends)


def report():
    basins, lines, every = final_test.cohort_info()["basin"], [], {}
    for split in final_test.SPLITS:
        for method in json.loads(FROZEN_PATH.read_text())["shifts"]:
            result = every[split, method] = scores(*final_ranges("test", split, method))
            for length in CONFIG["gap_lengths"]:
                part = result.loc[length]
                low, high = basin_bootstrap(
                    part["coverage"], basins, CONFIG["bootstrap_samples"], SEED, np.mean
                )
                lines.append(
                    {
                        "split": split, "method": method, "gap_length": length,
                        "coverage": part["coverage"].mean(), "low": low, "high": high,
                        "reservoirs_below_80": (part["coverage"] < 0.8).sum(),
                        "median_width": part["width"].median(),
                        "median_score": part["score"].median(),
                        "log_score": tuning_score(part["score"]), "reservoirs": len(part),
                    }
                )
    summary = pd.DataFrame(lines).round(4)
    print(summary.to_string(index=False))
    summary.to_csv(ROOT / "results" / "interval_summary.csv", index=False)
    pd.concat(every, names=["split", "method"]).round(4).to_csv(
        ROOT / "results" / "interval_reservoirs.csv"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["tune", "predict", "calibrate", "report"])
    ends = list(intervals.QUANTILES)
    parser.add_argument("--ends", nargs="+", choices=ends, default=ends)
    parser.add_argument(
        "--splits", nargs="+", choices=final_test.SPLITS, default=final_test.SPLITS
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "tune":
        tune(args.ends, args.threads)
    elif args.command == "predict":
        predict(args.ends, args.splits, args.threads)
    elif args.command == "calibrate":
        calibrate()
    else:
        report()


if __name__ == "__main__":
    main()
