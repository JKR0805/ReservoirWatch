"""Score the frozen models of configs/final_models.json. Rehearse on 2023, then test once.

Rehearsal:
    python scripts/final_test.py predict
    python scripts/final_test.py report

The real test, once:
    python scripts/make_features.py --open-test
    python scripts/final_test.py predict --period test
    python scripts/final_test.py report --period test

Two splits, both trained on 2017-2022:
- temporal: trained on all reservoirs
- new_reservoirs: five folds by river basin, each predicted by models that never saw its basin

predict saves one file per model and split, so it can be stopped and continued. For the test it
first checks that the retrained models repeat their rehearsal predictions, and it never replaces
test predictions.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CONFIG  # noqa: E402
from src.evaluation.metrics import basin_bootstrap, reservoir_scores, skill  # noqa: E402
from src.features.build_features import MODELS  # noqa: E402
from src.features.masking import basin_folds  # noqa: E402
from src.models import ablation  # noqa: E402

FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "data" / "results" / "final"
FROZEN = json.loads((ROOT / "configs" / "final_models.json").read_text())
BASELINES = ["persistence", "linear", "seasonal"]
SPLITS = ["temporal", "new_reservoirs"]


def load(split):
    path = FEATURES / f"{split}.npz"
    if not path.exists():
        # Categories are lost in the npz, so it is always made from the pickle.
        ablation.save_table(pd.read_pickle(path.with_suffix(".pkl")), path)
    table = ablation.load_table(path)
    if not table["date"].between(*CONFIG["periods"][split]).all():
        raise ValueError(f"{split} holds days outside its period")
    return table


def cohort_info():
    return pd.read_csv(ROOT / "data" / "cohort_reservoirs.csv").set_index("res_id")


def seed_average(model, train, tables, threads):
    """Predictions of the frozen model for each table, averaged over its seeds."""
    settings = dict(FROZEN["settings"][model])
    trees, features = settings.pop("trees"), ablation.feature_names(model)
    totals = [0.0] * len(tables)
    for seed in range(CONFIG["tuning"]["final_seeds"]):
        booster = ablation.fit(train, features, settings, trees, CONFIG["seed"] + seed, threads)
        for number, table in enumerate(tables):
            totals[number] = totals[number] + ablation.predict(
                booster, table, features, settings["base"]
            )
    return [total / CONFIG["tuning"]["final_seeds"] for total in totals]


def predict_split(model, split, train, tables, threads):
    if split == "temporal":
        return seed_average(model, train, tables, threads)
    folds = basin_folds(cohort_info())
    results = [np.full(len(table), np.nan) for table in tables]
    for fold in sorted(folds.unique()):
        inside = [table["res_id"].map(folds).to_numpy() == fold for table in tables]
        parts = [table[mask] for table, mask in zip(tables, inside)]
        others = train[train["res_id"].map(folds) != fold]
        for result, mask, values in zip(
            results, inside, seed_average(model, others, parts, threads)
        ):
            result[mask] = values
    if any(np.isnan(result).any() for result in results):
        raise ValueError("some rows were not predicted")
    return results


def predict(period, models, splits, threads):
    names = ["validate"] if period == "validate" else ["validate", "test"]
    train, tables = load("train"), [load(name) for name in names]
    for name in names:
        (RESULTS / name).mkdir(parents=True, exist_ok=True)
    for split in splits:
        for model in models:
            file = f"{split}_{model}.npy"
            if (RESULTS / period / file).exists():
                print(f"{period} {split} {model}: already done", flush=True)
                continue
            rehearsal = RESULTS / "validate" / file
            if period == "test" and not rehearsal.exists():
                sys.exit(f"Rehearse {split} {model} on 2023 first.")
            results = predict_split(model, split, train, tables, threads)
            if period == "test" and not np.allclose(results[0], np.load(rehearsal), atol=1e-6):
                sys.exit(f"{split} {model} does not repeat its rehearsal. Nothing saved.")
            np.save(RESULTS / period / file, results[-1])
            print(f"{period} {split} {model}: saved", flush=True)


def report(period):
    """Every number PLAN.md asks for, printed and saved as CSV files."""
    table, basins, reference = load(period), cohort_info()["basin"], FROZEN["reference"]
    lines = []
    for split in SPLITS:
        predictions = {name: table[name].to_numpy(float) for name in BASELINES}
        for model in MODELS:
            predictions[model] = np.load(RESULTS / period / f"{split}_{model}.npy")
        scores = pd.concat(
            {name: reservoir_scores(table, p) for name, p in predictions.items()},
            names=["method"],
        )
        scores.to_csv(RESULTS / period / f"{split}_scores.csv")
        medians = scores.groupby(["gap_length", "method"]).median()
        print(f"\n=== {split}, {period} period: medians over reservoirs\n", medians.round(3))
        for better, base in dict.fromkeys([("M4", reference), ("M4", "M2"), ("M4", "linear")]):
            for length in CONFIG["gap_lengths"]:
                rmse = scores["rmse"].xs(length, level="gap_length")
                gain = skill(rmse[better], rmse[base])
                low, high = basin_bootstrap(
                    gain, basins, CONFIG["bootstrap_samples"], CONFIG["seed"]
                )
                lines.append(
                    {
                        "split": split, "method": better, "against": base, "gap_length": length,
                        "median_skill": gain.median(), "low": low, "high": high,
                        "improved": (gain > 0).mean(), "reservoirs": len(gain),
                    }
                )
    summary = pd.DataFrame(lines)
    summary.to_csv(RESULTS / period / "summary.csv", index=False)
    print("\n", summary.round(3).to_string(index=False))
    headline = summary.iloc[CONFIG["gap_lengths"].index(CONFIG["primary_gap_length"])]
    verdict = "satellite data helps" if headline["low"] > 0 else "inconclusive or null"
    print(f"\nHeadline: {headline['median_skill']:.3f} ({headline['low']:.3f} to "
          f"{headline['high']:.3f}), so by the rule in PLAN.md: {verdict}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["predict", "report"])
    parser.add_argument("--period", choices=["validate", "test"], default="validate")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.command == "predict":
        predict(args.period, args.models, args.splits, args.threads)
    else:
        report(args.period)


if __name__ == "__main__":
    main()
