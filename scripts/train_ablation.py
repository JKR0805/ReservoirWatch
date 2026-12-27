"""Train models M1-M4 and score them on 2023. The test period is not available here.

    python scripts/train_ablation.py pack            # data/features/*.pkl to portable *.npz
    python scripts/train_ablation.py time            # time the slowest settings
    python scripts/train_ablation.py tune            # search each model's settings on 2023
    python scripts/train_ablation.py compare         # score all methods on 2023

--data and --out change the folders. tune takes --models, so each model can
run on its own machine.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CONFIG  # noqa: E402
from src.evaluation.metrics import basin_bootstrap, reservoir_scores, skill  # noqa: E402
from src.features.build_features import MODELS  # noqa: E402
from src.models import ablation  # noqa: E402

BASELINES = ["persistence", "linear", "seasonal"]
PRIMARY = CONFIG["primary_gap_length"]


def pack(folder):
    for split in ("train", "validate"):
        table = pd.read_pickle(folder / f"{split}.pkl")
        ablation.save_table(table, folder / f"{split}.npz")
        print(split, len(table), "rows")


def load(folder):
    """Both tables. Prints counts and baseline errors to compare with make_features.py."""
    train, validate = (ablation.load_table(folder / f"{s}.npz") for s in ("train", "validate"))
    first, last = CONFIG["periods"]["validate"]
    if not validate["date"].between(first, last).all() or train["date"].max() >= pd.Timestamp(first):
        raise ValueError("a table holds days outside its period")
    print("numpy", np.__version__, "pandas", pd.__version__, "lightgbm", lgb.__version__)
    print("Rows:", len(train), len(validate), " reservoirs:", validate["res_id"].nunique())
    errors = {name: ablation.group_rmse(validate, validate[name]) for name in BASELINES}
    print(pd.DataFrame(errors).groupby("gap_length").median().round(4).to_string(), flush=True)
    return train, validate


def time_slowest(train, validate, threads):
    """Seconds for M4 with the largest trees, so other settings should take less."""
    space = CONFIG["tuning"]["space"]
    settings = {
        "base": "linear", "objective": "huber", "num_leaves": max(space["num_leaves"]),
        "min_data_in_leaf": min(space["min_data_in_leaf"]),
        "feature_fraction": max(space["feature_fraction"]), "lambda_l2": 0,
    }
    features, trees = ablation.feature_names("M4"), CONFIG["tuning"]["max_trees"]
    start = time.perf_counter()
    booster = ablation.fit(train, features, settings, trees, CONFIG["seed"], threads)
    trained = time.perf_counter()
    ablation.score_by_trees(booster, validate, features, settings["base"])  # Not shown on purpose.
    return {
        "threads": threads, "trees": trees, "train_seconds": round(trained - start, 1),
        "score_seconds": round(time.perf_counter() - trained, 1),
    }


def tune_model(model, train, validate, threads, out):
    """Search one model's settings, then average its final seeds. Saves files for compare."""
    trials = ablation.tune(model, train, validate, threads)
    best = trials.loc[trials["score"].idxmin()]
    settings = {name: best[name] for name in CONFIG["tuning"]["space"]}
    settings = {k: v.item() if hasattr(v, "item") else v for k, v in settings.items()}
    features, trees, runs = ablation.feature_names(model), int(best["trees"]), []
    for seed in range(CONFIG["tuning"]["final_seeds"]):
        booster = ablation.fit(train, features, settings, trees, CONFIG["seed"] + seed, threads)
        runs.append(ablation.predict(booster, validate, features, settings["base"]))
    trials.to_csv(out / f"tuning_{model}.csv", index=False)
    np.save(out / f"predictions_{model}.npy", np.mean(runs, axis=0))
    (out / f"chosen_{model}.json").write_text(json.dumps({**settings, "trees": trees}))


def compare(validate, out):
    """Score every method on 2023 from the files of tune_model."""
    predictions = {name: validate[name].to_numpy(float) for name in BASELINES}
    predictions |= {model: np.load(out / f"predictions_{model}.npy") for model in MODELS}
    chosen = {m: json.loads((out / f"chosen_{m}.json").read_text()) for m in MODELS}
    scores = pd.concat(
        {name: reservoir_scores(validate, p) for name, p in predictions.items()}, names=["method"]
    )
    scores.to_csv(out / "validation_scores.csv")
    medians = scores["rmse"].groupby(["method", "gap_length"]).median().unstack()
    candidates = [*BASELINES, "M1", "M2"]
    reference = medians.loc[candidates, PRIMARY].idxmin()
    summary = {"settings": chosen, "reference": reference}
    (out / "chosen.json").write_text(json.dumps(summary, indent=2))
    print("\nMedian RMSE on 2023\n", medians.round(4).to_string())
    print("\nReference method:", reference)

    cohort = pd.read_csv(ROOT / "data" / "cohort_reservoirs.csv").set_index("res_id")
    for other in dict.fromkeys([reference, "M2"]):
        for length in CONFIG["gap_lengths"]:
            rmse = scores["rmse"].xs(length, level="gap_length")
            gain = skill(rmse["M4"], rmse[other])
            low, high = basin_bootstrap(
                gain, cohort["basin"], CONFIG["bootstrap_samples"], CONFIG["seed"]
            )
            print(f"M4 against {other}, {length} days: median skill {gain.median():.3f} "
                  f"({low:.3f} to {high:.3f}), better at {(gain > 0).sum()} of {len(gain)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["pack", "time", "tune", "compare"])
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "features")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "results")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "pack":
        return pack(args.data)
    train, validate = load(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "time":
        result = time_slowest(train, validate, args.threads)
        (args.out / "timing.json").write_text(json.dumps(result))
        print(result)
    if args.command == "tune":
        for model in args.models:
            tune_model(model, train, validate, args.threads, args.out)
    if args.command == "compare":
        compare(validate, args.out)


if __name__ == "__main__":
    main()
