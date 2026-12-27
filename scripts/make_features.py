"""Build the training and validation features for every reservoir whose exports are downloaded.

    python scripts/make_features.py

Needs data/GROWL_Timeseries.zip and the export folders in data/. Writes data/features/train.pkl
and data/features/validate.pkl. The test period is not loaded.

For the final test only, --open-test reads the 2024-2025 gauge data and writes test.pkl instead.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CONFIG  # noqa: E402
from src.data.growl_loader import load_level  # noqa: E402
from src.data.satellite import is_exported, load_reservoir  # noqa: E402
from src.features.build_features import MODELS, ReservoirFeatures  # noqa: E402
from src.features.masking import make_gaps  # noqa: E402

OUTPUT_DIR = ROOT / "data" / "features"
BASELINES = ["persistence", "linear", "seasonal"]


def build_reservoir(info, splits=("train", "validate"), check_radar=True):
    level = load_level(info["res_id"], last_day=CONFIG["periods"][splits[-1]][1])
    builder = ReservoirFeatures(level, *load_reservoir(info["res_id"], check_radar), info)
    parts = []
    for number, gap in enumerate(make_gaps(level, info["res_id"], splits).itertuples()):
        rows = builder.build(gap)
        if gap.split == "train":
            step = CONFIG["train_day_step"]
            rows = rows[number % step :: step]
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--open-test", action="store_true", help="build the test period only")
    splits = ("test",) if parser.parse_args().open_test else ("train", "validate")
    cohort = pd.read_csv(ROOT / "data" / "cohort_reservoirs.csv")
    ready = cohort.res_id.map(is_exported)
    if not ready.all():
        print(f"Exports missing for {(~ready).sum()} of {len(cohort)} reservoirs:")
        print(" ".join(map(str, cohort.res_id[~ready])), "\n")
    if not ready.any():
        sys.exit("Nothing to build.")

    infos = cohort[ready].to_dict("records")
    with ProcessPoolExecutor(4) as pool:
        table = pd.concat(pool.map(partial(build_reservoir, splits=splits), infos))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, rows in table.groupby("split"):
        rows.reset_index(drop=True).to_pickle(OUTPUT_DIR / f"{split}.pkl")

    gaps = table.drop_duplicates(["res_id", "split", "gap_length", "start"])
    counts = gaps.groupby(["split", "gap_length", "res_id"]).size().groupby(["split", "gap_length"])
    print("Gaps per reservoir")
    print(counts.agg(["count", "min", "median", "max"]).rename(columns={"count": "reservoirs"}))
    print("\nRows:", table.groupby("split").size().to_dict())

    missing = table[MODELS["M4"]].isna().groupby(table["split"]).mean().T
    print("\nShare of values missing")
    print(missing[missing.max(axis=1) > 0].round(3).to_string())

    if splits == ("test",):
        return  # Errors on the test period come only from final_test.py.
    # Error per reservoir, then the median, as in PLAN.md.
    valid = table[table["split"] == "validate"]
    squared = valid[BASELINES].sub(valid["level"], axis=0) ** 2
    rmse = np.sqrt(squared.groupby([valid["gap_length"], valid["res_id"]]).mean())
    print("\nBaseline RMSE on 2023, median across reservoirs (standard deviations)")
    print(rmse.groupby("gap_length").median().round(2).to_string())


if __name__ == "__main__":
    main()
