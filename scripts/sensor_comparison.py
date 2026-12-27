"""Compare radar and optical water area. Exploratory: done after the final test.

    python scripts/sensor_comparison.py features              # radar cleaned without optical data
    python scripts/sensor_comparison.py tune                  # 2023, same search as M1-M4
    python scripts/sensor_comparison.py freeze                # writes configs/sensor_models.json
    python scripts/sensor_comparison.py predict               # rehearsal on 2023
    python scripts/sensor_comparison.py features --period test
    python scripts/sensor_comparison.py predict --period test
    python scripts/sensor_comparison.py report --period test  # writes results/sensor_*.csv

M4_radar and M4_optical are M4 with one sensor taken out. M4's radar cleaning drops orbits that
disagree with optical data, so M4_radar gets its own features, cleaned without that step.
Needs the feature tables and the saved M2 and M4 predictions of final_test.py. tune and predict
take --models, so each model can run separately.
"""

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import final_test  # noqa: E402
import train_ablation  # noqa: E402
from make_features import build_reservoir  # noqa: E402
from src.config import CONFIG  # noqa: E402
from src.data.gee_extract import unreliable_orbits  # noqa: E402
from src.data.satellite import load_export  # noqa: E402
from src.evaluation.metrics import basin_bootstrap, skill  # noqa: E402
from src.features.build_features import SENSOR_MODELS  # noqa: E402
from src.models import ablation  # noqa: E402

FEATURES = ROOT / "data" / "features"
FOLDERS = {"M4_radar": FEATURES / "radar_only", "M4_optical": FEATURES}
RESULTS = ROOT / "data" / "results"
OUT = RESULTS / "sensors"
FROZEN_PATH = ROOT / "configs" / "sensor_models.json"
# Fixed before any 2024-2025 score was seen. See Section 5 of docs/PLAN.md.
COMPARISONS = [
    ("M4", "M4_optical"), ("M4", "M4_radar"), ("M4_optical", "M2"), ("M4_radar", "M2"),
]


def replace_radar(arrays, new):
    """Put one reservoir's new radar columns into a table. Everything else must be unchanged."""
    rows = np.isin(arrays["res_id"], np.unique(new["res_id"]))
    for name, values in new.items():
        if name.startswith("radar_"):
            arrays[name][rows] = values
        else:
            np.testing.assert_array_equal(arrays[name][rows], values, err_msg=name)


def make_radar_only(splits):
    """Copy the feature tables, rebuilding reservoirs whose radar the optical data changed."""
    tables = {}
    for split in splits:
        with np.load(FEATURES / f"{split}.npz", allow_pickle=False) as stored:
            tables[split] = dict(stored)
    for info in final_test.cohort_info().reset_index().to_dict("records"):
        radar, optical = (load_export(s, info["res_id"]) for s in ("sentinel1", "sentinel2"))
        if not unreliable_orbits(radar.sort_values("date"), optical):
            continue
        print("Rebuilding", info["res_id"], flush=True)
        for split, rows in build_reservoir(info, splits, check_radar=False).groupby("split"):
            packed = io.BytesIO()
            ablation.save_table(rows, packed)
            packed.seek(0)
            with np.load(packed, allow_pickle=False) as new:
                replace_radar(tables[split], dict(new))
    FOLDERS["M4_radar"].mkdir(parents=True, exist_ok=True)
    for split, arrays in tables.items():
        np.savez_compressed(FOLDERS["M4_radar"] / f"{split}.npz", **arrays)


def tune(models, threads):
    OUT.mkdir(parents=True, exist_ok=True)
    for model in models:
        train, validate = train_ablation.load(FOLDERS[model])
        train_ablation.tune_model(model, train, validate, threads, OUT)


def freeze():
    if FROZEN_PATH.exists():
        sys.exit(f"{FROZEN_PATH} already exists.")
    chosen = {m: json.loads((OUT / f"chosen_{m}.json").read_text()) for m in SENSOR_MODELS}
    FROZEN_PATH.write_text(json.dumps({"settings": chosen}, indent=2) + "\n")


def predict(period, models, splits, threads):
    """final_test.predict, with its rehearsal check, on this comparison's files."""
    final_test.FROZEN = json.loads(FROZEN_PATH.read_text())
    final_test.RESULTS = OUT
    for model in models:
        final_test.FEATURES = FOLDERS[model]
        final_test.predict(period, [model], splits, threads)


def report(period):
    with np.load(FEATURES / f"{period}.npz", allow_pickle=False) as stored:
        table = pd.DataFrame({k: stored[k] for k in ("res_id", "gap_length", "level")})
    basins, lines, medians = final_test.cohort_info()["basin"], [], {}
    for split in final_test.SPLITS:
        rmse = {}
        for model in ("M2", *SENSOR_MODELS, "M4"):
            folder = OUT if model in SENSOR_MODELS else RESULTS / "final"
            rmse[model] = ablation.group_rmse(
                table, np.load(folder / period / f"{split}_{model}.npy")
            )
        medians[split] = pd.DataFrame(rmse).groupby("gap_length").median()
        for better, base in COMPARISONS:
            for length in CONFIG["gap_lengths"]:
                gain = skill(rmse[better][length], rmse[base][length])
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
    medians = pd.concat(medians, names=["split"])
    summary = pd.DataFrame(lines)
    print("Median RMSE\n", medians.round(3), "\n\n", summary.round(3).to_string(index=False))
    # Only test results are published.
    folder = ROOT / "results" if period == "test" else OUT
    medians.round(4).to_csv(folder / "sensor_rmse.csv")
    summary.round(4).to_csv(folder / "sensor_comparison.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["features", "tune", "freeze", "predict", "report"])
    parser.add_argument("--period", choices=["validate", "test"], default="validate")
    parser.add_argument(
        "--models", nargs="+", choices=list(SENSOR_MODELS), default=list(SENSOR_MODELS)
    )
    parser.add_argument(
        "--splits", nargs="+", choices=final_test.SPLITS, default=final_test.SPLITS
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "features":
        make_radar_only(("test",) if args.period == "test" else ("train", "validate"))
    elif args.command == "tune":
        tune(args.models, args.threads)
    elif args.command == "freeze":
        freeze()
    elif args.command == "predict":
        predict(args.period, args.models, args.splits, args.threads)
    else:
        report(args.period)


if __name__ == "__main__":
    main()
