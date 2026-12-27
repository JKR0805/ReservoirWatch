"""Write the data behind the web page in docs/: test-period levels, predictions and water area.

    python scripts/export_dashboard.py

Run after final_test.py and prediction_intervals.py. The page only shows saved predictions; nothing is computed online.
Gauge levels come from GROWL (CC BY 4.0), which the page credits.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import final_test  # noqa: E402
import prediction_intervals  # noqa: E402
from src.config import CONFIG  # noqa: E402
from src.data.growl_loader import load_level  # noqa: E402
from src.data.satellite import load_reservoir  # noqa: E402
from src.evaluation.metrics import skill  # noqa: E402
from src.models.ablation import group_rmse  # noqa: E402

OUT = ROOT / "docs" / "data"
METHODS = ["linear", "M2", "M4"]
RANGE = ["low", "high"]  # Ends of the 90% range around M4.
NAMES = {  # Gauge names that no rule tidies.
    377: "Priest Lake at Outlet near Coolin, ID",
    1451: "Lake Tuscaloosa near Tuscaloosa, AL",
    1703: "Lake Hopatcong at Landing, NJ",
    3803: "Myponga Reservoir",
    3993: "Lake Jindabyne",
    4006: "Corin Reservoir",
}
FIRST, LAST = CONFIG["periods"]["test"]


def clean_name(name):
    """Readable form of a gauge name, such as "Lake Mendota at Madison, WI"."""
    name = re.sub(r"\s+", " ", name).strip()
    head, comma, tail = name.partition(",")
    letters = [c for c in head if c.isalpha()]
    if sum(c.isupper() for c in letters) > 0.6 * len(letters):
        head = head.title().replace("'S", "'s")
    head = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", head)
    for pattern, word in ((r"\b(nr|near)\b", "near"), (r"\bat\b", "at"), (r"\bres\.", "Reservoir"),
                          (r"\blk\b", "Lake"), (r"\bing\. ", "")):
        head = re.sub(pattern, word, head, flags=re.IGNORECASE)
    return head + comma + tail


def numbers(values, digits):
    return [None if not np.isfinite(v) else round(float(v), digits) for v in values]


def outages(rows, digits):
    """Every simulated outage of one reservoir and length. Days without a reading are null."""
    result = []
    for start, gap in rows.groupby("start"):
        days = pd.date_range(start, periods=int(gap["gap_length"].iloc[0]))
        gap = gap.set_index("date")
        metres = {
            m: gap[m] * gap["level_std"] + gap["level_mean"] for m in [*METHODS, *RANGE, "level"]
        }
        entry = {"start": f"{start:%Y-%m-%d}"}
        for m in [*METHODS, *RANGE]:
            entry[m] = numbers(metres[m].reindex(days), digits)
        inside = gap["level"].between(gap["low"], gap["high"])
        entry["inside"] = [int(inside.sum()), len(gap)]  # Counted before rounding.
        entry["rmse"] = {
            m: round(float(np.sqrt(((metres[m] - metres["level"]) ** 2).mean())), 4)
            for m in METHODS
        }
        result.append(entry)
    return result


def write(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")), "utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table, cohort = final_test.load("test"), final_test.cohort_info()
    for model in ("M2", "M4"):
        table[model] = np.load(final_test.RESULTS / "test" / f"temporal_{model}.npy")
    _, table["low"], table["high"] = prediction_intervals.final_ranges("test", "temporal")
    gain = skill(group_rmse(table, table["M4"]), group_rmse(table, table["M2"]))
    index = []
    for res_id, info in cohort.iterrows():
        level = load_level(res_id, last_day=LAST)[FIRST:]
        rows = table[table["res_id"] == res_id]
        digits = 3 if info["gauge_std_m"] < 1 else 2
        water, _ = load_reservoir(res_id)
        content = {
            "first": FIRST,
            "level": numbers(level, digits),
            "water": {
                sensor: [
                    [f"{day:%Y-%m-%d}", round(float(area), 3)]
                    for day, area in series[FIRST:LAST].items()
                ]
                for sensor, series in water.items()
            },
            "outages": {
                str(n): outages(rows[rows["gap_length"] == n], digits)
                for n in CONFIG["gap_lengths"]
            },
        }
        write(OUT / f"{res_id}.json", content)
        index.append(
            {
                "id": int(res_id), "name": NAMES.get(res_id) or clean_name(info["name"]), "country": info["country"],
                "area": round(info["area_km2"], 1), "purpose": info["purpose"],
                "gain": {str(n): round(float(gain[n, res_id]), 4) for n in CONFIG["gap_lengths"]},
            }
        )
    write(OUT / "index.json", sorted(index, key=lambda r: r["name"].replace("Á", "A")))
    size = sum(path.stat().st_size for path in OUT.glob("*.json"))
    print(f"{len(index)} reservoirs, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
