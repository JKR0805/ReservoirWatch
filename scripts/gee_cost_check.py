"""Measure Earth Engine compute for three reservoirs, then project the full cohort.

Setup (once):
    pip install earthengine-api pandas
    python -c "import ee; ee.Authenticate(auth_mode='localhost')"

Usage:
    python scripts/gee_cost_check.py submit --project YOUR_CLOUD_PROJECT
    python scripts/gee_cost_check.py report --project YOUR_CLOUD_PROJECT

"submit" picks three reservoirs (small, medium and large for the cohort) and starts nine
export tasks: Sentinel-1, Sentinel-2 and climate for each. They run on Google's servers and
write small CSV files to your Google Drive. "report" shows progress, and prints the
projection once every task has finished.

The sample year is 2020, when Sentinel-1A and 1B were both flying, so projecting it onto
2017-2025 should lean high for radar. Three reservoirs give a rough estimate only.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.gee_extract import HYDROLAKES, build_exports  # noqa: E402

AUDIT_PATH = ROOT / "data" / "growl_audit.csv"
STATE_PATH = ROOT / "data" / "gee_cost_check.json"
DRIVE_FOLDER = "reservoirwatch_cost_check"

START, END = "2020-01-01", "2021-01-01"
PROJECT_YEARS = 104 / 12  # January 2017 to August 2025
SIZE_QUANTILES = {"small": 0.1, "medium": 0.5, "large": 0.9}
MIN_AREA_KM2 = 1
AREA_LIMITS_KM2 = (200, 100, 50)  # Size caps to compare in the projection.
QUOTAS = {"Community": 150, "Contributor": 1000}  # EECU-hours per month



def load_cohort():
    """Daily level gauges that pass the coverage rule in PLAN.md and have a HydroLAKES ID."""
    audit = pd.read_csv(AUDIT_PATH, low_memory=False)
    keep = (
        (audit.Type == "Station")
        & (audit.Temporal_Resolution == "Daily")
        & (audit.Level_train >= 0.8)
        & (audit.Level_2023 >= 0.8)
        & (audit.Level_2024 >= 0.8)
        & (audit.Level_2025 >= 0.45)
        & audit.Hylak_ID.notna()
    )
    cohort = audit[keep].astype({"Hylak_ID": int})
    # Prefer gauges that sit inside the lake polygon when several share one lake.
    cohort = cohort.sort_values("Hydrolakes_Match_Type", ascending=False)
    return cohort.drop_duplicates("Hylak_ID")


def add_lake_areas(cohort):
    lakes = ee.FeatureCollection(HYDROLAKES).filter(
        ee.Filter.inList("Hylak_id", cohort.Hylak_ID.tolist())
    )
    columns = lakes.reduceColumns(ee.Reducer.toList(2), ["Hylak_id", "Lake_area"]).get("list")
    areas = {int(lake_id): area for lake_id, area in columns.getInfo()}
    cohort = cohort.assign(area_km2=cohort.Hylak_ID.map(areas))
    return cohort[cohort.area_km2 >= MIN_AREA_KM2]


def pick_reservoirs(cohort):
    """Pick the reservoir closest to each size quantile, using gauges inside the polygon."""
    inside = cohort[cohort.Hydrolakes_Match_Type == "within"]
    picks = []
    for label, quantile in SIZE_QUANTILES.items():
        target = math.log(cohort.area_km2.quantile(quantile))
        distance = (inside.area_km2.map(math.log) - target).abs()
        row = inside.loc[distance.idxmin()]
        inside = inside.drop(index=distance.idxmin())
        picks.append(
            {
                "size": label,
                "res_id": int(row.RES_ID),
                "name": str(row["Name"]),
                "hylak_id": int(row.Hylak_ID),
                "area_km2": float(row.area_km2),
                "lon": float(row.Longitude),
                "lat": float(row.Latitude),
            }
        )
    return picks


def submit(args):
    if STATE_PATH.exists() and not args.again:
        sys.exit(f"{STATE_PATH} exists, so tasks were already submitted. Use --again to rerun.")
    cohort = add_lake_areas(load_cohort())
    reservoirs = pick_reservoirs(cohort)
    state = {
        "scale_m": args.scale,
        "cohort_areas_km2": cohort.area_km2.tolist(),
        "reservoirs": reservoirs,
        "tasks": [],
    }
    try:
        for reservoir in reservoirs:
            print(f"{reservoir['size']}: {reservoir['name']} ({reservoir['area_km2']:.1f} km2)")
            for source, (rows, columns) in build_exports(
                reservoir, START, END, args.scale
            ).items():
                name = f"cost_{source}_{reservoir['res_id']}_{args.scale}m"
                task = ee.batch.Export.table.toDrive(
                    collection=rows,
                    description=name,
                    folder=DRIVE_FOLDER,
                    fileFormat="CSV",
                    selectors=columns,
                )
                task.start()
                state["tasks"].append(
                    {"id": task.id, "source": source, "res_id": reservoir["res_id"]}
                )
    finally:
        # Save even if a later task fails to start, so running tasks are not lost.
        if state["tasks"]:
            STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"\nStarted {len(state['tasks'])} tasks. Check them with the report command.")


def project_cost(cohort_areas, reservoirs, hours):
    """Mean cost per reservoir for the full period, in EECU-hours.

    Interpolates cost against area between the tested reservoirs (log scale). Below the
    smallest, cost stays flat. Above the largest, it grows in proportion to area.
    """
    tested = sorted((r["area_km2"], hours[r["res_id"]] * PROJECT_YEARS) for r in reservoirs)

    def cost(area):
        if area <= tested[0][0]:
            return tested[0][1]
        for (area0, cost0), (area1, cost1) in zip(tested, tested[1:]):
            if area <= area1:
                weight = math.log(area / area0) / math.log(area1 / area0)
                return cost0 * (cost1 / cost0) ** weight
        return tested[-1][1] * area / tested[-1][0]

    return sum(map(cost, cohort_areas)) / len(cohort_areas)


def report(args):
    if not STATE_PATH.exists():
        sys.exit("No tasks found. Run the submit command first.")
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    reservoirs = state["reservoirs"]
    by_id = {r["res_id"]: r for r in reservoirs}
    statuses = {s["id"]: s for s in ee.data.getTaskStatus([t["id"] for t in state["tasks"]])}

    print(f"One year of data at {state['scale_m']} m\n")
    print(f"{'size':8}{'area km2':>10}  {'source':11}{'state':12}{'EECU-hours':>11}")
    hours, ready = {}, len(state["tasks"]) == 3 * len(reservoirs)
    if not ready:
        print("Some tasks never started. Rerun submit with --again.")
    for task in state["tasks"]:
        status = statuses.get(task["id"], {})
        reservoir = by_id[task["res_id"]]
        seconds = status.get("batch_eecu_usage_seconds")
        used = "-" if seconds is None else f"{seconds / 3600:.3f}"
        name = status.get("state", "UNKNOWN")
        print(
            f"{reservoir['size']:8}{reservoir['area_km2']:10.1f}  "
            f"{task['source']:11}{name:12}{used:>11}"
        )
        if status.get("error_message"):
            print(f"    {status['error_message']}")
        if name != "COMPLETED" or seconds is None:
            ready = False
        else:
            hours[task["res_id"]] = hours.get(task["res_id"], 0) + seconds / 3600

    if not ready:
        print("\nNo projection yet: every task must be COMPLETED and report its EECU use.")
        return

    # Saved for export_pilot.py, because Earth Engine forgets old tasks.
    state["hours"] = {str(res_id): value for res_id, value in hours.items()}
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")

    areas = state["cohort_areas_km2"]
    print("\nProjected EECU-hours, January 2017 to August 2025")
    for limit in (math.inf, *AREA_LIMITS_KM2):
        kept = [area for area in areas if area <= limit]
        mean = project_cost(kept, reservoirs, hours)
        label = "Any size" if limit == math.inf else f"Up to {limit} km2"
        print(f"  {label} ({len(kept)} candidates, about {mean:.1f} each)")
        for count in (20, 60, 100):
            months = ", ".join(f"{count * mean / q:.1f} months on {t}" for t, q in QUOTAS.items())
            print(f"    {count:3} reservoirs: about {count * mean:.0f} ({months})")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["submit", "report"])
    parser.add_argument("--project", required=True, help="Google Cloud project ID")
    parser.add_argument("--scale", type=int, default=20, help="pixel size in metres")
    parser.add_argument("--again", action="store_true", help="submit again, using more quota")
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    {"submit": submit, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
