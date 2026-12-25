"""Export water area and climate for the pilot and the full cohort, January 2017 to August 2025.

    python scripts/export_pilot.py test --project YOUR_CLOUD_PROJECT
    python scripts/export_pilot.py report --project YOUR_CLOUD_PROJECT
    python scripts/export_pilot.py rest --project YOUR_CLOUD_PROJECT
    python scripts/export_pilot.py cohort --project YOUR_CLOUD_PROJECT

"test" exports three reservoirs of different sizes. "report" shows progress and compares the
real cost with the projection. "rest" exports the other pilot reservoirs, once the test has
finished. "cohort" exports the reservoirs that select_cohort.py added to the pilot. Running an
export command again only retries tasks that failed or never started.

The CSV files go to your Google Drive: the pilot to the reservoirwatch_pilot folder, the added
reservoirs to reservoirwatch_cohort.
"""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import ee
import pandas as pd

from gee_cost_check import ROOT, project_cost
from gee_cost_check import STATE_PATH as COST_PATH
from src.data.gee_extract import build_exports

PILOT_PATH = ROOT / "data" / "pilot_reservoirs.csv"
COHORT_PATH = ROOT / "data" / "cohort_reservoirs.csv"
STATE_PATH = ROOT / "data" / "pilot_export.json"  # Holds the cohort tasks too.
PILOT_FOLDER = "reservoirwatch_pilot"
COHORT_FOLDER = "reservoirwatch_cohort"
SCALE_M = 20

# Imagery is split into periods, so one failure does not lose the whole record.
PERIODS = [("2017-01-01", "2020-01-01"), ("2020-01-01", "2023-01-01"), ("2023-01-01", "2025-09-01")]
FULL_PERIOD = [("2017-01-01", "2025-09-01")]
SOURCE_PERIODS = {"sentinel1": PERIODS, "sentinel2": PERIODS, "climate": FULL_PERIOD}


def planned_tasks(pilot):
    """Every export for these reservoirs, by file name."""
    return {
        f"{source}_{row['res_id']}_{start[:4]}": (row, source, start, end)
        for row in pilot.to_dict("records")
        for source, periods in SOURCE_PERIODS.items()
        for start, end in periods
    }


def pick_test(pilot):
    """Reservoirs near the 10th, 50th and 90th percentile of area."""
    ordered = pilot.sort_values("area_km2").reset_index(drop=True)
    last = len(ordered) - 1
    return ordered.iloc[[round(last * q) for q in (0.1, 0.5, 0.9)]].res_id.tolist()


def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"test_ids": [], "tasks": {}}


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def refresh(state):
    """Update saved task states. Finished tasks stay saved after Earth Engine forgets them."""
    operations = {op["name"].split("/")[-1]: op for op in ee.data.listOperations()}
    for task in state["tasks"].values():
        operation = operations.get(task["id"])
        if operation:
            metadata = operation["metadata"]
            task["state"] = metadata["state"]
            task["eecu_hours"] = metadata.get("batchEecuUsageSeconds", 0) / 3600
            task["error"] = operation.get("error", {}).get("message")
    save_state(state)


def start_task(folder, name, row, source, start, end):
    rows, columns = build_exports(row, start, end, SCALE_M)[source]
    task = ee.batch.Export.table.toDrive(
        collection=rows,
        description=name,
        folder=folder,
        fileFormat="CSV",
        selectors=columns,
    )
    task.start()
    return {"id": task.id, "res_id": row["res_id"], "source": source, "state": "PENDING"}


def submit(state, reservoirs, folder=PILOT_FOLDER):
    todo = {
        name: details
        for name, details in planned_tasks(reservoirs).items()
        if state["tasks"].get(name, {}).get("state") in (None, "FAILED", "CANCELLED")
    }
    started, errors = 0, []
    with ThreadPoolExecutor(5) as pool:
        futures = {
            name: pool.submit(start_task, folder, name, *details) for name, details in todo.items()
        }
        for name, future in futures.items():
            try:
                state["tasks"][name] = future.result()
                started += 1
            except ee.EEException as error:
                errors.append(f"{name}: {error}")
            # Save after each task, so an interruption cannot lead to duplicates.
            save_state(state)
    print(f"Started {started} tasks for {len(reservoirs)} reservoirs.")
    if errors:
        print(f"{len(errors)} did not start. Run the same command to retry:")
        print("\n".join(errors[:5]))


def finished_ids(state, pilot):
    """Reservoirs whose exports have all succeeded."""
    done = {name for name, task in state["tasks"].items() if task["state"] == "SUCCEEDED"}
    return [
        res_id
        for res_id, group in pilot.groupby("res_id")
        if set(planned_tasks(group)) <= done
    ]


def report(state, reservoirs):
    if not state["tasks"]:
        sys.exit("Nothing exported yet. Run the test command first.")
    cost = json.loads(COST_PATH.read_text(encoding="utf-8"))
    if "hours" not in cost:
        sys.exit("Run 'gee_cost_check.py report' once first, to save the measured costs.")
    tested_hours = {int(res_id): value for res_id, value in cost["hours"].items()}

    done = finished_ids(state, reservoirs)
    actual_total = projected_total = projected_left = 0
    print(f"{'res_id':>7} {'km2':>6}  {'actual':>7} {'projected':>9}  tasks")
    for row in reservoirs.sort_values("area_km2").itertuples():
        projected = project_cost([row.area_km2], cost["reservoirs"], tested_hours)
        tasks = [t for t in state["tasks"].values() if t["res_id"] == row.res_id]
        actual = sum(t.get("eecu_hours", 0) for t in tasks)
        counts = ", ".join(f"{n} {s.lower()}" for s, n in Counter(t["state"] for t in tasks).items())
        print(f"{row.res_id:7} {row.area_km2:6.1f}  {actual:7.2f} {projected:9.2f}  {counts or '-'}")
        if row.res_id in done:
            actual_total += actual
            projected_total += projected
        else:
            projected_left += projected

    used = sum(t.get("eecu_hours", 0) for t in state["tasks"].values())
    print(f"\nFinished reservoirs: {len(done)} of {len(reservoirs)}")
    print(f"Used so far: {used:.1f} EECU-hours")
    if done:
        ratio = actual_total / projected_total
        print(f"Finished reservoirs cost {ratio:.2f} times the projection.")
        if projected_left:
            print(f"Unfinished ones should cost about {projected_left * ratio:.0f} EECU-hours in total.")
    for name, task in state["tasks"].items():
        if task.get("error"):
            print(f"{name}: {task['error']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["test", "report", "rest", "cohort"])
    parser.add_argument("--project", required=True, help="Google Cloud project ID")
    args = parser.parse_args()
    ee.Initialize(project=args.project)

    pilot = pd.read_csv(PILOT_PATH)
    state = load_state()
    if state["tasks"]:
        refresh(state)

    if args.command in ("report", "cohort"):
        # The cohort list includes the pilot.
        cohort = pd.read_csv(COHORT_PATH) if COHORT_PATH.exists() else pilot
        added = cohort[~cohort.res_id.isin(pilot.res_id)]

    if args.command == "report":
        report(state, cohort)
    elif args.command == "cohort":
        if added.empty:
            sys.exit("No cohort yet. Run select_cohort.py first.")
        submit(state, added, COHORT_FOLDER)
    elif args.command == "test":
        # Chosen once, so a retry uses the same reservoirs.
        state["test_ids"] = state["test_ids"] or pick_test(pilot)
        chosen = pilot[pilot.res_id.isin(state["test_ids"])]
        print(chosen[["res_id", "name", "area_km2"]].to_string(index=False))
        submit(state, chosen)
    else:
        test = pilot[pilot.res_id.isin(state["test_ids"])]
        if test.empty or len(finished_ids(state, test)) < len(test):
            sys.exit("The test reservoirs have not all finished. Check them with the report command.")
        submit(state, pilot)


if __name__ == "__main__":
    main()
