"""Choose the full cohort of 60 reservoirs and draw maps for checking the new polygons by eye.

    python scripts/select_cohort.py --project YOUR_CLOUD_PROJECT
    python scripts/select_cohort.py --project YOUR_CLOUD_PROJECT --exclude 123 456
    python scripts/select_cohort.py --project YOUR_CLOUD_PROJECT --restore 123

The 20 pilot reservoirs always stay in, including those where water area did not follow the
gauge: dropping them would bias the results. Pilot polygons that failed the check stay out.

Writes data/cohort_reservoirs.csv and data/cohort_maps/index.html, which shows only the new
reservoirs. Check that each yellow outline fits the reservoir and the red gauge marker belongs
to it. Use --exclude with the RES_IDs that fail: they are replaced and remembered, and the
other picks stay the same wherever possible. --restore undoes an exclusion.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import ee
import pandas as pd

from select_pilot import (
    BALANCE_ON,
    MIN_SPACING_KM,
    PILOT_PATH,
    ROOT,
    distance_km,
    draw_map,
    load_candidates,
    properties,
    restore,
    select,
    write_page,
)
from select_pilot import EXCLUDED_PATH as PILOT_EXCLUDED_PATH
from src.data.gee_extract import BASINS

COHORT_PATH = ROOT / "data" / "cohort_reservoirs.csv"
EXCLUDED_PATH = ROOT / "data" / "cohort_excluded.txt"
MAP_DIR = ROOT / "data" / "cohort_maps"

# Fixed by hand, including the pilot. Australia and India have no more candidates 50 km apart.
COUNTRY_COUNTS = {"USA": 34, "Mexico": 19, "Australia": 6, "India": 1}
SPARE_COUNTRY = "USA"  # Takes the places another country cannot fill.
BASIN_LEVEL = 4  # HydroSHEDS level that groups reservoirs into river basins.


def add_basins(candidates):
    """Add the river basin of each gauge, used to spread the picks and later to group folds."""
    basins = ee.FeatureCollection(BASINS)

    def lookup(rows):
        def basin_of(point):
            basin = ee.Feature(basins.filterBounds(point.geometry()).first())
            return ee.Feature(None, {"res_id": point.get("res_id"), "code": basin.get("PFAF_ID")})

        points = [
            ee.Feature(ee.Geometry.Point([row.lon, row.lat]), {"res_id": int(row.res_id)})
            for row in rows.itertuples()
        ]
        return properties(ee.FeatureCollection(points).map(basin_of))

    parts = [candidates.iloc[i : i + 50] for i in range(0, len(candidates), 50)]
    with ThreadPoolExecutor(5) as pool:
        found = [row for rows in pool.map(lookup, parts) for row in rows]
    # The first digits of a basin's code give the larger basin that contains it.
    codes = {row["res_id"]: int(str(row["code"])[:BASIN_LEVEL]) for row in found}
    return candidates.assign(basin=candidates.res_id.map(codes))


def choose(candidates, pilot_ids, kept_ids=(), restored_ids=()):
    """The pilot, then earlier picks that are still valid, then new picks up to the total."""
    kept = restore(candidates, kept_ids, restored_ids, COUNTRY_COUNTS)
    fixed = [*pilot_ids, *restored_ids]
    # A restored reservoir can be close to the one that replaced it.
    kept = [
        i
        for i in kept
        if i not in fixed
        and all(
            distance_km(candidates.loc[i], candidates.loc[j]) >= MIN_SPACING_KM
            for j in restored_ids
        )
    ]
    others = {c: n for c, n in COUNTRY_COUNTS.items() if c != SPARE_COUNTRY}
    ids = select(candidates, [*fixed, *kept], others, "basin").res_id.tolist()

    places = sum(COUNTRY_COUNTS.values()) - sum(candidates.country[ids] != SPARE_COUNTRY)
    spare_ids = [i for i in ids if candidates.country[i] == SPARE_COUNTRY]
    ids = [i for i in ids if i not in spare_ids[places:]]
    return select(candidates, ids, {SPARE_COUNTRY: places}, "basin")


def read_ids(path):
    return {int(line) for line in path.read_text().split()} if path.exists() else set()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project", required=True, help="Google Cloud project ID")
    parser.add_argument("--exclude", type=int, nargs="+", default=[], help="RES_IDs to replace")
    parser.add_argument("--restore", type=int, nargs="+", default=[], help="RES_IDs to bring back")
    args = parser.parse_args()

    pilot_ids = pd.read_csv(PILOT_PATH).res_id.tolist()
    kept = pd.read_csv(COHORT_PATH).res_id.tolist() if COHORT_PATH.exists() else []
    excluded = read_ids(EXCLUDED_PATH)
    if set(args.exclude) & set(pilot_ids):
        parser.error("pilot reservoirs always stay in the cohort")
    if set(args.exclude) - set(kept) - excluded:
        parser.error(f"not in the cohort: {sorted(set(args.exclude) - set(kept) - excluded)}")
    if set(args.restore) - excluded or set(args.restore) & set(args.exclude):
        parser.error(f"--restore only takes excluded RES_IDs: {sorted(excluded)}")
    excluded = (excluded | set(args.exclude)) - set(args.restore)

    ee.Initialize(project=args.project)
    candidates = load_candidates()
    candidates = candidates.drop(
        index=list(excluded | read_ids(PILOT_EXCLUDED_PATH)), errors="ignore"
    )
    candidates = add_basins(candidates)
    cohort = choose(candidates, pilot_ids, kept, list(dict.fromkeys(args.restore)))
    cohort = cohort.assign(in_pilot=cohort.res_id.isin(pilot_ids))
    new = cohort[~cohort.in_pilot]

    MAP_DIR.mkdir(parents=True, exist_ok=True)
    missing = [r for _, r in new.iterrows() if not (MAP_DIR / f"{r.res_id}.png").exists()]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(partial(draw_map, folder=MAP_DIR), missing))
    write_page(new, MAP_DIR, "Cohort polygon check")
    cohort.to_csv(COHORT_PATH, index=False)
    if excluded or EXCLUDED_PATH.exists():
        EXCLUDED_PATH.write_text("".join(f"{i}\n" for i in sorted(excluded)))

    print(f"{len(candidates)} candidates, {len(cohort)} picked, {len(new)} of them new\n")
    columns = ["res_id", "name", "country", "area_km2", "climate", "purpose", "gauge_std_m"]
    print(new[columns].to_string(index=False))
    for column in ["country", *BALANCE_ON]:
        print(f"\n{column}: {cohort[column].value_counts().to_dict()}")
    print(f"\n{cohort.basin.nunique()} river basins")
    print(f"\nCheck the {len(new)} new polygons in {MAP_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
