"""Choose the pilot reservoirs and draw maps for checking their polygons by eye.

    python scripts/select_pilot.py --project YOUR_CLOUD_PROJECT
    python scripts/select_pilot.py --project YOUR_CLOUD_PROJECT --exclude 123 456
    python scripts/select_pilot.py --project YOUR_CLOUD_PROJECT --restore 123

Writes data/pilot_reservoirs.csv and data/pilot_maps/index.html. Open the HTML file and check
that each yellow outline fits the reservoir and the red gauge marker belongs to it. Use
--exclude with the RES_IDs that fail: they are replaced, remembered for later runs, and the
other picks stay the same. --restore undoes an exclusion: the reservoir returns to the pilot
and the newest pick from the same country leaves it.

The choice never looks at how well satellite data matches the gauge. That would make the
go/no-go gate meaningless.
"""

import argparse
import html
import json
import math
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import ee
import pandas as pd

from gee_cost_check import MIN_AREA_KM2, ROOT, STATE_PATH, load_cohort
from src.data.gee_extract import HYDROLAKES

PILOT_PATH = ROOT / "data" / "pilot_reservoirs.csv"
EXCLUDED_PATH = ROOT / "data" / "pilot_excluded.txt"
MAP_DIR = ROOT / "data" / "pilot_maps"

MAX_AREA_KM2 = 100
# Fixed by hand: 20 picks in proportion would be almost all from the USA.
COUNTRY_COUNTS = {"USA": 10, "Mexico": 6, "Australia": 3, "India": 1}
BALANCE_ON = ["climate", "purpose", "size"]
MIN_SPACING_KM = 50
SEED = 42

GDW = "projects/sat-io/open-datasets/GDW/GDW_RESERVOIRS_V1_0"
MAIN_PURPOSES = {
    "Irrigation", "Water supply", "Flood control", "Hydroelectricity", "Recreation"
}


def climate_group(bio):
    """Approximate Koppen main group from WorldClim (temperatures in tenths of a degree)."""
    warm_share = bio["bio18"] / max(bio["bio18"] + bio["bio19"], 1)
    extra = 280 if warm_share >= 0.7 else 0 if warm_share <= 0.3 else 140
    if bio["bio12"] < 20 * bio["bio01"] / 10 + extra:
        return "dry"
    if bio["bio11"] >= 180:
        return "tropical"
    return "cold" if bio["bio11"] < 0 else "temperate"


def properties(collection):
    return [feature["properties"] for feature in collection.getInfo()["features"]]


def load_candidates():
    """Cohort reservoirs of 1-100 km2 that have a dam record, with their attributes."""
    # The cleanup rules were tuned on the cost-check reservoirs, so the pilot leaves them out.
    tuned_on = {r["res_id"] for r in json.loads(STATE_PATH.read_text("utf-8"))["reservoirs"]}
    cohort = load_cohort()
    # The audit leaves level_std_m empty for gauges that vary by 5 cm or less. Normalizing
    # those would mostly amplify noise.
    usable = cohort.GDW_ID.notna() & cohort.level_std_m.notna()
    cohort = cohort[usable & ~cohort.RES_ID.isin(tuned_on)]
    cohort = cohort.astype({"GDW_ID": int})

    lakes = ee.FeatureCollection(HYDROLAKES).filter(
        ee.Filter.inList("Hylak_id", cohort.Hylak_ID.tolist())
    )
    dams = ee.FeatureCollection(GDW).filter(ee.Filter.inList("GDW_ID", cohort.GDW_ID.tolist()))
    points = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point([row.Longitude, row.Latitude]), {"RES_ID": int(row.RES_ID)})
            for row in cohort.itertuples()
        ]
    )
    bio = ee.Image("WORLDCLIM/V1/BIO").select(["bio01", "bio11", "bio12", "bio18", "bio19"])
    requests = [
        lakes.select(["Hylak_id", "Lake_area"], None, False),
        dams.select(["GDW_ID", "MAIN_USE"], None, False),
        bio.reduceRegions(points, ee.Reducer.first(), 1000),
    ]
    with ThreadPoolExecutor(len(requests)) as pool:
        lake_rows, dam_rows, bio_rows = pool.map(properties, requests)

    areas = {int(r["Hylak_id"]): r["Lake_area"] for r in lake_rows}
    uses = {int(r["GDW_ID"]): r["MAIN_USE"] for r in dam_rows}
    climates = {r["RES_ID"]: climate_group(r) for r in bio_rows if len(r) == 6}
    table = pd.DataFrame(
        {
            "res_id": cohort.RES_ID,
            "name": cohort["Name"].astype(str),
            "country": cohort.Country,
            "hylak_id": cohort.Hylak_ID,
            "gdw_id": cohort.GDW_ID,
            "lon": cohort.Longitude,
            "lat": cohort.Latitude,
            "area_km2": cohort.Hylak_ID.map(areas),
            "climate": cohort.RES_ID.map(climates),
            "purpose": cohort.GDW_ID.map(uses).map(
                lambda use: use if use in MAIN_PURPOSES else "Other or unknown"
            ),
            "gauge_std_m": cohort.level_std_m.round(2),
            "gauge_to_polygon_m": cohort.Hydrolakes_Match_Distance_m.round(),
        }
    )
    table = table[table.area_km2.between(MIN_AREA_KM2, MAX_AREA_KM2) & table.climate.notna()]
    size = pd.qcut(table.area_km2, 3, labels=["small", "medium", "large"]).astype(str)
    return table.assign(size=size).set_index("res_id", drop=False)


def distance_km(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 12742 * math.asin(math.sqrt(h))


def select(candidates, kept_ids=(), places_by_country=COUNTRY_COUNTS, spread_over=None):
    """Fill each country's places, preferring categories with the fewest picks so far.

    If spread_over names a column, avoiding repeats of its values comes before all else.
    """
    # The random order breaks ties. It depends only on the seed and RES_ID.
    order = {i: random.Random(f"{SEED}-{i}").random() for i in candidates.index}
    picks = [candidates.loc[i] for i in kept_ids if i in candidates.index]

    # Smallest countries first, so the larger ones can fill the categories still missing.
    for country, places in sorted(places_by_country.items(), key=lambda item: item[1]):
        pool = candidates[candidates.country == country]
        while sum(pick.country == country for pick in picks) < places:
            taken = {pick.res_id for pick in picks}
            options = [
                row
                for _, row in pool.iterrows()
                if row.res_id not in taken
                and all(distance_km(row, pick) >= MIN_SPACING_KM for pick in picks)
            ]
            if not options:
                print(f"Warning: too few candidates in {country}")
                break

            def crowding(row):
                repeats = sum(pick[c] == row[c] for pick in picks for c in BALANCE_ON)
                spread = sum(pick[spread_over] == row[spread_over] for pick in picks) if spread_over else 0
                return spread, repeats, order[row.res_id]

            picks.append(min(options, key=crowding))
    return pd.DataFrame(picks).reset_index(drop=True)


def restore(candidates, kept_ids, restored_ids, places_by_country=COUNTRY_COUNTS):
    """Put reservoirs back in the list, dropping the newest pick from the same country."""
    kept = [i for i in kept_ids if i in candidates.index and i not in restored_ids]
    for res_id in restored_ids:
        country = candidates.country[res_id]
        same_country = [i for i in kept if candidates.country[i] == country]
        if len(same_country) >= places_by_country[country]:
            # New picks are added at the end, so the last one is the newest.
            kept.remove(same_country[-1])
            print(f"{res_id} replaces {same_country[-1]}")
        # Restored reservoirs go first, so a later restore does not drop them.
        kept.insert(0, res_id)
    return kept


def draw_map(row, folder=MAP_DIR):
    """Save a 2020 satellite image with the polygon in yellow and the gauge in red."""
    lake = ee.FeatureCollection(HYDROLAKES).filter(ee.Filter.eq("Hylak_id", int(row.hylak_id)))
    gauge = ee.Geometry.Point([row.lon, row.lat])
    width_m = max(1000 * math.sqrt(row.area_km2), 1000)
    view = lake.geometry().buffer(width_m * 0.3, 100).bounds(100)
    scenes = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(view)
        .filterDate("2020-01-01", "2021-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 10))
    )

    def clearest(tile):
        images = scenes.filter(ee.Filter.eq("MGRS_TILE", tile))
        return images.limit(12, "CLOUDY_PIXEL_PERCENTAGE").median()

    # Per tile, because the clearest images overall may cover only one side of the reservoir.
    tiles = scenes.aggregate_array("MGRS_TILE").distinct()
    image = ee.ImageCollection.fromImages(tiles.map(clearest)).mosaic()
    image = image.visualize(bands=["B4", "B3", "B2"], min=0, max=2500)
    outline = ee.Image().byte().paint(lake, 1, 2).visualize(palette=["yellow"])
    marker = ee.FeatureCollection([ee.Feature(gauge.buffer(width_m * 0.04, 10))])
    marker = ee.Image().byte().paint(marker, 1).visualize(palette=["red"])
    url = image.blend(outline).blend(marker).getThumbURL(
        {"region": view, "dimensions": 600, "format": "png"}
    )
    with urllib.request.urlopen(url, timeout=120) as response:
        (folder / f"{row.res_id}.png").write_bytes(response.read())


def write_page(reservoirs, folder=MAP_DIR, title="Pilot polygon check"):
    cards = "\n".join(
        f"<figure><img src='{row.res_id}.png' alt='Map of reservoir {row.res_id}'>"
        f"<figcaption><b>{row.res_id}: {html.escape(row['name'])}</b><br>"
        f"{row.country}, {row.area_km2:.1f} km², {row.climate}, {row.purpose}<br>"
        f"Gauge is {row.gauge_to_polygon_m:.0f} m from the polygon</figcaption></figure>"
        for _, row in reservoirs.iterrows()
    )
    (folder / "index.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>{title}</title>"
        "<style>body{font:14px sans-serif;margin:20px;display:grid;gap:20px;"
        "grid-template-columns:repeat(auto-fill,minmax(320px,1fr))}figure{margin:0}"
        "img{width:100%;height:320px;object-fit:contain;background:#ddd}</style>" + cards,
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project", required=True, help="Google Cloud project ID")
    parser.add_argument("--exclude", type=int, nargs="+", default=[], help="RES_IDs to replace")
    parser.add_argument("--restore", type=int, nargs="+", default=[], help="RES_IDs to bring back")
    args = parser.parse_args()
    ee.Initialize(project=args.project)

    excluded = set(args.exclude)
    if EXCLUDED_PATH.exists():
        excluded |= {int(line) for line in EXCLUDED_PATH.read_text().split()}
    not_excluded = set(args.restore) - excluded
    if not_excluded or set(args.restore) & set(args.exclude):
        parser.error(f"--restore only takes excluded RES_IDs: {sorted(excluded - set(args.exclude))}")
    excluded -= set(args.restore)
    kept = pd.read_csv(PILOT_PATH).res_id.tolist() if PILOT_PATH.exists() else []

    candidates = load_candidates()
    unknown = set(args.exclude) - set(candidates.index)
    if unknown:
        parser.error(f"not a candidate RES_ID: {sorted(unknown)}")
    candidates = candidates.drop(index=[i for i in excluded if i in candidates.index])
    pilot = select(candidates, restore(candidates, kept, list(dict.fromkeys(args.restore))))

    MAP_DIR.mkdir(parents=True, exist_ok=True)
    missing = [r for _, r in pilot.iterrows() if not (MAP_DIR / f"{r.res_id}.png").exists()]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(draw_map, missing))
    write_page(pilot)
    pilot.to_csv(PILOT_PATH, index=False)
    if excluded or EXCLUDED_PATH.exists():
        EXCLUDED_PATH.write_text("".join(f"{i}\n" for i in sorted(excluded)))

    print(f"{len(candidates)} candidates, {len(pilot)} picked\n")
    columns = ["res_id", "name", "country", "area_km2", "climate", "purpose", "gauge_std_m"]
    print(pilot[columns].to_string(index=False))
    for column in ["country", *BALANCE_ON]:
        print(f"\n{column}: {pilot[column].value_counts().to_dict()}")
    print(f"\nCheck the polygons in {MAP_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
