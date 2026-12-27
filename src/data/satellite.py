"""Load the exported water area and climate tables."""

import pandas as pd

from src.config import ROOT
from src.data.gee_extract import MIN_CLEAR, clean_radar

FOLDERS = [ROOT / "data" / name for name in ("reservoirwatch_pilot", "reservoirwatch_cohort")]
PARTS = {"sentinel1": (2017, 2020, 2023), "sentinel2": (2017, 2020, 2023), "climate": (2017,)}
FREEZING_K = 273.15


def export_paths(source, res_id):
    """Paths of a reservoir's files, or None if any is missing."""
    for folder in FOLDERS:
        paths = [folder / f"{source}_{res_id}_{year}.csv" for year in PARTS[source]]
        if all(path.exists() for path in paths):
            return paths
    return None


def is_exported(res_id):
    return all(export_paths(source, res_id) for source in PARTS)


def load_export(source, res_id):
    paths = export_paths(source, res_id)
    if paths is None:
        raise FileNotFoundError(f"{source} exports for {res_id} are missing or incomplete")
    table = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    return table.assign(date=pd.to_datetime(table["date"]))


def optical_area(sentinel2):
    """Water area in km2 on clear days."""
    clear = sentinel2[sentinel2["clear_fraction"] > MIN_CLEAR]
    return clear.groupby("date")["water_m2"].mean() / 1e6


def radar_area(sentinel1, sentinel2=None):
    """Cleaned water area in km2. Orbits are checked if sentinel2 is given."""
    return clean_radar(sentinel1, sentinel2).groupby("date")["water_km2"].mean()


def daily_climate(table):
    """Daily basin means: temperature (K), potential evaporation and rain (mm)."""
    era5 = table[table["dataset"].str.startswith("ECMWF")].set_index("date").sort_index()
    chirps = table[table["dataset"].str.startswith("UCSB")].set_index("date").sort_index()
    era5_rain = era5["total_precipitation_sum"] * 1000
    return pd.DataFrame(
        {
            "temperature": era5["temperature_2m"],
            # ERA5-Land counts evaporation as negative.
            "evaporation": -1000 * era5["potential_evaporation_sum"],
            "rain": chirps["precipitation"].reindex(era5.index).fillna(era5_rain),
        }
    )


def frozen_days(temperature):
    """True where the mean of the last 30 days is below freezing."""
    return temperature.dropna().rolling("30D").mean() < FREEZING_K


def load_reservoir(res_id, check_radar=True):
    """Water area per sensor and daily climate. Radar passes in freezing weather are dropped.

    With check_radar=False the radar cleaning never sees optical data.
    """
    sentinel2 = load_export("sentinel2", res_id)
    climate = daily_climate(load_export("climate", res_id))
    radar = radar_area(load_export("sentinel1", res_id), sentinel2 if check_radar else None)
    frozen = frozen_days(climate["temperature"]).reindex(radar.index, fill_value=False)
    return {"optical": optical_area(sentinel2), "radar": radar[~frozen]}, climate
