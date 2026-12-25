"""Go/no-go check: does satellite water area follow gauge level at the pilot reservoirs?

    python scripts/check_pilot.py <GROWL_Timeseries.zip>

Reads data/reservoirwatch_pilot and writes data/pilot_check.csv.

Rules, fixed before the full pilot was scored:
- Score optical (over 95% clear) and cleaned radar separately, on 2017-2022 days that have both
  a water area and a flag 0 gauge level, after removing the seasonal cycle from each.
- Go if the same sensor has r > 0.3 on at least 60% of all pilot reservoirs. A reservoir with
  too few matched days counts as a fail.
- Gauge data from 2024 on is the test period and is cut off when loaded.

It also reports, outside the gate, whether water area reduces the error of the two-sided
seasonal baseline (B0c) on 90-day gaps in 2023, and how radar behaves in freezing weather.
"""

import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_growl import seasonal_curve  # noqa: E402
from src.data.gee_extract import MIN_CLEAR, clean_radar, unreliable_orbits  # noqa: E402

EXPORTS = ROOT / "data" / "reservoirwatch_pilot"
PERIODS = (2017, 2020, 2023)
TRAIN = slice("2017-01-01", "2022-12-31")
LAST_DAY = "2023-12-31"
MIN_R = 0.3
MIN_SHARE = 0.6
MIN_DAYS = 30
GAP = 90
MIN_TRUTH = 0.8
FREEZING_K = 273.15
ONE_DAY = pd.Timedelta(days=1)


def load_level(zip_path, res_id):
    with zipfile.ZipFile(zip_path) as archive, archive.open(f"{res_id}.csv") as handle:
        frame = pd.read_csv(handle, low_memory=False)
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date"]).drop_duplicates("Date").set_index("Date").sort_index()
    level = pd.to_numeric(frame["Level"], errors="coerce")
    observed = level.where(pd.to_numeric(frame["Flag_Level"], errors="coerce") == 0)
    return observed.reindex(pd.date_range("2017-01-01", LAST_DAY))


def load_export(source, res_id):
    parts = [pd.read_csv(EXPORTS / f"{source}_{res_id}_{year}.csv") for year in PERIODS]
    table = pd.concat(parts, ignore_index=True)
    return table.assign(date=pd.to_datetime(table["date"]))


def remove_season(dates, values):
    """Residual from a yearly plus half-yearly cycle."""
    angle = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    terms = [np.ones(len(dates))]
    terms += [f(k * angle) for k in (1, 2) for f in (np.sin, np.cos)]
    design = np.column_stack(terms)
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def correlation(area, level, keep=None):
    """(matched days, deseasonalized r) over the training period."""
    pairs = pd.DataFrame({"area": area, "level": level.reindex(area.index)})[TRAIN].dropna()
    if keep is not None:
        pairs = pairs[keep.reindex(pairs.index).to_numpy()]
    if len(pairs) < MIN_DAYS:
        return len(pairs), np.nan
    columns = [remove_season(pairs.index, pairs[c].to_numpy()) for c in ("area", "level")]
    return len(pairs), np.corrcoef(columns)[0, 1]


def standardize(series):
    return (series - series[TRAIN].mean()) / series[TRAIN].std()


def gap_residual(z, start, skip_years=()):
    """Error of B0c inside a gap: the anomaly minus the line joining the gap's two edges."""
    train = z[TRAIN].dropna()
    season = seasonal_curve(train[~train.index.year.isin(skip_years)])
    days = pd.date_range(start - ONE_DAY, periods=GAP + 2)
    anomaly = z.reindex(days).to_numpy() - season[days.dayofyear].to_numpy()
    return (anomaly - np.linspace(anomaly[0], anomaly[-1], GAP + 2))[1:-1]


def baseline_gain(level, area):
    """RMSE on 2023 gaps of B0c, and of B0c plus slope x water area, in standard deviations.

    The slope comes from simulated 2017-2022 gaps. Their seasonal curves leave out the gap's years.
    """
    z_level = standardize(level)
    days = level.index
    daily = area.reindex(days.union(area.index)).interpolate("time").reindex(days)
    z_area = standardize(daily)

    def gaps(starts, leave_out):
        for start in starts:
            end = start + pd.Timedelta(days=GAP)
            skip = {start.year, end.year} if leave_out else ()
            y = gap_residual(z_level, start, skip)
            if np.isfinite(y).mean() >= MIN_TRUTH:  # All NaN when an edge reading is missing.
                x = gap_residual(z_area, start, skip)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.any():
                    yield x[ok], y[ok]

    starts = pd.date_range("2017-01-02", "2022-10-01", freq="30D")
    train = list(gaps(starts, True))
    test = list(gaps(pd.date_range("2023-01-02", periods=4, freq=f"{GAP + 1}D"), False))
    if not train or not test:
        return len(test), np.nan, np.nan, np.nan
    x, y = (np.concatenate(parts) for parts in zip(*train))
    slope = (x @ y) / (x @ x)
    x, y = (np.concatenate(parts) for parts in zip(*test))
    return len(test), slope, np.sqrt(np.mean(y**2)), np.sqrt(np.mean((y - slope * x) ** 2))


def check_reservoir(res_id, zip_path):
    level = load_level(zip_path, res_id)
    radar_raw = load_export("sentinel1", res_id).sort_values("date")
    optical_raw = load_export("sentinel2", res_id)
    clear = optical_raw[optical_raw["clear_fraction"] > MIN_CLEAR]
    optical = (clear.groupby("date")["water_m2"].mean() / 1e6)[:LAST_DAY]

    def radar_series(table):
        return table.groupby("date")["water_km2"].mean()[:LAST_DAY]

    radar = radar_series(clean_radar(radar_raw, optical_raw))
    unchecked = radar_series(clean_radar(radar_raw))

    climate = pd.read_csv(EXPORTS / f"climate_{res_id}_2017.csv", parse_dates=["date"])
    temperature = climate.set_index("date")["temperature_2m"].dropna().sort_index()
    frozen = temperature.rolling("30D").mean() < FREEZING_K

    row = {
        "res_id": res_id,
        "level_std_m": level[TRAIN].std(),
        "optical_from": optical.index.min().date(),
        "flagged_orbits": " ".join(f"{o:.0f}" for o in unreliable_orbits(radar_raw, optical_raw)),
        "radar_r_no_orbit_check": correlation(unchecked, level)[1],
        "frozen_share": frozen[TRAIN].mean(),
    }
    for sensor, area in (("optical", optical), ("radar", radar)):
        row[f"{sensor}_n"], row[f"{sensor}_r"] = correlation(area, level)
        low, high = area[TRAIN].quantile([0.05, 0.95])
        row[f"{sensor}_range"] = (high - low) / area[TRAIN].median()
        n, slope, base, corrected = baseline_gain(level, area)
        row |= {"gaps_2023": n, "b0c_rmse": base}
        row |= {f"{sensor}_slope": slope, f"{sensor}_rmse": corrected}
    row["radar_n_frozen"], row["radar_r_frozen"] = correlation(radar, level, frozen)
    row["radar_n_warm"], row["radar_r_warm"] = correlation(radar, level, ~frozen)
    return row


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pilot = pd.read_csv(ROOT / "data" / "pilot_reservoirs.csv")
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(partial(check_reservoir, zip_path=sys.argv[1]), pilot["res_id"]))
    result = pilot[["res_id", "name", "country", "area_km2"]].merge(pd.DataFrame(rows), on="res_id")
    result.to_csv(ROOT / "data" / "pilot_check.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", None)
    result["name"] = result["name"].str[:22]
    show = lambda columns: print(result[["res_id", *columns]].round(2).to_string(index=False))

    needed = int(np.ceil(MIN_SHARE * len(result)))
    passed = {s: int((result[f"{s}_r"] > MIN_R).sum()) for s in ("optical", "radar")}
    show(["name", "area_km2", "level_std_m", "optical_from", "optical_n", "optical_r",
          "optical_range", "radar_n", "radar_r", "radar_range"])
    print(f"\nr > {MIN_R}: optical {passed['optical']}, radar {passed['radar']} "
          f"of {len(result)}; {needed} needed")
    print("GATE:", "GO" if max(passed.values()) >= needed else "NO-GO")

    print("\nB0c on 90-day gaps in 2023 (RMSE in standard deviations)")
    show(["gaps_2023", "b0c_rmse", "optical_rmse", "radar_rmse", "optical_slope", "radar_slope"])
    for sensor in passed:
        pairs = result[["b0c_rmse", f"{sensor}_rmse"]].dropna()
        change = pairs[f"{sensor}_rmse"] / pairs["b0c_rmse"] - 1
        print(f"{sensor}: median change {change.median():+.0%}, "
              f"better on {(change < 0).sum()} of {len(change)}")

    print("\nRadar orbit check and freezing weather")
    show(["flagged_orbits", "radar_r_no_orbit_check", "radar_r", "frozen_share",
          "radar_n_frozen", "radar_r_frozen", "radar_n_warm", "radar_r_warm"])


if __name__ == "__main__":
    main()
