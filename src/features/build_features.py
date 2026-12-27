"""Features for each day of a simulated gap.

Nothing inside a gap can reach a feature:
- the gap is blanked out before anything is computed, and
- everything learned from a reservoir's past (mean, standard deviation, seasonal curves, the
  link between water area and level) comes from its history: 2017-2022 without the years the
  gap touches. For gaps in 2023 or later the history is all of 2017-2022.

Models predict target = level - seasonal, where seasonal is baseline B0c. Levels are in standard
deviations of the history; level_mean and level_std convert them back to metres.

Water area is blank more than max_pass_age_days from a pass. A sensor with less than
min_sensor_history_days of history is blank throughout, because it cannot be scaled reliably.
"""

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.models.baselines import edge_line, predict_baselines, seasonal_curve

ONE_DAY = pd.Timedelta(days=1)
SENSORS = ("optical", "radar")
MIN_PAIRS = 30
MAX_PASS_AGE = pd.Timedelta(days=CONFIG["max_pass_age_days"])
CLIMATES = ["cold", "dry", "temperate", "tropical"]
PURPOSES = [
    "Flood control", "Hydroelectricity", "Irrigation", "Other or unknown", "Recreation", "Water supply"
]

GAUGE = [
    "level_before", "level_after", "anomaly_before", "anomaly_after",
    "change_before_7", "change_before_30", "change_after_7", "change_after_30",
    "seasonal", "linear_minus_seasonal",
    "gap_length", "days_since_start", "days_to_end", "season_sin", "season_cos",
    "log_area", "log_level_std", "climate", "purpose",
]
CLIMATE = [
    "rain_7", "rain_30", "rain_90", "temperature_30", "evaporation_30", "evaporation_90",
    "rain_in_gap", "rain_r", "rain_fit",
]
SATELLITE = [
    f"{sensor}_{name}"
    for sensor in SENSORS
    for name in ("before", "before_age", "after", "after_age", "in_gap", "r", "fit")
]
MODELS = {
    "M1": GAUGE,
    "M2": GAUGE + CLIMATE,
    "M3": GAUGE + SATELLITE,
    "M4": GAUGE + CLIMATE + SATELLITE,
}
# M4 with one sensor taken out. Kept apart from MODELS because they came after the final test.
SENSOR_MODELS = {
    f"M4_{sensor}": GAUGE + CLIMATE + [n for n in SATELLITE if n.startswith(sensor)]
    for sensor in SENSORS
}


def history_mask(days, skip_years=()):
    """Days in the training period, without the skipped years."""
    first, last = CONFIG["periods"]["train"]
    return (days >= first) & (days <= last) & ~days.year.isin(skip_years)


def anomaly(series, skip_years):
    """Series in standard deviations from its seasonal curve, both taken from the history."""
    past = series[history_mask(series.index, skip_years)].dropna()
    season = seasonal_curve((past - past.mean()) / past.std())
    return (series - past.mean()) / past.std() - season[series.index.day_of_year].to_numpy()


def water_anomaly(daily, skip_years):
    """Anomaly of a sensor's water area, or all blank if its history is too short."""
    if daily[history_mask(daily.index, skip_years)].count() < CONFIG["min_sensor_history_days"]:
        return daily * np.nan
    return anomaly(daily, skip_years)


def link_to_level(signal, level_anomaly, skip_years):
    """Correlation and slope of the level anomaly on a signal, over the history."""
    pairs = pd.DataFrame({"x": signal, "y": level_anomaly.reindex(signal.index)}).dropna()
    pairs = pairs[history_mask(pairs.index, skip_years)]
    if len(pairs) < MIN_PAIRS or pairs.x.std() == 0 or pairs.y.std() == 0:
        return np.nan, np.nan
    r = pairs.x.corr(pairs.y)
    return r, r * pairs.y.std() / pairs.x.std()


def change_in_gap(daily, days):
    """Daily values minus the line between the gap's edges, as B0c does for the level."""
    values = daily.reindex(days.union([days[0] - ONE_DAY, days[-1] + ONE_DAY])).to_numpy()
    return values[1:-1] - edge_line(values[0], values[-1], len(days))


class ReservoirFeatures:
    """Builds features for one reservoir, keeping results shared by gaps in the same years."""

    def __init__(self, level, water, climate, info):
        self.level = level
        self.info = info
        self.water = {
            sensor: area[~area.index.duplicated()].dropna().sort_index()
            for sensor, area in water.items()
        }
        self.water_daily = {}
        for sensor, area in self.water.items():
            every_day = level.index.union(area.index)
            near = area.reindex(every_day, method="nearest", tolerance=MAX_PASS_AGE).notna()
            self.water_daily[sensor] = area.reindex(every_day).interpolate("time").where(near)
        rain, heat = climate["rain"], climate["temperature"]
        evaporation = climate["evaporation"]
        self.climate = {
            "rain_7": rain.rolling(7).sum(),
            "rain_30": rain.rolling(30).sum(),
            "rain_90": rain.rolling(90).sum(),
            "temperature_30": heat.rolling(30).mean(),
            "evaporation_30": evaporation.rolling(30).sum(),
            "evaporation_90": evaporation.rolling(90).sum(),
        }
        self.rain = rain
        self.exogenous = {}

    def without_years(self, skip_years):
        """Climate and water anomalies for a history. These never use the gauge."""
        if skip_years not in self.exogenous:
            past = self.rain[history_mask(self.rain.index, skip_years)]
            extra_rain = self.rain - seasonal_curve(past)[self.rain.index.day_of_year].to_numpy()
            self.exogenous[skip_years] = {
                "climate": {k: anomaly(v, skip_years) for k, v in self.climate.items()},
                "water": {k: water_anomaly(v, skip_years) for k, v in self.water_daily.items()},
                # Running total of unusual rain, on the scale of a typical 90-day total.
                "rain_total": extra_rain.fillna(0).cumsum()
                / self.climate["rain_90"][past.index].std(),
            }
        return self.exogenous[skip_years]

    def build(self, gap):
        """One row per gap day with an observed level."""
        days = pd.date_range(gap.start, gap.end)
        level = self.level.copy()
        level[days] = np.nan  # Everything below sees only this copy, except the target.

        skip_years = tuple(sorted({gap.start.year, gap.end.year})) if gap.split == "train" else ()
        past = level[history_mask(level.index, skip_years)].dropna()
        mean, std = past.mean(), past.std()
        z = (level - mean) / std
        season = seasonal_curve((past - mean) / std)
        level_anomaly = z - season[z.index.day_of_year].to_numpy()
        baselines = predict_baselines(z, season, days)

        before, after = days[0] - ONE_DAY, days[-1] + ONE_DAY
        # Readings after the gap stop at the end of its period.
        readable = z[: CONFIG["periods"][gap.split][1]]
        rows = baselines.assign(
            level_before=z[before],
            level_after=z[after],
            anomaly_before=level_anomaly[before],
            anomaly_after=level_anomaly[after],
            linear_minus_seasonal=baselines["linear"] - baselines["seasonal"],
            gap_length=len(days),
            days_since_start=np.arange(1, len(days) + 1),
            days_to_end=np.arange(len(days), 0, -1),
            season_sin=np.sin(2 * np.pi * days.day_of_year / 365.25),
            season_cos=np.cos(2 * np.pi * days.day_of_year / 365.25),
            log_area=np.log(self.info["area_km2"]),
            log_level_std=np.log(std),
            climate=self.info["climate"],
            purpose=self.info["purpose"],
        )
        for n in (7, 30):
            shift = pd.Timedelta(days=n)
            rows[f"change_before_{n}"] = z[before] - readable.get(before - shift, np.nan)
            rows[f"change_after_{n}"] = readable.get(after + shift, np.nan) - z[after]

        other = self.without_years(skip_years)
        for name, values in other["climate"].items():
            rows[name] = values.reindex(days).to_numpy()
        rows["rain_in_gap"] = change_in_gap(other["rain_total"], days)
        rain_90 = other["climate"]["rain_90"]
        rows["rain_r"], slope = link_to_level(rain_90, level_anomaly, skip_years)
        rows["rain_fit"] = slope * change_in_gap(rain_90, days)

        for sensor in SENSORS:
            daily = other["water"][sensor]
            seen = daily[self.water[sensor].index]
            rows[f"{sensor}_r"], slope = link_to_level(seen, level_anomaly, skip_years)
            rows[f"{sensor}_in_gap"] = change_in_gap(daily, days)
            rows[f"{sensor}_fit"] = slope * rows[f"{sensor}_in_gap"]
            for side, index in (
                ("before", seen.index.searchsorted(days, side="right") - 1),
                ("after", seen.index.searchsorted(days, side="left")),
            ):
                found = (index >= 0) & (index < len(seen))
                index = index.clip(0, len(seen) - 1)
                age = np.abs((days - seen.index[index]).days)
                found &= (age <= MAX_PASS_AGE.days) & seen.notna().to_numpy()[index]
                rows[f"{sensor}_{side}"] = np.where(found, seen.to_numpy()[index], np.nan)
                rows[f"{sensor}_{side}_age"] = np.where(found, age, np.nan)

        truth = (self.level[days] - mean) / std
        rows["level"] = truth
        rows["target"] = truth - rows["seasonal"]
        rows = rows.assign(
            res_id=gap.res_id, split=gap.split, start=gap.start, level_mean=mean, level_std=std
        )
        rows = rows[truth.notna()].rename_axis("date").reset_index()
        rows["climate"] = pd.Categorical(rows["climate"], CLIMATES)
        rows["purpose"] = pd.Categorical(rows["purpose"], PURPOSES)
        return rows
