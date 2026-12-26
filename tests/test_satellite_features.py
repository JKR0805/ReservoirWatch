import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.build_features import SATELLITE, ReservoirFeatures  # noqa: E402

INFO = {"res_id": 7, "area_km2": 12.0, "climate": "dry", "purpose": "Irrigation"}
RADAR = [name for name in SATELLITE if name.startswith("radar")]
OPTICAL = [name for name in SATELLITE if name.startswith("optical")]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    days = pd.date_range("2017-01-01", "2023-12-31")
    level = pd.Series(rng.normal(0, 0.1, len(days)).cumsum(), index=days)
    area = 10 + level + rng.normal(0, 0.05, len(days))
    climate = pd.DataFrame(1.0, index=days, columns=["rain", "temperature", "evaporation"])
    climate["rain"] = rng.gamma(0.3, 8, len(days))
    climate["temperature"] += rng.normal(size=len(days))
    climate["evaporation"] += rng.normal(size=len(days))
    return level, area, climate


def build(data, radar, start="2023-03-01", split="validate"):
    level, area, climate = data
    start = pd.Timestamp(start)
    gap = pd.Series(
        {"start": start, "end": start + pd.Timedelta(days=89), "split": split, "res_id": 7}
    )
    water = {"optical": area[::9], "radar": radar}
    return ReservoirFeatures(level, water, climate, INFO).build(gap).set_index("date")


def test_regular_passes_leave_nothing_blank(data):
    assert build(data, data[1][::12])[SATELLITE].notna().all(axis=None)


def test_readings_far_from_a_pass_are_blank(data):
    radar = data[1][::12]
    # No radar from 2022 on: nothing in the gap is within reach of a pass.
    rows = build(data, radar[:"2021-12-31"])
    assert rows[[name for name in RADAR if name != "radar_r"]].isna().all(axis=None)
    assert rows["radar_r"].notna().all()  # Learned from 2017-2021, so still valid.
    assert rows[OPTICAL].notna().all(axis=None)


def test_a_reading_is_used_up_to_60_days(data):
    radar = data[1][::12]
    last = pd.Timestamp("2023-03-10")
    radar = pd.concat([radar[: last - pd.Timedelta(days=1)], data[1][[last]]])
    rows = build(data, radar)
    limit = last + pd.Timedelta(days=60)
    for name in ("radar_before", "radar_before_age"):
        assert rows.loc[:limit, name].notna().all()
        assert rows.loc[limit + pd.Timedelta(days=1) :, name].isna().all()
    assert rows["radar_before_age"].max() == 60


def test_a_sensor_with_short_history_is_blank(data):
    radar = data[1][::12]
    assert build(data, radar["2022-01-01":])[RADAR].isna().all(axis=None)
    assert build(data, radar["2020-10-01":])[RADAR].notna().all(axis=None)
    # Leaving out a training gap's own year can make the history too short.
    rows = build(data, radar["2020-10-01":], "2022-03-01", "train")
    assert rows[RADAR].isna().all(axis=None)
