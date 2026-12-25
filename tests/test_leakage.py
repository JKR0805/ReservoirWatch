import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG  # noqa: E402
from src.features.build_features import MODELS, ReservoirFeatures  # noqa: E402
from src.features.masking import basin_folds, make_gaps  # noqa: E402

INFO = {"res_id": 7, "area_km2": 12.0, "climate": "dry", "purpose": "Irrigation"}
FEATURES = MODELS["M4"]
ONE_DAY = pd.Timedelta(days=1)
SPLITS = ("train", "validate", "test")


@pytest.fixture(scope="module")
def data():
    """Nearly nine years of made-up level, water area and climate."""
    rng = np.random.default_rng(1)
    days = pd.date_range("2017-01-01", "2025-08-31")
    season = np.sin(2 * np.pi * days.day_of_year / 365.25)
    level = pd.Series(100 + 2 * season + rng.normal(0, 0.1, len(days)).cumsum(), index=days)
    level[rng.random(len(days)) < 0.03] = np.nan
    area = level.interpolate() / 10 + rng.normal(0, 0.05, len(days))
    water = {"optical": area[::9], "radar": area[3::12]}
    climate = pd.DataFrame(
        {
            "rain": rng.gamma(0.3, 8, len(days)),
            "temperature": 290 + 8 * season,
            "evaporation": 4 + season,
        },
        index=days,
    )
    return level, water, climate


@pytest.fixture(scope="module")
def gaps(data):
    return make_gaps(data[0], INFO["res_id"], SPLITS)


def build(data, gap, level=None):
    return ReservoirFeatures(data[0] if level is None else level, *data[1:], INFO).build(gap)


def sample(gaps):
    """A few gaps of every split and length, including the last one of each."""
    for _, group in gaps.groupby(["split", "length"]):
        yield from group.iloc[sorted({0, len(group) // 2, len(group) - 1})].itertuples()


def test_values_inside_a_gap_change_no_feature(data, gaps):
    for gap in sample(gaps):
        level = data[0].copy()
        level[gap.start : gap.end] += np.random.default_rng(2).normal(50, 20, gap.length)
        original, changed = build(data, gap), build(data, gap, level)
        others = [*FEATURES, "persistence", "linear", "level_mean", "level_std"]
        pd.testing.assert_frame_equal(original[others], changed[others], check_exact=True)
        # The truth must change, or this test would prove nothing.
        assert (original["target"] - changed["target"]).abs().min() > 0


def test_readings_beside_a_gap_change_features(data, gaps):
    gap = gaps[gaps.split == "validate"].iloc[0]
    for day, column in ((gap.start - ONE_DAY, "level_before"), (gap.end + ONE_DAY, "level_after")):
        level = data[0].copy()
        level[day] += 1
        assert (build(data, gap)[column] != build(data, gap, level)[column]).all()


def test_scaling_and_seasonal_curve_use_training_years_only(data, gaps):
    level = data[0].copy()
    level["2023-01-01":] = level["2023-01-01":] * 3 + 40
    learned = ["level_mean", "level_std", "optical_r", "radar_r", "rain_r"]
    for gap in sample(gaps[gaps.split != "train"]):
        original, changed = build(data, gap), build(data, gap, level)
        assert (original[learned] == changed[learned]).all(axis=None)
        # The seasonal curve is what is left of B0c once the edge readings are taken out.
        curves = [
            rows["level_before"] - rows["anomaly_before"] for rows in (original, changed)
        ]
        np.testing.assert_allclose(*curves, atol=1e-9)


def test_training_gaps_learn_nothing_from_their_own_years(data, gaps):
    learned = ["level_mean", "level_std", "optical_r", "radar_r", "rain_r"]
    for gap in gaps[gaps.split == "train"].iloc[::15].itertuples():
        level = data[0].copy()
        in_years = level.index.year.isin([gap.start.year, gap.end.year])
        beside = (level.index == gap.start - ONE_DAY) | (level.index == gap.end + ONE_DAY)
        level[in_years & ~beside] += 40
        original, changed = build(data, gap), build(data, gap, level)
        assert (original[learned] == changed[learned]).all(axis=None)
        np.testing.assert_allclose(original["seasonal"], changed["seasonal"], atol=1e-9)


def test_training_gaps_ignore_later_periods(data, gaps):
    level = data[0].copy()
    level["2023-01-01":] += 40
    for gap in gaps[gaps.split == "train"].iloc[::15].itertuples():
        pd.testing.assert_frame_equal(build(data, gap), build(data, gap, level))
    # The last training gaps are the ones close enough to 2023 to be affected.
    for _, group in gaps[gaps.split == "train"].groupby("length"):
        gap = group.loc[group.end.idxmax()]
        pd.testing.assert_frame_equal(build(data, gap), build(data, gap, level))


def test_validation_gaps_ignore_the_test_period(data, gaps):
    level = data[0].copy()
    level["2024-01-01":] += 40
    for gap in gaps[gaps.split == "validate"].itertuples():
        pd.testing.assert_frame_equal(build(data, gap), build(data, gap, level))


def test_no_model_sees_the_answer_or_the_reservoir(data, gaps):
    hidden = {"level", "target", "res_id", "start", "date", "level_mean", "level_std", "split"}
    for columns in MODELS.values():
        assert not hidden & set(columns)
        assert set(columns) <= set(build(data, gaps.iloc[0]).columns)
    assert set(MODELS["M4"]) - set(MODELS["M2"]) == set(MODELS["M3"]) - set(MODELS["M1"])


def test_gaps_stay_inside_their_period_and_do_not_overlap(data, gaps):
    level = data[0]
    assert set(gaps.split) == set(SPLITS)
    for (split, length), group in gaps.groupby(["split", "length"]):
        first, last = map(pd.Timestamp, CONFIG["periods"][split])
        before, after = group.start - ONE_DAY, group.end + ONE_DAY
        assert (before >= first).all() and (after <= last).all()
        assert level[before].notna().all() and level[after].notna().all()
        assert ((group.end - group.start).dt.days + 1 == length).all()
        if split != "train":
            # At least one reading between a gap and the next.
            assert (group.start.iloc[1:].to_numpy() > after.iloc[:-1].to_numpy()).all()
    pd.testing.assert_frame_equal(gaps, make_gaps(level, INFO["res_id"], SPLITS))


def test_no_basin_is_in_two_folds():
    cohort = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "cohort_reservoirs.csv")
    fold = basin_folds(cohort)
    assert (fold.groupby(cohort.basin).nunique() == 1).all()
    assert fold.value_counts().between(11, 13).all()
