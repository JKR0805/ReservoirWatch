import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import prediction_intervals  # noqa: E402
from src.models import ablation, intervals  # noqa: E402


@pytest.fixture
def data():
    """Reservoir 2 has far more days and is ten times harder to predict than reservoir 1."""
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"res_id": np.repeat([1, 2], [1000, 9000]), "gap_length": 90})
    spread = np.where(rows["res_id"] == 1, 0.1, 1.0)
    middle = rng.normal(size=len(rows))
    rows["level"] = middle + spread * rng.normal(size=len(rows))
    return rows, middle, middle - spread, middle + spread


@pytest.mark.parametrize("method", intervals.METHODS)
def test_calibrated_ranges_hold_90_percent_with_reservoirs_equal(data, method):
    rows, middle, low, high = data
    shifts = intervals.calibrate(method, *data)
    low, high = intervals.apply(method, shifts, *data)
    assert (low <= middle).all() and (middle <= high).all()
    inside = rows["level"].between(low, high)
    assert intervals.group_mean(rows, inside).mean() == pytest.approx(0.9, abs=0.002)


def test_scaling_keeps_each_reservoir_at_90_percent(data):
    low, high = intervals.apply("scaled", intervals.calibrate("scaled", *data), *data)
    inside = data[0]["level"].between(low, high)
    assert intervals.group_mean(data[0], inside).tolist() == pytest.approx([0.9, 0.9], abs=0.03)


def test_crossed_ends_and_negative_shifts_still_give_a_range():
    rows = pd.DataFrame({"gap_length": [90, 90]})
    middle, low, high = np.array([0.0, 0]), np.array([1.0, -1]), np.array([-1.0, 1])
    low, high = intervals.apply("added", {90: -2.0}, rows, middle, low, high)
    assert low.tolist() == [0, 0] and high.tolist() == [0, 0]


def test_scores_match_hand_calculation():
    assert intervals.pinball(np.array([2.0, 0]), 1.0, 0.95).tolist() == pytest.approx([0.95, 0.05])
    score = intervals.interval_score(np.array([0.0, 3]), np.array([-1.0, -1]), np.array([1.0, 1]))
    assert score.tolist() == pytest.approx([2, 2 + 20 * 2])


def test_quantile_settings_reach_lightgbm():
    rng = np.random.default_rng(1)
    names = ablation.feature_names("M4")
    rows = pd.DataFrame(rng.random((4000, len(names))), columns=names)
    rows["climate"] = rows["purpose"] = 0
    rows["res_id"], rows["gap_length"], rows["linear"] = 1, 90, 0.0
    rows["level"] = rng.normal(size=len(rows))
    for end, share in intervals.QUANTILES.items():
        settings = {"base": "linear", "objective": "quantile", "alpha": share, "num_leaves": 4}
        guess = ablation.predict(ablation.fit(rows, names, settings, 30, 1, 1), rows, names, "linear")
        assert (rows["level"] < guess).mean() == pytest.approx(share, abs=0.04)


def test_2023_ranges_are_calibrated_on_other_basins(data, monkeypatch):
    seen = []

    def calibrate(method, rows, *_):
        seen.append(set(rows["res_id"]))
        return {90: 0.0}

    monkeypatch.setattr(intervals, "calibrate", calibrate)
    prediction_intervals.cross_calibrated("added", *data, pd.Series({1: 0, 2: 1}))
    assert seen == [{2}, {1}]


def test_frozen_settings_are_not_replaced(tmp_path, monkeypatch):
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps({"trees": 123}))
    monkeypatch.setattr(prediction_intervals, "FROZEN_PATH", path)
    assert prediction_intervals.chosen_trees() == 123  # Works without the tuning files.
    with pytest.raises(SystemExit, match="already exists"):
        prediction_intervals.calibrate()
