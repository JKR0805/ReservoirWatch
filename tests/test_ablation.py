import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.build_features import CLIMATES, MODELS, PURPOSES  # noqa: E402
from src.evaluation.metrics import basin_bootstrap, reservoir_scores, skill, tuning_score  # noqa: E402
from src.models import ablation  # noqa: E402


@pytest.fixture(scope="module")
def table():
    """Two reservoirs whose level is the linear baseline plus a multiple of radar_fit."""
    rng = np.random.default_rng(3)
    size = 4000
    rows = pd.DataFrame(rng.normal(size=(size, len(MODELS["M4"]))), columns=MODELS["M4"])
    rows["res_id"] = np.where(np.arange(size) < 1000, 1, 2)
    rows["gap_length"] = rng.choice([30, 90, 180], size)
    rows["climate"] = pd.Categorical(rng.choice(CLIMATES, size), CLIMATES)
    rows["purpose"] = pd.Categorical(rng.choice(PURPOSES, size), PURPOSES)
    rows["linear"], rows["persistence"] = rng.normal(size=(2, size))
    rows["level"] = rows["linear"] + 0.5 * rows["radar_fit"]
    rows["level_mean"], rows["level_std"] = 100.0, 2.0
    rows["date"] = pd.Timestamp("2020-02-28") + pd.to_timedelta(np.arange(size) % 700, "D")
    rows["start"] = pd.Timestamp("2020-02-28")
    rows.loc[::7, "optical_fit"] = np.nan
    return rows


def test_scores_match_hand_calculation():
    rows = pd.DataFrame(
        {"gap_length": 90, "res_id": [1, 1, 2, 2], "level": [0.0, 2, 1, 3], "level_std": [2, 2, 5, 5]}
    )
    scores = reservoir_scores(rows, np.array([3.0, 6, 1, 3])).loc[90]
    assert scores.loc[1, "rmse"] == pytest.approx(np.sqrt(12.5))  # Errors 3 and 4.
    assert scores.loc[1, "mae"] == pytest.approx(3.5)
    assert scores.loc[1, "mae_m"] == pytest.approx(7)
    assert scores.loc[1, "nse"] == pytest.approx(-11.5)
    # r = 1, spread ratio 1.5, bias 3.5.
    assert scores.loc[1, "kge"] == pytest.approx(1 - np.sqrt(0.5**2 + 3.5**2))
    assert scores.loc[2, ["rmse", "nse", "kge"]].tolist() == pytest.approx([0, 1, 1])
    assert tuning_score(pd.Series([1.0, np.e**2])) == pytest.approx(1)


def test_skill_is_paired():
    a, b = pd.Series([1.0, 3], [1, 2]), pd.Series([2.0, 2], [1, 2])
    assert skill(a, b).tolist() == [0.5, -0.5]
    with pytest.raises(ValueError):
        skill(a, b.iloc[::-1])


def test_bootstrap_draws_whole_basins():
    values = pd.Series([0.0] * 9 + [1.0], index=range(10))
    # Two basins, so each draw is all zeros, all ones or both: the interval must reach both ends.
    basins = pd.Series(["a"] * 9 + ["b"], index=range(10))
    assert basin_bootstrap(values, basins, 500, 1) == (0, 1)
    # Ten basins: a median of one would need five or more draws of the last reservoir.
    alone = pd.Series(range(10), index=range(10))
    assert basin_bootstrap(values, alone, 500, 1) == (0, 0)


def test_weights_balance_reservoirs_and_gap_lengths(table):
    weight = pd.Series(ablation.equal_weights(table))
    totals = weight.groupby([table["gap_length"], table["res_id"]]).sum()
    assert np.ptp(totals) < 1e-9 and weight.mean() == pytest.approx(1)


def test_saved_table_reads_back(table, tmp_path):
    ablation.save_table(table, tmp_path / "t.npz")
    loaded = ablation.load_table(tmp_path / "t.npz")
    assert (loaded["date"].to_numpy() == table["date"].to_numpy()).all()
    assert (loaded["climate"] == table["climate"].cat.codes).all()
    for name in ("optical_fit", "level", "linear"):
        np.testing.assert_allclose(loaded[name], table[name], rtol=1e-6)


def test_only_models_with_the_signal_learn_it(table, tmp_path):
    ablation.save_table(table, tmp_path / "t.npz")
    rows = ablation.load_table(tmp_path / "t.npz")
    train, held_out = rows[::2], rows[1::2]
    settings = {
        "base": "linear", "objective": "regression", "num_leaves": 7, "min_data_in_leaf": 20,
        "feature_fraction": 0.8, "lambda_l2": 0,
    }
    error = {}
    for model in ("M2", "M3"):
        features = ablation.feature_names(model)
        booster = ablation.fit(train, features, settings, 200, 1, 2)
        guess = ablation.predict(booster, held_out, features, "linear")
        error[model] = np.sqrt(np.mean((guess - held_out["level"]) ** 2))
        # Scoring in steps must agree with predicting in one go.
        stepped = ablation.score_by_trees(booster, held_out, features, "linear")[200]
        rmse = ablation.group_rmse(held_out, guess)
        assert stepped == pytest.approx(tuning_score(rmse.loc[90]))
        slow = reservoir_scores(held_out, guess)["rmse"]
        np.testing.assert_allclose(rmse, slow)
    assert error["M3"] < 0.15 < 0.45 < error["M2"]


def test_search_settings_are_fixed_and_distinct():
    trials = ablation.sample_settings()
    assert trials == ablation.sample_settings()
    assert len({tuple(t.values()) for t in trials}) == len(trials)
    assert set(ablation.CHANGE_AFTER).isdisjoint(ablation.feature_names("M4", False))
