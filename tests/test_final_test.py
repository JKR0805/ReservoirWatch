import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import final_test  # noqa: E402
import make_features  # noqa: E402
from src.features.build_features import CLIMATES, MODELS, PURPOSES  # noqa: E402
from src.features.masking import basin_folds  # noqa: E402


@pytest.fixture
def tables():
    """One row per reservoir and gap length for each period."""
    cohort = final_test.cohort_info()
    rng = np.random.default_rng(0)
    result = {}
    for split, day in (("train", "2020-05-01"), ("validate", "2023-05-01"), ("test", "2024-05-01")):
        ids = np.tile(cohort.index, 9)
        rows = pd.DataFrame(rng.normal(size=(len(ids), len(MODELS["M4"]))), columns=MODELS["M4"])
        rows["res_id"], rows["gap_length"] = ids, np.repeat([30, 90, 180], len(ids) // 3)
        rows["climate"] = pd.Categorical([CLIMATES[0]] * len(ids), CLIMATES)
        rows["purpose"] = pd.Categorical([PURPOSES[0]] * len(ids), PURPOSES)
        for name in ("persistence", "linear", "level"):
            rows[name] = rng.normal(size=len(ids))
        rows["level_mean"], rows["level_std"] = 0.0, 1.0
        rows["date"] = rows["start"] = pd.Timestamp(day)
        result[split] = rows
    return result


@pytest.fixture
def folders(tables, tmp_path, monkeypatch):
    monkeypatch.setattr(final_test, "FEATURES", tmp_path)
    monkeypatch.setattr(final_test, "RESULTS", tmp_path / "final")
    for name, rows in tables.items():
        rows.to_pickle(tmp_path / f"{name}.pkl")
    return tmp_path


def fake_models(monkeypatch, shift=0.0, calls=None):
    def seed_average(model, train, tables, threads):
        if calls is not None:
            calls.append((set(train["res_id"]), [set(t["res_id"]) for t in tables]))
        return [t["level"].to_numpy(float) + shift for t in tables]

    monkeypatch.setattr(final_test, "seed_average", seed_average)


def test_new_reservoirs_come_from_unseen_basins(folders, monkeypatch):
    calls = []
    fake_models(monkeypatch, calls=calls)
    final_test.predict("validate", ["M1"], ["new_reservoirs"], 1)
    basin = final_test.cohort_info()["basin"]
    assert len(calls) == basin_folds(final_test.cohort_info()).nunique()
    for trained, (scored,) in calls:
        assert not set(basin[list(trained)]) & set(basin[list(scored)])
    assert set().union(*(scored for _, (scored,) in calls)) == set(basin.index)
    # Every row gets the prediction for its own reservoir and day.
    saved = np.load(folders / "final" / "validate" / "new_reservoirs_M1.npy")
    np.testing.assert_allclose(saved, final_test.load("validate")["level"])


def test_the_test_needs_a_matching_rehearsal_and_runs_once(folders, monkeypatch):
    saved = folders / "final" / "test" / "temporal_M1.npy"
    fake_models(monkeypatch)
    with pytest.raises(SystemExit, match="Rehearse"):
        final_test.predict("test", ["M1"], ["temporal"], 1)
    final_test.predict("validate", ["M1"], ["temporal"], 1)
    fake_models(monkeypatch, shift=0.1)
    with pytest.raises(SystemExit, match="does not repeat"):
        final_test.predict("test", ["M1"], ["temporal"], 1)
    assert not saved.exists()
    fake_models(monkeypatch)
    final_test.predict("test", ["M1"], ["temporal"], 1)
    first = np.load(saved)
    np.testing.assert_allclose(first, final_test.load("test")["level"])
    fake_models(monkeypatch, shift=5)
    final_test.predict("test", ["M1"], ["temporal"], 1)
    np.testing.assert_array_equal(np.load(saved), first)


def test_report_covers_both_splits(folders, monkeypatch, capsys):
    fake_models(monkeypatch, shift=0.01)
    for period in ("validate", "test"):
        final_test.predict(period, list(MODELS), final_test.SPLITS, 1)
    final_test.report("test")
    assert "Headline: 0.000 (0.000 to 0.000)" in capsys.readouterr().out
    summary = pd.read_csv(folders / "final" / "test" / "summary.csv")
    assert set(summary["split"]) == set(final_test.SPLITS) and (summary["reservoirs"] == 60).all()


def test_a_table_with_the_wrong_period_is_refused(folders, tables):
    tables["test"].to_pickle(folders / "validate.pkl")
    with pytest.raises(ValueError, match="outside its period"):
        final_test.load("validate")


@pytest.mark.parametrize(
    "splits, last", [(("train", "validate"), "2023-12-31"), (("test",), "2025-08-31")]
)
def test_gauge_data_after_2023_is_read_only_for_the_test(splits, last, monkeypatch):
    seen = {}
    days = pd.date_range("2017-01-01", last)
    rng = np.random.default_rng(1)

    def load_level(res_id, last_day):
        seen["last_day"] = last_day
        return pd.Series(rng.normal(size=len(days)).cumsum(), index=days)

    weather = pd.DataFrame(
        rng.normal(size=(len(days), 3)), days, ["rain", "temperature", "evaporation"]
    )
    area = pd.Series(rng.normal(10, 1, len(days)), index=days)[::10]
    monkeypatch.setattr(make_features, "load_level", load_level)
    monkeypatch.setattr(
        make_features, "load_reservoir", lambda *_: ({"optical": area, "radar": area}, weather)
    )
    info = {"res_id": 7, "area_km2": 5.0, "climate": "dry", "purpose": "Irrigation"}
    rows = make_features.build_reservoir(info, splits)
    assert seen["last_day"] == last and set(rows["split"]) == set(splits)
    assert rows["date"].max() <= pd.Timestamp(last)
