import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import sensor_comparison  # noqa: E402
from src.data import satellite  # noqa: E402
from src.features.build_features import MODELS, SENSOR_MODELS  # noqa: E402


def test_each_model_leaves_out_exactly_one_sensor():
    assert list(MODELS) == ["M1", "M2", "M3", "M4"]  # The final test must not change.
    for model, other in (("M4_radar", "optical_"), ("M4_optical", "radar_")):
        expected = [name for name in MODELS["M4"] if not name.startswith(other)]
        assert SENSOR_MODELS[model] == expected and len(expected) < len(MODELS["M4"])


@pytest.mark.parametrize("check_radar", [True, False])
def test_radar_only_cleaning_never_sees_optical_data(check_radar, monkeypatch):
    days = pd.date_range("2020-01-01", periods=60)
    optical = pd.DataFrame({"date": days, "clear_fraction": 1.0, "water_m2": 1e6})
    seen = []

    def clean(passes, optical=None):
        seen.append(optical)
        return pd.DataFrame({"date": days, "water_km2": 1.0})

    monkeypatch.setattr(satellite, "load_export", lambda source, _: optical)
    monkeypatch.setattr(satellite, "clean_radar", clean)
    monkeypatch.setattr(
        satellite, "daily_climate", lambda _: pd.DataFrame({"temperature": 290.0}, index=days)
    )
    satellite.load_reservoir(7, check_radar)
    assert (seen[0] is not None) == check_radar


def test_only_radar_columns_may_change():
    def table(ids, radar, level):
        return {"res_id": np.array(ids), "radar_fit": np.array(radar), "level": np.array(level)}

    arrays = table([1, 2, 2], [0.0, 0, 0], [5.0, 6, 7])
    sensor_comparison.replace_radar(arrays, table([2, 2], [8.0, 9], [6.0, 7]))
    assert arrays["radar_fit"].tolist() == [0, 8, 9]
    with pytest.raises(AssertionError, match="level"):
        sensor_comparison.replace_radar(arrays, table([2, 2], [8.0, 9], [6.0, 0]))
