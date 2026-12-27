import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import error_analysis  # noqa: E402
from src.features.build_features import CLIMATE, GAUGE, SATELLITE  # noqa: E402


def test_thirds_are_equal_and_ordered():
    values = pd.Series([5.0, 1, 3, 3, 9, 7])
    labels = error_analysis.thirds(values, ["Low", "Middle", "High"])
    assert labels.str.split().str[0].tolist() == ["Middle", "Low", "Low", "Middle", "High", "High"]


def test_feature_groups_keep_the_sources_apart():
    group = error_analysis.feature_group
    assert {group(n) for n in SATELLITE} == {"Radar water area", "Optical water area"}
    assert {group(n) for n in CLIMATE} == {"Weather"}
    assert not {group(n) for n in GAUGE} & {"Radar water area", "Optical water area", "Weather"}


def test_single_outages_counts_each_gap_once():
    rows = pd.DataFrame(
        {"gap_length": 90, "res_id": 1, "start": list("aabbcc"), "level": 0.0}
    )
    guesses = {
        "linear": pd.Series([1.0, 1, 2, 2, 3, 3]),
        "M2": pd.Series([1.0, 1, 1, 1, 2, 2]),
        "M4": pd.Series([2.0, 2, 1, 0, 1, 1]),
    }
    result = error_analysis.single_outages(rows, guesses).loc[90]
    assert result["outages"].to_dict() == {
        "All": 3, "Easiest third": 1, "Middle third": 1, "Hardest third": 1
    }
    assert result["share_better_with_satellite"].tolist() == [2 / 3, 0, 1, 1]
    assert result.loc["Hardest third", ["mean_rmse_M2", "mean_rmse_M4"]].tolist() == [2, 1]
