import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import export_dashboard  # noqa: E402

DATA = ROOT / "docs" / "data"


@pytest.mark.parametrize(
    "raw, clean",
    [
        ("LAKE MENDOTA AT MADISON, WI", "Lake Mendota at Madison, WI"),
        ("Lk Houston nr Sheldon, TX", "Lake Houston near Sheldon, TX"),
        ("Ing. Rodrigo Gómez, N.L.", "Rodrigo Gómez, N.L."),
        ("ColoradoCity", "Colorado City"),
    ],
)
def test_names_are_readable(raw, clean):
    assert export_dashboard.clean_name(raw) == clean


def test_outages_are_in_metres_and_keep_missing_days():
    rows = pd.DataFrame(
        {
            "start": pd.Timestamp("2024-01-05"), "gap_length": 3,
            "date": pd.to_datetime(["2024-01-05", "2024-01-07"]),
            "level": [0.0, 1.0], "linear": [1.0, 1.0], "M2": [0.0, 1.0], "M4": [0.0, 3.0],
            "low": [-1.0, 2.0], "high": [1.0, 4.0],
            "level_mean": 100.0, "level_std": 2.0,
        }
    )
    (outage,) = export_dashboard.outages(rows, 2)
    assert outage["start"] == "2024-01-05"
    assert outage["linear"] == [102.0, None, 102.0]
    assert outage["low"] == [98.0, None, 104.0] and outage["high"] == [102.0, None, 108.0]
    assert outage["inside"] == [1, 2]
    assert outage["rmse"] == pytest.approx({"linear": 2**0.5, "M2": 0, "M4": 8**0.5}, abs=1e-4)


def test_published_page_data_matches_the_results():
    """The page's gains and errors must agree with the results in results/."""
    index = json.loads((DATA / "index.json").read_text("utf-8"))
    scores = pd.read_csv(ROOT / "results" / "temporal_scores.csv")
    scores = scores.set_index(["method", "gap_length", "res_id"])["rmse"]
    ranges = pd.read_csv(ROOT / "results" / "interval_reservoirs.csv")
    method = json.loads((ROOT / "configs" / "interval_model.json").read_text())["method"]
    ranges = ranges[(ranges["split"] == "temporal") & (ranges["method"] == method)]
    coverage = ranges.set_index(["gap_length", "res_id"])["coverage"]
    assert len(index) == 60
    for info in index:
        data = json.loads((DATA / f"{info['id']}.json").read_text("utf-8"))
        assert len(data["level"]) == 609  # January 2024 to August 2025.
        for length, gaps in data["outages"].items():
            m2, m4 = (scores[m, int(length), info["id"]] for m in ("M2", "M4"))
            assert info["gain"][length] == pytest.approx(1 - m4 / m2, abs=1e-3)
            inside, days = np.sum([gap["inside"] for gap in gaps], axis=0)
            assert inside / days == pytest.approx(coverage[int(length), info["id"]], abs=1e-3)
            for gap in gaps:
                low, middle, high = (np.array(gap[k], dtype=float) for k in ("low", "M4", "high"))
                known = np.isfinite(middle)
                assert (low[known] <= middle[known]).all() and (middle[known] <= high[known]).all()
                first = (pd.Timestamp(gap["start"]) - pd.Timestamp(data["first"])).days
                truth = np.array(data["level"][first : first + int(length)], dtype=float)
                error = np.array(gap["M4"], dtype=float) - truth
                assert np.sqrt(np.nanmean(error**2)) == pytest.approx(gap["rmse"]["M4"], abs=0.01)
