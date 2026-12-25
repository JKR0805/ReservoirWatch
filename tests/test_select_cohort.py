import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import select_cohort  # noqa: E402
from select_pilot import distance_km  # noqa: E402

PILOT = [0, 1, 100]
PLACES = {"USA": 8, "Mexico": 4, "Australia": 3}


@pytest.fixture
def candidates(monkeypatch):
    monkeypatch.setattr(select_cohort, "COUNTRY_COUNTS", PLACES)
    rows = [
        {
            "res_id": first_id + i,
            "country": country,
            "lat": lat,
            "lon": i * step,  # At 0.4 degrees, neighbours are closer than 50 km.
            "climate": "dry" if i % 3 else "cold",
            "purpose": "Irrigation" if i % 2 else "Recreation",
            "size": "small",
            "basin": first_id + i // 4,
        }
        for country, first_id, lat, count, step in
        [("USA", 0, 0, 60, 0.4), ("Mexico", 100, 20, 30, 0.4), ("Australia", 200, -20, 5, 0.6)]
        for i in range(count)
        if first_id + i != 1 or country != "USA"
    ]
    extra = {**rows[0], "res_id": 1, "lon": 50.0, "basin": 99}
    return pd.DataFrame([*rows, extra]).set_index("res_id", drop=False)


def check(cohort):
    assert cohort.res_id.is_unique and len(cohort) == sum(PLACES.values())
    assert set(PILOT) <= set(cohort.res_id)
    rows = [row for _, row in cohort.iterrows()]
    assert all(distance_km(a, b) >= 50 for a, b in combinations(rows, 2))


def test_first_choice_and_rerun(candidates):
    cohort = select_cohort.choose(candidates, PILOT)
    check(cohort)
    assert cohort.country.value_counts().to_dict() == PLACES
    assert cohort.basin.nunique() > len(cohort) * 0.8
    again = select_cohort.choose(candidates, PILOT, cohort.res_id.tolist())
    assert again.res_id.tolist() == cohort.res_id.tolist()


def test_exclude_then_restore(candidates):
    ids = select_cohort.choose(candidates, PILOT).res_id.tolist()
    out = [i for i in ids if i not in PILOT and i < 100][:2]
    replaced = select_cohort.choose(candidates.drop(index=out), PILOT, ids)
    check(replaced)
    assert set(ids) - set(out) <= set(replaced.res_id)
    restored = select_cohort.choose(candidates, PILOT, replaced.res_id.tolist(), out)
    check(restored)
    assert set(out) <= set(restored.res_id)


def test_spare_places_move_and_return(candidates):
    ids = select_cohort.choose(candidates, PILOT).res_id.tolist()
    out = [i for i in ids if i >= 200]
    short = select_cohort.choose(candidates.drop(index=out), PILOT, ids)
    check(short)
    assert short.country.value_counts()["USA"] > PLACES["USA"]
    restored = select_cohort.choose(candidates, PILOT, short.res_id.tolist(), out)
    check(restored)
    assert restored.country.value_counts().to_dict() == PLACES
