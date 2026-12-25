import numpy as np
import pandas as pd

from src.data.gee_extract import clean_radar


def make_passes(true_km2, bias):
    orbit = np.where(np.arange(len(true_km2)) % 2 == 0, 12, 49)
    noise = np.random.default_rng(0).normal(0, 0.1, len(true_km2))
    area = true_km2 + np.where(orbit == 49, bias, 0) + noise
    dates = pd.date_range("2020-01-01", periods=len(true_km2), freq="6D")
    return pd.DataFrame({"date": dates, "orbit": orbit, "water_m2": area * 1e6})


def test_removes_orbit_bias_and_bad_pass():
    true = np.linspace(60, 70, 60)
    passes = make_passes(true, bias=3)
    passes.loc[30, "water_m2"] -= 10e6
    cleaned = clean_radar(passes)
    assert passes.date[30] not in set(cleaned.date)
    gap = cleaned.water_km2 - np.interp(cleaned.date.astype("int64"), passes.date.astype("int64"), true)
    by_orbit = gap.groupby(cleaned.orbit).median()
    assert abs(by_orbit[12] - by_orbit[49]) < 0.3


def test_keeps_a_real_rise():
    true = np.r_[np.full(30, 60.0), np.full(30, 70.0)]
    cleaned = clean_radar(make_passes(true, bias=0))
    assert len(cleaned) >= 55
    assert cleaned.water_km2.iloc[-10:].mean() - cleaned.water_km2.iloc[:10].mean() > 9


def test_keeps_everything_when_too_few_passes():
    assert len(clean_radar(make_passes(np.array([60.0, 61.0]), bias=0))) == 2


def make_optical(true_km2, noise_km2=0.05):
    noise = np.random.default_rng(1).normal(0, noise_km2, len(true_km2))
    dates = pd.date_range("2020-01-02", periods=len(true_km2), freq="6D")
    return pd.DataFrame({"date": dates, "clear_fraction": 1.0, "water_m2": (true_km2 + noise) * 1e6})


def test_drops_an_orbit_that_ignores_the_water_level():
    true = 65 + 5 * np.sin(np.linspace(0, 12, 80))
    passes = make_passes(true, bias=0)
    junk = passes.orbit == 49
    passes.loc[junk, "water_m2"] = np.random.default_rng(2).normal(65e6, 1e6, junk.sum())
    assert set(clean_radar(passes, make_optical(true)).orbit) == {12}


def test_keeps_all_orbits_at_a_flat_lake():
    true = np.full(80, 65.0)
    assert set(clean_radar(make_passes(true, bias=1), make_optical(true)).orbit) == {12, 49}


def test_keeps_an_orbit_with_too_few_optical_images():
    true = 65 + 5 * np.sin(np.linspace(0, 12, 80))
    assert set(clean_radar(make_passes(true, bias=0), make_optical(true)[:10]).orbit) == {12, 49}
