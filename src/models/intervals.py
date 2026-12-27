"""Prediction intervals around M4: two quantile models, adjusted on 2023 to hold 90% of days."""

import numpy as np
import pandas as pd

from src.models.ablation import KEYS, equal_weights

COVERAGE = 0.9
QUANTILES = {"low": (1 - COVERAGE) / 2, "high": (1 + COVERAGE) / 2}
METHODS = ["fixed", "added", "scaled"]
MIN_WIDTH = 1e-3  # In standard deviations of the level. Avoids dividing by zero.


def group_mean(rows, values):
    """Mean over the days of each gap length and reservoir."""
    return pd.Series(np.asarray(values, float), rows.index).groupby([rows[k] for k in KEYS]).mean()


def pinball(truth, guess, quantile):
    """Loss that is lowest when guess is the given quantile of truth."""
    return np.maximum(quantile * (truth - guess), (quantile - 1) * (truth - guess))


def interval_score(truth, low, high):
    """Width plus a penalty for each miss. Rewards ranges that are narrow and still hold."""
    miss = np.maximum(low - truth, 0) + np.maximum(truth - high, 0)
    return high - low + 2 / (1 - COVERAGE) * miss


def weighted_quantile(values, weights, quantile):
    """Smallest value with at least this share of the weight at or below it."""
    order = np.argsort(values)
    share = np.cumsum(weights[order]) / np.sum(weights)
    return float(values[order][min(np.searchsorted(share, quantile), len(values) - 1)])


def _ends(method, middle, low, high):
    """Ends before calibration, and what one unit of shift is worth."""
    if method == "fixed":
        return middle, middle, np.ones(len(middle))
    low, high = np.minimum(low, high), np.maximum(low, high)
    return low, high, np.maximum(high - low, MIN_WIDTH) if method == "scaled" else np.ones(len(low))


def calibrate(method, rows, middle, low, high):
    """Shift for each gap length that makes the range hold 90% of days, reservoirs equal."""
    low, high, unit = _ends(method, middle, low, high)
    truth = rows["level"].to_numpy(float)
    needed = np.maximum(low - truth, truth - high) / unit
    weights, lengths = equal_weights(rows), rows["gap_length"].to_numpy()
    return {
        int(n): weighted_quantile(needed[lengths == n], weights[lengths == n], COVERAGE)
        for n in np.unique(lengths)
    }


def apply(method, shifts, rows, middle, low, high):
    """Calibrated ends. The range always contains M4's estimate."""
    low, high, unit = _ends(method, middle, low, high)
    move = rows["gap_length"].map(shifts).to_numpy(float) * unit
    return np.minimum(low - move, middle), np.maximum(high + move, middle)
