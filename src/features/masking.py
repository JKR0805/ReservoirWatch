"""Simulated gauge outages, and folds that keep river basins together."""

import numpy as np
import pandas as pd

from src.config import CONFIG

ONE_DAY = pd.Timedelta(days=1)
SPLITS = list(CONFIG["periods"])


def make_gaps(level, res_id, splits=("train", "validate")):
    """Table of gaps for one reservoir: res_id, split, length, start and end (both inclusive).

    A gap needs a reading on the day before and the day after, both inside its period, and
    enough observed days to score. Starts depend only on the seed, the reservoir and the
    gauge's missing days, so every method gets the same gaps.
    """
    observed = level.notna()
    rows = []
    for split in splits:
        first, last = map(pd.Timestamp, CONFIG["periods"][split])
        if last > level.index[-1]:
            raise ValueError(f"the level series ends before the {split} period does")
        for length in CONFIG["gap_lengths"]:
            rng = np.random.default_rng([CONFIG["seed"], res_id, SPLITS.index(split), length])

            def usable(start):
                days = pd.date_range(start, periods=length)
                edges = observed[start - ONE_DAY] and observed[days[-1] + ONE_DAY]
                return edges and observed[days].mean() >= CONFIG["min_truth_share"]

            latest = last - pd.Timedelta(days=length)
            if split == "train":
                step = CONFIG["train_gap_step_days"]
                start = first + pd.Timedelta(days=1 + int(rng.integers(step)))
                starts = [s for s in pd.date_range(start, latest, freq=f"{step}D") if usable(s)]
            else:
                # Pack gaps one after another, with the spare days as a random offset. One
                # reading separates neighbours. Missing edge readings push a gap later.
                spare = ((last - first).days) % (length + 1)
                start = first + pd.Timedelta(days=1 + int(rng.integers(spare + 1)))
                starts = []
                while start <= latest:
                    if usable(start):
                        starts.append(start)
                        start += pd.Timedelta(days=length + 1)
                    else:
                        start += ONE_DAY
            rows += [
                {
                    "res_id": res_id,
                    "split": split,
                    "length": length,
                    "start": start,
                    "end": start + pd.Timedelta(days=length - 1),
                }
                for start in starts
            ]
    return pd.DataFrame(rows, columns=["res_id", "split", "length", "start", "end"])


def basin_folds(cohort, folds=5):
    """Fold number per reservoir. All reservoirs in a river basin share a fold."""
    sizes = cohort.groupby("basin").size()
    order = np.random.default_rng(CONFIG["seed"]).permutation(sizes.index)
    totals = [0] * folds
    fold_of = {}
    # Largest basins first, each into the smallest fold so far. The random order breaks ties.
    for basin in sorted(order, key=lambda b: -sizes[b]):
        fold_of[basin] = totals.index(min(totals))
        totals[fold_of[basin]] += sizes[basin]
    return cohort["basin"].map(fold_of)
