"""Gap-filling baselines that use gauge readings only: B0a, B0b and B0c in PLAN.md."""

import numpy as np
import pandas as pd


def seasonal_curve(train):
    """Mean for each day of year, smoothed over 15 days and wrapped at year end."""
    curve = train.groupby(train.index.day_of_year).mean().reindex(range(1, 367))
    curve = curve.interpolate(limit_direction="both")
    wrapped = pd.concat([curve] * 3).rolling(15, center=True).mean()
    return pd.Series(wrapped.to_numpy()[366:732], index=range(1, 367))


def edge_line(before, after, length):
    """Straight line between the readings on both sides of a gap, at the gap's days."""
    return np.linspace(before, after, length + 2)[1:-1]


def predict_baselines(z, season, days):
    """Predictions for the gap days. Reads z only on the day before and the day after.

    z is the normalized level and season its value for each day of year.
    """
    one_day = pd.Timedelta(days=1)
    before, after = days[0] - one_day, days[-1] + one_day
    z0, z1 = z[before], z[after]
    offset = edge_line(z0 - season[before.day_of_year], z1 - season[after.day_of_year], len(days))
    return pd.DataFrame(
        {
            "persistence": z0,
            "linear": edge_line(z0, z1, len(days)),
            "seasonal": season[days.day_of_year].to_numpy() + offset,
        },
        index=days,
    )
