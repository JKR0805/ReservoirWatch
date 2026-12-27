"""Scores per reservoir, skill against a reference, and basin bootstrap intervals."""

import numpy as np
import pandas as pd


def reservoir_scores(rows, prediction):
    """Scores for each gap length and reservoir, over all scored days of its gaps.

    rows needs gap_length, res_id, level and level_std. RMSE and MAE are in standard deviations;
    the columns ending in _m are in metres.
    """
    table = rows[["gap_length", "res_id", "level", "level_std"]].assign(prediction=prediction)

    def score(group):
        truth, guess = group["level"].to_numpy(float), group["prediction"].to_numpy(float)
        error = guess - truth
        metres = error * group["level_std"].to_numpy(float)
        spread = truth.std()
        nse = kge = np.nan
        if spread > 0:
            nse = 1 - np.mean(error**2) / spread**2
            # The 2012 KGE divides by the mean, which is near zero for standardized levels. This
            # form uses the difference in means over the truth's spread instead.
            r = np.corrcoef(truth, guess)[0, 1] if guess.std() > 0 else 0.0
            bias = error.mean() / spread
            kge = 1 - np.sqrt((r - 1) ** 2 + (guess.std() / spread - 1) ** 2 + bias**2)
        return pd.Series(
            {
                "rmse": np.sqrt(np.mean(error**2)),
                "mae": np.mean(np.abs(error)),
                "rmse_m": np.sqrt(np.mean(metres**2)),
                "mae_m": np.mean(np.abs(metres)),
                "nse": nse,
                "kge": kge,
            }
        )

    groups = table.groupby(["gap_length", "res_id"])
    return groups[["level", "level_std", "prediction"]].apply(score)


def tuning_score(rmse):
    """Mean log RMSE over reservoirs. Lower is better.

    Every reservoir counts equally, and it moves less from chance than a median would.
    """
    return float(np.log(rmse).mean())


def skill(rmse, reference):
    """1 - RMSE / reference RMSE, paired by reservoir. Above zero is better than the reference."""
    if not rmse.index.equals(reference.index):
        raise ValueError("scores cover different reservoirs")
    return 1 - rmse / reference


def basin_bootstrap(values, basins, samples, seed, statistic=np.median):
    """95% interval of the median, or another statistic, drawing whole river basins with replacement."""
    basins = basins.reindex(values.index)
    if basins.isna().any():
        raise ValueError("some reservoirs have no basin")
    groups = [group.to_numpy() for _, group in values.groupby(basins)]
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(groups), size=(samples, len(groups)))
    results = [statistic(np.concatenate([groups[i] for i in draw])) for draw in draws]
    return tuple(np.quantile(results, [0.025, 0.975]))
