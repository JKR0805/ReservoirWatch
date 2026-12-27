"""LightGBM models M1-M4: shared settings, weights, training and prediction."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import CONFIG
from src.features.build_features import CLIMATES, MODELS, PURPOSES, SENSOR_MODELS
from src.evaluation.metrics import tuning_score

TUNING = CONFIG["tuning"]
CATEGORIES = {"climate": CLIMATES, "purpose": PURPOSES}
# Often blank in 2023 but rarely in training. Kept or dropped for all models, judged on M1.
CHANGE_AFTER = ["change_after_7", "change_after_30"]
KEYS = ["gap_length", "res_id"]


def save_table(table, path):
    """Write a feature table as plain arrays, which any pandas version can read."""
    arrays = {}
    for name in dict.fromkeys(MODELS["M4"] + ["persistence", "linear", "level", "level_mean"]
                              + ["level_std", "res_id", "date", "start"]):
        values = table[name]
        if name in CATEGORIES:
            if list(values.cat.categories) != CATEGORIES[name] or values.isna().any():
                raise ValueError(f"unexpected {name} values")
            arrays[name] = values.cat.codes.to_numpy("int8")
        elif name in ("date", "start"):
            arrays[name] = values.to_numpy("datetime64[D]").astype("int32")
        elif name in ("res_id", "gap_length"):
            arrays[name] = values.to_numpy("int32")
        else:
            arrays[name] = values.to_numpy("float32")
    np.savez_compressed(path, **arrays)


def load_table(path):
    """Read a table from save_table. Climate and purpose stay as integer codes."""
    with np.load(path, allow_pickle=False) as arrays:
        table = pd.DataFrame({name: arrays[name] for name in arrays.files})
    for name in ("date", "start"):
        table[name] = table[name].to_numpy().astype("datetime64[D]").astype("datetime64[s]")
    return table


def equal_weights(rows):
    """Weights that let every reservoir and gap length count equally. Their mean is 1."""
    size = rows.groupby(KEYS)["level"].transform("size")
    weight = 1 / size
    return (weight / weight.mean()).to_numpy()


def sample_settings():
    """The settings that every model tries: first_trials, then random ones. No duplicates."""
    space = TUNING["space"]
    rng = np.random.default_rng(CONFIG["seed"])
    trials = [dict(trial) for trial in TUNING["first_trials"]]
    while len(trials) < TUNING["trials"]:
        trial = {name: options[rng.integers(len(options))] for name, options in space.items()}
        if trial not in trials:
            trials.append(trial)
    return trials


def feature_names(model, keep_change_after=TUNING["keep_change_after"]):
    names = (MODELS | SENSOR_MODELS)[model]
    return [name for name in names if keep_change_after or name not in CHANGE_AFTER]


def fit(rows, features, settings, trees, seed, threads):
    """Train on level minus the chosen baseline."""
    settings = dict(settings)
    base = settings.pop("base")
    data = lgb.Dataset(
        rows[features].to_numpy("float32"),
        label=(rows["level"] - rows[base]).to_numpy(),
        weight=equal_weights(rows),
        feature_name=features,
        categorical_feature=[name for name in features if name in CATEGORIES],
        params={"verbosity": -1},
    )
    params = {
        **settings,
        "learning_rate": TUNING["learning_rate"],
        "alpha": 0.5,  # Used by huber only: errors above half a standard deviation count less.
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "seed": seed,
        "num_threads": threads,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    return lgb.train(params, data, num_boost_round=trees)


def predict(booster, rows, features, base, trees=None):
    return booster.predict(rows[features].to_numpy("float32"), num_iteration=trees) + rows[
        base
    ].to_numpy(float)


def group_rmse(rows, prediction):
    """RMSE for each gap length and reservoir. Same as reservoir_scores, but fast."""
    squared = (rows["level"].to_numpy(float) - prediction) ** 2
    return np.sqrt(pd.Series(squared, rows.index).groupby([rows[k] for k in KEYS]).mean())


def score_by_trees(booster, rows, features, base):
    """Tuning score on the primary gap length after every tree_step trees."""
    rows = rows[rows["gap_length"] == CONFIG["primary_gap_length"]]
    matrix, step = rows[features].to_numpy("float32"), TUNING["tree_step"]
    total, scores = rows[base].to_numpy(float), {}
    for start in range(0, booster.current_iteration(), step):
        total = total + booster.predict(matrix, start_iteration=start, num_iteration=step)
        scores[start + step] = tuning_score(group_rmse(rows, total))
    return scores


def tune(model, train, validate, threads):
    """Best score of every trial, on 2023."""
    features, results = feature_names(model), []
    for number, settings in enumerate(sample_settings()):
        booster = fit(train, features, settings, TUNING["max_trees"], CONFIG["seed"], threads)
        scores = score_by_trees(booster, validate, features, settings["base"])
        trees = min(scores, key=scores.get)
        results.append(
            {
                "model": model, "trial": number,
                **settings, "trees": trees, "score": scores[trees],
            }
        )
        print(results[-1], flush=True)
    return pd.DataFrame(results)
