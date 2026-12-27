"""Break down the final test results: where satellite data helps, and what the models use.

    python scripts/error_analysis.py

Run after final_test.py. Writes tables to results/ and charts to results/figures/. The
breakdowns were made after the test was scored, so they are exploratory.
"""

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import final_test  # noqa: E402
from src.config import CONFIG  # noqa: E402
from src.data.growl_loader import load_level  # noqa: E402
from src.data.satellite import load_reservoir  # noqa: E402
from src.evaluation.metrics import basin_bootstrap, skill  # noqa: E402
from src.features.build_features import CLIMATE, SATELLITE  # noqa: E402
from src.models import ablation  # noqa: E402

OUT = ROOT / "results"
SOURCE = final_test.RESULTS / "test"
LENGTHS, PRIMARY = CONFIG["gap_lengths"], CONFIG["primary_gap_length"]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {  # Label and colour of each method in the charts.
    "M4": ("Gauge + weather + satellite", "#257de0"),
    "M2": ("Gauge + weather", "#f47230"),
    "linear": ("Linear interpolation", "#00b894"),
}


def interval(values, basins):
    return basin_bootstrap(values, basins, CONFIG["bootstrap_samples"], CONFIG["seed"])


def thirds(values, names):
    """Three groups of equal size, from low to high, with their ranges in the label."""
    group = pd.qcut(values.rank(method="first"), 3, labels=False)
    spans = values.groupby(group).agg(["min", "max"])
    label = {i: f"{names[i]} ({spans['min'][i]:.2g} to {spans['max'][i]:.2g})" for i in range(3)}
    return group.map(label)


def describe_reservoirs(table):
    """Traits of each reservoir. Links to the level use 2017-2022 only."""
    traits, passes = final_test.cohort_info(), []
    first, last = CONFIG["periods"]["train"]
    test_first, test_last = CONFIG["periods"]["test"]
    months = len(pd.period_range(test_first, test_last, freq="M"))
    links = table.groupby("res_id")[["optical_r", "radar_r"]].first()
    traits["link_r"] = links.max(axis=1)
    for res_id in traits.index:
        water, _ = load_reservoir(res_id)
        level = load_level(res_id)
        sensor = links.loc[res_id].idxmax().removesuffix("_r")
        pairs = pd.concat([water[sensor], level], axis=1, join="inner")[first:last].dropna()
        slope = np.polyfit(pairs.iloc[:, 1], pairs.iloc[:, 0], 1)[0]
        traits.loc[res_id, "area_change"] = 100 * slope / pairs.iloc[:, 0].median()
        clear = water["optical"][test_first:test_last]
        traits.loc[res_id, "clear_images"] = len(clear) / months
        for name, area in water.items():
            count = area.groupby(area.index.year).size()
            passes.append(count.rename((name, res_id)))
    passes = pd.concat(passes, axis=1).fillna(0)
    return traits, passes.T.groupby(level=0).median().T.rename_axis("year")


def group_table(gain, traits):
    """Median skill of M4 against M2 at the primary gap length in each group."""
    low_high = ["Low", "Middle", "High"]
    groups = {
        "Link between water area and level, r": thirds(traits["link_r"], low_high),
        "Area change per metre of level, %": thirds(traits["area_change"], low_high),
        "Clear optical images per month": thirds(traits["clear_images"], low_high),
        "Surface area, km2": thirds(traits["area_km2"], low_high),
        "Climate": traits["climate"],
        "Dam purpose": traits["purpose"],
        "Country": traits["country"],
    }
    rows = []
    for factor, labels in groups.items():
        order = {word: place for place, word in enumerate(low_high)}
        for label in sorted(labels.unique(), key=lambda x: (order.get(x.split()[0], 0), x)):
            part = gain[labels == label]
            enough = traits["basin"][part.index].nunique() >= 5
            low, high = interval(part, traits["basin"]) if enough else (np.nan, np.nan)
            rows.append(
                {
                    "factor": factor, "group": label, "reservoirs": len(part),
                    "median_skill": part.median(), "low": low, "high": high,
                    "improved": (part > 0).mean(),
                }
            )
    return pd.DataFrame(rows)


def by_image_age(table, predictions, basins):
    """Skill on days split by the distance to the nearest clear optical image."""
    rows = table[table["gap_length"] == PRIMARY]
    age = rows[["optical_before_age", "optical_after_age"]].min(axis=1).fillna(np.inf)
    label = pd.cut(age, [-1, 5, 15, np.inf], labels=["0-5 days", "6-15 days", "over 15 days"])
    result = []
    for name in label.cat.categories:
        part = rows[label == name]
        rmse = {
            m: ablation.group_rmse(part, predictions[m][part.index]).loc[PRIMARY]
            for m in ("M2", "M4")
        }
        gain = skill(rmse["M4"], rmse["M2"])
        low, high = interval(gain, basins)
        result.append(
            {
                "nearest_clear_image": name, "share_of_days": len(part) / len(rows),
                "reservoirs": len(gain), "median_skill": gain.median(), "low": low, "high": high,
            }
        )
    return pd.DataFrame(result)


def feature_group(name):
    if name in SATELLITE:
        return "Radar water area" if name.startswith("radar") else "Optical water area"
    if name in CLIMATE:
        return "Weather"
    if name.startswith(("level_", "anomaly_", "change_", "seasonal", "linear_")):
        return "Gauge readings and seasonal curve"
    if name in ("climate", "purpose", "log_area", "log_level_std"):
        return "Reservoir traits"
    return "Position in the gap and time of year"


def shap_shares(table):
    """Mean absolute SHAP value of each feature group in M2 and M4, for 90-day gaps.

    Contributions are added up within a group first, so features that cancel out do not count.
    One seed, every tenth day, and every reservoir weighs the same.
    """
    train = final_test.load("train")
    rows = table[table["gap_length"] == PRIMARY].iloc[::10]
    result = {}
    for model in ("M2", "M4"):
        settings = dict(final_test.FROZEN["settings"][model])
        trees, features = settings.pop("trees"), ablation.feature_names(model)
        booster = ablation.fit(train, features, settings, trees, CONFIG["seed"], 6)
        values = booster.predict(rows[features].to_numpy("float32"), pred_contrib=True)[:, :-1]
        parts = pd.DataFrame(values, index=rows["res_id"].to_numpy(), columns=features)
        grouped = parts.T.groupby(feature_group).sum().T.abs()
        result[model] = grouped.groupby(level=0).mean().mean()
    return pd.DataFrame(result).rename_axis("feature_group").sort_values("M4", ascending=False)


def tidy(axis, title, subtitle):
    axis.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=24)
    axis.text(0, 1.03, subtitle, transform=axis.transAxes, fontsize=9, color=MUTED)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(AXIS)
    axis.tick_params(colors=MUTED, length=0, labelsize=9)
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)


def plot_headline(rmse, basins):
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6), width_ratios=[1.45, 1])
    for shift, name in zip((-3, 0, 3), ("linear", "M2", "M4")):
        label, color = STYLE[name]
        middle = [rmse[name][n].median() for n in LENGTHS]
        spans = [interval(rmse[name][n], basins) for n in LENGTHS]
        errors = np.abs(np.array(spans).T - middle)
        left.errorbar(
            np.array(LENGTHS) + shift, middle, errors, color=color, label=label, linewidth=2,
            marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5,
            elinewidth=1.2,
        )
        left.text(188, middle[-1], f"{middle[-1]:.2f}", va="center", fontsize=9.5, color=INK)
    left.set_xticks(LENGTHS, [f"{n} days" for n in LENGTHS])
    left.set_xlim(18, 200)
    left.set_ylim(0)
    left.set_xlabel("Length of the gauge outage")
    left.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    tidy(left, "Error grows with the outage, least with satellite data",
         "Median RMSE per reservoir, in standard deviations of its level")

    for spot, n in enumerate(LENGTHS):
        gain = 100 * skill(rmse["M4"][n], rmse["M2"][n])
        low, high = interval(gain, basins)
        middle = gain.median()
        right.errorbar(
            spot, middle, [[middle - low], [high - middle]], color=STYLE["M4"][1], marker="o",
            markersize=9, markeredgecolor="white", markeredgewidth=1.5, elinewidth=2,
        )
        text = f"{abs(middle):.0f}%" if abs(middle) < 0.5 else f"{middle:+.0f}%"
        right.text(spot + 0.12, middle, text, va="center", fontsize=9.5, color=INK,
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=5)
    right.axhline(0, color=MUTED, linewidth=1.5, dashes=(6, 4))
    right.set_xticks(range(len(LENGTHS)), [f"{n} days" for n in LENGTHS])
    right.set_xlim(-0.5, len(LENGTHS) - 0.3)
    right.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    right.set_xlabel("Length of the gauge outage")
    tidy(right, "What satellite data adds", "Error reduction against gauge + weather, median")
    figure.text(0.01, 0.005, "60 reservoirs, January 2024 to August 2025. Bars are 95% intervals "
                "from resampling river basins.", fontsize=8.5, color=MUTED)
    figure.tight_layout(rect=(0, 0.035, 1, 1), w_pad=3)
    figure.savefig(OUT / "figures" / "error_by_gap_length.png", dpi=170)
    plt.close(figure)


def plot_link(gain, traits):
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.axhline(0, color=MUTED, linewidth=1.5, dashes=(6, 4))
    axis.scatter(traits["link_r"], 100 * gain[traits.index], s=52, color=STYLE["M4"][1],
                 alpha=0.85, edgecolor="white", linewidth=1.2)
    axis.set_xlabel("Correlation of water area with the gauge, 2017-2022, better sensor")
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    tidy(axis, "Where water area tracks the gauge, satellite data helps more",
         "Error reduction against gauge + weather for 90-day outages, one dot per reservoir")
    figure.tight_layout()
    figure.savefig(OUT / "figures" / "skill_by_link.png", dpi=170)
    plt.close(figure)


def single_outages(table, predictions):
    """Error of M2 and M4 per outage, by how hard it is for linear interpolation.

    Sorting by the error of M2 or M4 would favour the other one, so a third method decides.
    """
    keys = [table["gap_length"], table["res_id"], table["start"]]
    rmse = pd.DataFrame(
        {
            m: np.sqrt(((table["level"] - predictions[m]) ** 2).groupby(keys).mean())
            for m in ("linear", "M2", "M4")
        }
    )
    third = rmse["linear"].groupby("gap_length").rank(pct=True, method="first")
    names = ["Easiest third", "Middle third", "Hardest third"]
    rmse["difficulty"] = pd.cut(third, [0, 1 / 3, 2 / 3, 1], labels=names)
    rmse["better"] = rmse["M4"] < rmse["M2"]
    every = rmse.assign(difficulty="All")
    grouped = pd.concat([every, rmse.sort_values(["gap_length", "difficulty"])]).groupby(
        ["gap_length", "difficulty"], sort=False
    )
    return grouped.agg(
        outages=("better", "size"), share_better_with_satellite=("better", "mean"),
        mean_rmse_M2=("M2", "mean"), mean_rmse_M4=("M4", "mean"),
    )


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    table = final_test.load("test")
    predictions = {name: table[name].to_numpy(float) for name in final_test.BASELINES}
    for model in ("M1", "M2", "M3", "M4"):
        predictions[model] = np.load(SOURCE / f"temporal_{model}.npy")
    for name in ("summary", "temporal_scores", "new_reservoirs_scores"):
        shutil.copy(SOURCE / f"{name}.csv", OUT / f"{name}.csv")

    rmse = {name: ablation.group_rmse(table, p) for name, p in predictions.items()}
    traits, passes = describe_reservoirs(table)
    basins = traits["basin"]
    gain = skill(rmse["M4"][PRIMARY], rmse["M2"][PRIMARY])
    groups, ages = group_table(gain, traits), by_image_age(table, predictions, basins)
    shares = shap_shares(table)
    each = traits.drop(columns=["hylak_id", "gdw_id", "in_pilot"]).assign(
        rmse_linear=rmse["linear"][PRIMARY], rmse_M2=rmse["M2"][PRIMARY],
        rmse_M4=rmse["M4"][PRIMARY], skill=gain,
    )
    for name, frame, index in (
        ("groups", groups, False), ("image_age", ages, False), ("shap", shares, True),
        ("single_outages", single_outages(table, predictions), True),
        ("reservoirs", each.sort_values("skill"), True), ("passes_per_year", passes, True),
    ):
        frame.round(4).to_csv(OUT / f"{name}.csv", index=index)
        if name != "reservoirs":
            print("\n", frame.round(3).to_string(index=index))
    print("\nRank correlation with the gain")
    print(each[["link_r", "area_change", "clear_images", "area_km2", "rmse_M2", "skill"]]
          .corr("spearman")["skill"].round(2).to_string())
    plot_headline(rmse, basins)
    plot_link(gain, traits)


if __name__ == "__main__":
    main()
