"""Summarize the output of audit_growl.py: cohort size, countries and baseline errors.

    python scripts/report_growl_audit.py <audit.csv>
"""

import sys

import pandas as pd

BASELINES = ("persistence", "seasonal_one_sided", "linear", "seasonal_two_sided")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    audit = pd.read_csv(sys.argv[1], low_memory=False)
    daily = audit[(audit.Type == "Station") & (audit.Temporal_Resolution == "Daily")]
    print(f"Daily in-situ gauges: {len(daily)}")

    for name in ("Level", "Storage"):
        share = daily[f"{name}_interpolated"].sum() / daily[f"{name}_values"].sum()
        # GROWL ends around August 2025, so 45% of 2025 is most of what exists.
        cohort = daily[
            (daily[f"{name}_train"] >= 0.8)
            & (daily[f"{name}_2023"] >= 0.8)
            & (daily[f"{name}_2024"] >= 0.8)
            & (daily[f"{name}_2025"] >= 0.45)
        ]
        matched = cohort[cohort.Hylak_ID.notna() | cohort.GDW_ID.notna()]
        print(f"\n{name}: {share:.1%} of values since 2017 are interpolated")
        print(f"  Cohort: {len(cohort)}, with a HydroLAKES or GDW ID: {len(matched)}")
        print(f"  Matched by country: {matched.Country.value_counts().to_dict()}")
        print(f"  Gauges with >=80% of 2025: {(daily[f'{name}_2025'] >= 0.8).sum()}")

    print("\nLast observed level or storage, median by country")
    dates = daily[["Level_last_observed", "Storage_last_observed"]].apply(pd.to_datetime)
    top = daily.Country.value_counts().index[:7]
    print(dates.groupby(daily.Country).median().loc[top].to_string())

    print("\nMedian RMSE per reservoir, in training standard deviations")
    for length in (30, 90, 180):
        used = daily[daily[f"linear_{length}"].notna()]
        scores = {b: round(float(used[f"{b}_{length}"].median()), 3) for b in BASELINES}
        print(f"  {length} days, {len(used)} reservoirs: {scores}")
    print(f"  Median standard deviation: {daily.level_std_m.median():.2f} m")


if __name__ == "__main__":
    main()
