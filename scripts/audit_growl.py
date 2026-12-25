"""Audit GROWL v1.0: gauge coverage per reservoir and simple gap-filling baselines.

Download GROWL_Metadata.csv and GROWL_Timeseries.zip (about 300 MB) from
https://doi.org/10.6084/m9.figshare.31225405, then run:

    python scripts/audit_growl.py <metadata.csv> <timeseries.zip> <output.csv>
    python scripts/report_growl_audit.py <output.csv>

Only values with quality flag 0 count as observed. Flag 3 marks interpolated values.
Baselines use water level only. Gaps start every 30 days in the test period, so they
overlap: treat the errors as a quick check, not as final results.
"""

import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

DAYS = pd.date_range("2017-01-01", "2025-12-31")
TRAIN = slice("2017-01-01", "2022-12-31")
TEST_START = "2024-01-01"
GAP_LENGTHS = (30, 90, 180)
VARIABLES = ("Level", "Storage")
MIN_COVERAGE = 0.8
MIN_TEST_DAYS = 365
MIN_STD_M = 0.05
ONE_DAY = pd.Timedelta(days=1)


def seasonal_curve(train):
    """Mean for each day of year, smoothed over 15 days and wrapped at year end."""
    curve = train.groupby(train.index.dayofyear).mean().reindex(range(1, 367))
    curve = curve.interpolate(limit_direction="both")
    wrapped = pd.concat([curve] * 3).rolling(15, center=True).mean()
    return pd.Series(wrapped.to_numpy()[366:732], index=range(1, 367))


def baseline_errors(level):
    """RMSE of each baseline, in training-period standard deviations."""
    train = level[TRAIN].dropna()
    std = train.std()
    if not std > MIN_STD_M:
        return {}
    z = (level - train.mean()) / std
    season = seasonal_curve(z[TRAIN].dropna())
    result = {"level_std_m": std}

    for length in GAP_LENGTHS:
        errors = []
        for start in pd.date_range("2024-01-02", DAYS[-1], freq="30D"):
            before, after = start - ONE_DAY, start + pd.Timedelta(days=length)
            if after > DAYS[-1]:
                break
            z0, z1 = z[before], z[after]
            truth = z[start : after - ONE_DAY]
            if np.isnan(z0) or np.isnan(z1) or truth.notna().mean() < MIN_COVERAGE:
                continue
            weight = np.arange(1, length + 1) / (length + 1)
            seasonal = season[truth.index.dayofyear].to_numpy()
            offset0 = z0 - season[before.dayofyear]
            offset1 = z1 - season[after.dayofyear]
            predictions = {
                "persistence": np.full(length, z0),
                "linear": z0 + (z1 - z0) * weight,
                "seasonal_one_sided": seasonal + offset0,
                "seasonal_two_sided": seasonal + offset0 * (1 - weight) + offset1 * weight,
            }
            errors.append(
                {k: np.nanmean((truth.to_numpy() - p) ** 2) for k, p in predictions.items()}
            )
        if errors:
            for name, mse in pd.DataFrame(errors).mean().items():
                result[f"{name}_{length}"] = np.sqrt(mse)
            result[f"n_gaps_{length}"] = len(errors)
    return result


def audit_reservoir(res_id, zip_path):
    with zipfile.ZipFile(zip_path) as archive, archive.open(f"{res_id}.csv") as handle:
        frame = pd.read_csv(handle, low_memory=False)
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date"]).drop_duplicates("Date").set_index("Date")

    row = {"RES_ID": res_id}
    for name in VARIABLES:
        # Some files hold only level or only storage.
        empty = pd.Series(np.nan, index=frame.index)
        value = pd.to_numeric(frame.get(name, empty), errors="coerce")
        flag = pd.to_numeric(frame.get(f"Flag_{name}", empty), errors="coerce")
        recent = value.notna() & (frame.index >= DAYS[0])
        row[f"{name}_values"] = int(recent.sum())
        row[f"{name}_interpolated"] = int((recent & (flag == 3)).sum())

        observed = value.where(flag == 0).reindex(DAYS)
        row[f"{name}_last_observed"] = observed.last_valid_index()
        row[f"{name}_train"] = observed[TRAIN].notna().mean()
        for year in range(2017, 2026):
            row[f"{name}_{year}"] = observed[str(year)].notna().mean()

        if name == "Level" and row["Level_train"] >= MIN_COVERAGE:
            if observed[TEST_START:].notna().sum() >= MIN_TEST_DAYS:
                row.update(baseline_errors(observed))
    return row


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    metadata_path, zip_path, output_path = sys.argv[1:]
    metadata = pd.read_csv(metadata_path, encoding="utf-8-sig", low_memory=False)
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(partial(audit_reservoir, zip_path=zip_path), metadata.RES_ID, chunksize=20))
    metadata.merge(pd.DataFrame(rows), on="RES_ID").to_csv(output_path, index=False)
    print(f"Wrote {len(rows)} reservoirs to {output_path}")


if __name__ == "__main__":
    main()
