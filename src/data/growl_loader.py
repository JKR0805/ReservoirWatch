"""Load daily gauge levels from GROWL. Only quality flag 0 counts as observed."""

import zipfile

import pandas as pd

from src.config import CONFIG, ROOT

GROWL_ZIP = ROOT / "data" / "GROWL_Timeseries.zip"
FIRST_DAY = CONFIG["periods"]["train"][0]
LAST_DAY = CONFIG["periods"]["validate"][1]


def load_level(res_id, zip_path=GROWL_ZIP, last_day=LAST_DAY):
    """Daily level in metres, NaN where missing.

    The test period is cut off by default. Pass last_day only for the final test run.
    """
    with zipfile.ZipFile(zip_path) as archive, archive.open(f"{res_id}.csv") as handle:
        frame = pd.read_csv(handle, low_memory=False)
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date"]).drop_duplicates("Date").set_index("Date").sort_index()
    level = pd.to_numeric(frame["Level"], errors="coerce")
    observed = level.where(pd.to_numeric(frame["Flag_Level"], errors="coerce") == 0)
    return observed.reindex(pd.date_range(FIRST_DAY, last_day))
