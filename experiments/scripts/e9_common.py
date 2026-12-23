"""E9 shared code: data, scenario groups, drift signals and the system's tree trainer.

Design fixed before any run: experiments/E9-tai-huan-luyen-ba-muc.md, sections 1-3.
Every signal at day `d` uses only rows up to `d` 00:00. Nothing touches the database, object storage or the cluster.
"""
import contextlib
import io
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "feature_drift.py").is_file())
sys.path.insert(0, str(ROOT))
from backend.app.core.config import get_settings  # noqa: E402
from src.feature_drift import _numeric_psi  # noqa: E402
from src.pipeline import train_lightgbm  # noqa: E402
from src.preprocess import preprocess, split_data  # noqa: E402

warnings.filterwarnings("ignore")
S = get_settings()
OUT, FIG = ROOT / "experiments" / "outputs" / "e9", ROOT / "experiments" / "figures"
SEED, GAIN, WINDOW_MONTHS, HORIZON = 42, 0.15, S.drift_retrain_window_months, pd.Timedelta(days=28)
DAY = pd.Timedelta(days=1)
TARGET = "traffic_volume"
DATA = {
    "i94": ("data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv", "2012-10-01"),
    "GD1351_R": ("data/real/glasgow/TrafficVolumeData_Glasgow_GD1351_R_2019_2023.csv", "2019-10-01"),
    "GD0801": ("data/real/glasgow/TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv", "2019-10-01"),
    "GD1501_A": ("data/real/glasgow/TrafficVolumeData_Glasgow_GD1501_A_2019_2023.csv", "2019-10-01"),
}
# name: (dataset, M0 train_end, end of the simulated period) - the five real scenarios of E3
REAL = {
    "Glasgow COVID": ("GD1351_R", "2020-03-01", "2021-03-01"),
    "Glasgow ổn định": ("GD1351_R", "2022-10-01", "2023-10-01"),
    "I-94 (M0 đến 07/2016)": ("i94", "2016-07-01", "2017-07-01"),
    "I-94 (M0 đến 01/2017)": ("i94", "2017-01-01", "2018-01-01"),
    "I-94 (M0 đến 07/2017)": ("i94", "2017-07-01", "2018-07-01"),
}


@lru_cache(maxsize=None)
def raw(dataset):
    frame = pd.read_csv(ROOT / DATA[dataset][0], parse_dates=["date_time"])
    return frame.sort_values("date_time").reset_index(drop=True)


@lru_cache(maxsize=None)
def features(dataset):
    """Weather + calendar features of the system's tree branch (same call as E3)."""
    return preprocess(raw(dataset).copy()).sort_values("date_time").reset_index(drop=True)


def window_rows(df, dataset, train_end):
    start = max(pd.Timestamp(DATA[dataset][1]), train_end - pd.DateOffset(months=WINDOW_MONTHS))
    return df[(df.date_time >= start) & (df.date_time < train_end)]


def fit(df, dataset, train_end, share=1.0):
    """LightGBM on the 24-month window; share 0.85 = the deployed final fit, which leaves out the newest 15%."""
    part = window_rows(df, dataset, train_end)
    if share < 1:
        part = pd.concat(split_data(part, final_test_ratio=1 - share)[:2])   # as src/pipeline.py
    X = part.drop(columns=[TARGET, "date_time"])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        model = train_lightgbm(X, part[TARGET], SEED)
    return model, list(X.columns)


def predict(fitted, part):
    model, cols = fitted
    X = part.drop(columns=[TARGET, "date_time"]).reindex(columns=cols, fill_value=0)
    return np.asarray(model.predict(X)).reshape(-1)


def mae(fitted, part):
    return float(np.mean(np.abs(part[TARGET].to_numpy() - predict(fitted, part))))


def psi_at(frame, train_end, day):
    """(status, PSI) with the windows and skips of drift_monitoring._check_region."""
    production = frame[frame.date_time >= train_end]
    if production.empty or day < production.date_time.iloc[0] or day > production.date_time.iloc[-1]:
        return "skipped_outside", None
    reference = frame[(frame.date_time >= train_end - S.drift_reference_days * DAY) & (frame.date_time < train_end)]
    current = production[(production.date_time > day - S.drift_window_days * DAY) & (production.date_time <= day)]
    if min(len(reference), len(current)) < S.drift_min_window_rows:
        return "skipped_rows", None
    return "checked", round(_numeric_psi(reference[TARGET], current[TARGET]), 6)
