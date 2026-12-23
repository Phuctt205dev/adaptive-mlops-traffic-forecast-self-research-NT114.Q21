"""E9 shared code: data, scenario groups, drift signals and the system's tree trainer.

Design fixed before any run: experiments/E9-tai-huan-luyen-ba-muc.md, sections 1-3.
Every signal at day `d` uses only rows up to `d` 00:00. Nothing touches the database, object storage or the cluster.
"""
import contextlib
import io
import sys
import time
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


# ---------- three levels (E9 design 3.1) ----------
CHANGE_AFTER, FIRST_CHECK, LAST_CHECK = 14, 7, 84
CHANGES = {   # traffic multiplier, `d` = days since the change day (design 3.4)
    "normal": lambda d: np.ones_like(d),
    "up_10": lambda d: np.full_like(d, 1.1), "down_10": lambda d: np.full_like(d, 0.9),
    "short_30": lambda d: np.where(d < 3, 0.7, 1.0),
    "down_20": lambda d: np.full_like(d, 0.8),
    "down_30": lambda d: np.full_like(d, 0.7), "down_50": lambda d: np.full_like(d, 0.5),
    "gradual_30": lambda d: 1 - 0.3 * np.minimum(d, 56) / 56,
}
MIN_QUALITY_HOURS = S.retrain_quality_min_coverage * 24 * S.drift_window_days


def changed(df, change, kind):
    out = df.copy()
    after = (out.date_time >= change).to_numpy()
    days = ((out.date_time[after] - change) / DAY).to_numpy(dtype=float)
    values = out[TARGET].to_numpy(dtype=float).copy()
    values[after] = np.round(values[after] * CHANGES[kind](days))
    out[TARGET] = values
    return out


def week_error(times, errors, start, end, closed_right=False):
    """Mean absolute error of the hours in the window, or None with less than 80% of the hours."""
    side = "right" if closed_right else "left"
    a, b = np.searchsorted(times, np.datetime64(start), side), np.searchsorted(times, np.datetime64(end), side)
    return float(errors[a:b].mean()) if b - a >= MIN_QUALITY_HOURS else None


def error_growth(times, errors, train_end, day):
    """MAE of the last 7 days / MAE of the first 7 days after train_end - 1; None when it cannot be measured."""
    week = S.drift_window_days * DAY
    if day - train_end < 2 * week:
        return None
    first = week_error(times, errors, train_end, train_end + week)
    last = week_error(times, errors, day - week, day)
    return last / first - 1 if first and last is not None else None


def signals(dataset, train_end, kinds=tuple(CHANGES)):
    """One row per daily check of one unchanged model, for each kind of change."""
    train_end = pd.Timestamp(train_end)
    df = features(dataset)
    change = train_end + CHANGE_AFTER * DAY
    after = df[(df.date_time >= train_end) & (df.date_time < train_end + (LAST_CHECK + 1) * DAY)]
    guess, times = predict(fit(df, dataset, train_end), after), after.date_time.to_numpy()
    near = raw(dataset)
    near = near[(near.date_time >= train_end - 31 * DAY)]
    rows = []
    for kind in kinds:
        data = changed(near, change, kind)
        errors = np.abs(changed(after, change, kind)[TARGET].to_numpy() - guess)
        for n in range(FIRST_CHECK, LAST_CHECK + 1):
            day = train_end + n * DAY
            status, psi = psi_at(data, train_end, day)
            rows.append({"dataset": dataset, "kind": kind, "train_end": train_end.date(), "day": n,
                         "after": n - CHANGE_AFTER, "status": status, "psi": psi,
                         "growth": error_growth(times, errors, train_end, day)})
    return rows


class Watcher:
    """The three-level decision for one active model; feed it one check per day."""

    def __init__(self, warn, big, repeats=None, growth=None):
        self.rule, self.run = (warn, big, repeats, growth), 0

    def level(self, psi, growth):
        warn, big, repeats, limit = self.rule
        if psi is None or psi != psi:      # skipped check: neither counts nor resets
            return "skipped"
        self.run = self.run + 1 if psi > warn else 0
        if psi > big:
            return "retrain_big"
        if psi > warn:
            if repeats and self.run >= repeats:
                return "retrain_long"
            if limit is not None and growth is not None and growth == growth and growth > limit:
                return "retrain_error"
            return "warning"
        return "normal"


# ---------- day-by-day simulation (E9 design 3.5) ----------
class Simulator:
    """Replays one real scenario; fits are cached per training day, so policies share them."""

    def __init__(self, dataset, m0_end, end, share=1.0):
        self.share = share
        self.dataset, self.m0_end, self.end = dataset, pd.Timestamp(m0_end), pd.Timestamp(end)
        self.df, self.raw = features(dataset), raw(dataset)
        self.ahead = self.df[(self.df.date_time >= self.m0_end) & (self.df.date_time < self.end)]
        self.times, self.actual = self.ahead.date_time.to_numpy(), self.ahead[TARGET].to_numpy(dtype=float)
        self.models, self.psis = {}, {}

    def model(self, day):
        """(absolute errors on the whole simulated period, fit seconds) of the model trained up to `day`."""
        if day not in self.models:
            started = time.perf_counter()
            fitted = fit(self.df, self.dataset, day, self.share)
            seconds = time.perf_counter() - started
            self.models[day] = np.abs(self.actual - predict(fitted, self.ahead)), seconds
        return self.models[day]

    def psi(self, train_end, day):
        if (train_end, day) not in self.psis:
            self.psis[train_end, day] = psi_at(self.raw, train_end, day)[1]
        return self.psis[train_end, day]

    def run(self, rule=None, every=None, on_days=()):
        """rule = (warn, big, repeats, growth) or None; every = scheduled days or None; on_days = fixed retrain days."""
        last, watch = self.m0_end, Watcher(*rule) if rule else None
        errors, retrains, seconds, log = np.zeros(len(self.times)), [], 0.0, []
        for day in pd.date_range(self.m0_end, self.end - DAY, freq="D"):
            if day > self.m0_end:
                level = "none"
                if watch:
                    psi = self.psi(last, day)
                    level = watch.level(psi, error_growth(self.times, self.model(last)[0], last, day) if rule[3] else None)
                    log.append((day, level, psi))
                due = (every and (day - last) >= every * DAY) or day in on_days
                if day - last >= S.drift_retrain_cooldown_hours * pd.Timedelta(hours=1) and (level.startswith("retrain") or due):
                    retrains.append((day, level if level.startswith("retrain") else "schedule"))
                    last, watch = day, Watcher(*rule) if rule else None
                    seconds += self.model(day)[1]
            a, b = np.searchsorted(self.times, [np.datetime64(day), np.datetime64(day + DAY)])
            errors[a:b] = self.model(last)[0][a:b]
        return {"wape": 100 * errors.sum() / self.actual.sum(), "mae": errors.mean(), "retrains": retrains,
                "fit_seconds": seconds, "errors": errors, "log": log}


CURRENT = (S.drift_traffic_psi_threshold, S.drift_traffic_psi_threshold, None, None)   # PSI > 1.0 only
