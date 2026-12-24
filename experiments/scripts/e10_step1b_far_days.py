"""E10 step 1b: how to forecast more than one day ahead (E10 design 3.9; probe group only, LightGBM).

Days 8 to 30, all with the model of the system, which learned to forecast one day:
  - "chain": every day looks back on the forecasts of the days before it, for 30 days;
  - "first week": the rule of the system, a chain of 7 days and then the same days again (DayAheadHistory.forecast).
Days 1 to 7: that chain against models that learned to forecast 1 to 7 days ahead from what is known at 00:00 of day 1:
  - "direct": every training day once as day 1 and once as a random day 2 to 7 (twice the rows);
  - "direct x7": every training day as each of the days 1 to 7 (seven times the rows).
Usage: e10_step1b_far_days.py [situation words ...]
Output: outputs/e10/step1b_far_days.csv, step1b_direct.csv
"""
import contextlib
import io
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e10_common as e10
from src.day_ahead_features import HISTORY_DAYS, _rows

SITUATIONS = ("GD1501_A COVID", "I-94 07/2016", "Thuê xe 04-09/2012")
DAYS, WEEK, EVERY, STEP = 30, 7, 28, 3


def chain(history, model, origin, days):
    position = history._position(origin)
    past, weather = history.target[position - HISTORY_DAYS:position], history.weather[[position - 1]]
    holiday, forecasts = np.append(history.holiday, np.zeros(days, dtype=int))[position:], []
    for ahead, day in enumerate(pd.date_range(origin, periods=days, freq="D")):
        rows = _rows(history.profile, pd.DatetimeIndex([day]), [holiday[ahead]], past[None], weather)
        forecasts.append(np.maximum(model.predict(rows[list(model.feature_names_in_)]), 0))
        past = np.vstack([past[1:], forecasts[-1]])
    return np.concatenate(forecasts)


def direct_rows(history, target, ahead):
    """Inputs of the days at rows ``target``, each forecast ``ahead`` days ahead: from 00:00 of its day 1."""
    target, ahead = np.asarray(target), np.asarray(ahead)
    day_1, days = target - ahead + 1, history.days[0] + pd.to_timedelta(target, unit="D")
    rows = _rows(history.profile, days, np.append(history.holiday, np.zeros(WEEK, dtype=int))[target],
                 history.target[day_1[:, None] - np.arange(HISTORY_DAYS, 0, -1)], history.weather[day_1 - 1])
    # One and two weeks before the day itself are known for every day of the first week.
    rows[history.profile.lag_column(168)] = history.target[target - 7].reshape(-1)
    rows[history.profile.lag_column(336)] = history.target[target - 14].reshape(-1)
    rows["days_ahead"] = np.repeat(ahead, 24)
    return rows


def fit_direct(data, day, copies):
    history = data.history
    first = max(data.first, day - pd.DateOffset(months=e10.WINDOW_MONTHS))
    days = np.arange(max(history._first, (first - history.days[0]).days), (day - history.days[0]).days)
    ahead = [np.ones(len(days), dtype=int)]
    ahead += [np.random.default_rng(e10.SEED).integers(2, WEEK + 1, len(days))] if copies == 2 else [
        np.full(len(days), k) for k in range(2, WEEK + 1)]
    target, ahead = np.tile(days, len(ahead)), np.concatenate(ahead)
    enough = target - ahead + 1 >= history._first
    rows, actual = direct_rows(history, target[enough], ahead[enough]), history.actual[target[enough]].reshape(-1)
    known = ~np.isnan(actual)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return e10.TRAINERS["LightGBM"](rows[known], pd.Series(actual[known]), e10.SEED)


def one(job):
    part, situation = job
    dataset, start, end = e10.PROBE[situation]
    data, began = e10.load(dataset), time.perf_counter()
    start, end, history = pd.Timestamp(start), pd.Timestamp(end), data.history
    days, seconds, parts = DAYS if part == "far" else WEEK, dict.fromkeys(("chain", "direct", "direct x7"), 0.0), []
    for day in pd.date_range(start, end - days * e10.DAY, freq=f"{EVERY}D"):
        models = {}
        for way in seconds:
            if way == "chain" or part == "week":
                clock = time.perf_counter()
                models[way] = e10.fit(data, "new", "LightGBM", day)[0] if way == "chain" else fit_direct(
                    data, day, 2 if way == "direct" else WEEK)
                seconds[way] += time.perf_counter() - clock
        for origin in pd.date_range(day, min(day + (EVERY - 1) * e10.DAY, end - days * e10.DAY), freq=f"{STEP}D"):
            row = (origin - history.days[0]).days
            table = {"day_ahead": np.repeat(np.arange(1, days + 1), 24), "actual": history.actual[row:row + days].reshape(-1),
                     "last week": np.tile(history.target[row - 7:row].reshape(-1), 5)[:days * 24],
                     "chain": chain(history, models["chain"], origin, days)}
            if part == "far":
                table["first week"] = history.forecast(models["chain"], origin, days)["forecast"].to_numpy()
            else:
                rows = direct_rows(history, np.arange(row, row + days), np.arange(1, days + 1))
                table |= {way: np.maximum(models[way].predict(rows), 0) for way in ("direct", "direct x7")}
            parts.append(pd.DataFrame(table).dropna())
    table = pd.concat(parts)
    ways = [c for c in table if c not in ("day_ahead", "actual")]
    spans = {str(k): table.day_ahead == k for k in range(1, days + 1)}
    spans |= {"1-7": table.day_ahead <= 7} | ({"8-30": table.day_ahead > 7} if part == "far" else {})
    rows = [{"situation": situation, "days_ahead": span, "hours": int(pick.sum()),
             **{f"{way}_wape": e10.wape(table.actual[pick], table[way][pick]) for way in ways}} for span, pick in spans.items()]
    if part == "week":
        rows.append({"situation": situation, "days_ahead": "fit seconds",
                     **{f"{way}_wape": value for way, value in seconds.items()}})
    last = next(r for r in rows if r["days_ahead"] == ("8-30" if part == "far" else "1-7"))
    print(f"{part:4s} {situation:18s} {time.perf_counter() - began:4.0f} s  days {last['days_ahead']}: " + "  ".join(
        f"{way} {last[f'{way}_wape']:.2f}" for way in ways), flush=True)
    return part, rows


def main():
    words = sys.argv[1:]
    jobs = [(part, s) for part in ("far", "week") for s in SITUATIONS if all(w in s for w in words)]
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(one, jobs))
    if not words:
        for part, name in (("far", "step1b_far_days.csv"), ("week", "step1b_direct.csv")):
            e10.save(pd.DataFrame([row for p, rows in results if p == part for row in rows]), name)


if __name__ == "__main__":
    main()
