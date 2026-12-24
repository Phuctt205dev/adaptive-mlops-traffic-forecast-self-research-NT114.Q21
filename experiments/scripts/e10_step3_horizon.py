"""E10 step 3: how good is a forecast 1 to 30 days ahead (E10 design 3.4)?

At 00:00 of every third day the system's own ``DayAheadHistory.forecast`` forecasts 30 days in a row: in the first week
a day looks back on the forecasts of the days before it, a later day on the same days as its weekday of the first week,
and the weather stays at its last known value. Compared with repeating the last known week, and with the trees before
the change, which are given the actual weather of the forecast hour.
LightGBM, new model every 28 days. Every origin is followed by 30 days of data, so all days count the same origins.
Usage: e10_step3_horizon.py [situation words ...]
Output: outputs/e10/step3_horizon.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e10_common as e10

DAYS, EVERY, STEP = 30, 28, 3


def one(situation):
    dataset, start, end = e10.SCORING[situation]
    data, began = e10.load(dataset), time.perf_counter()
    start, end, history = pd.Timestamp(start), pd.Timestamp(end), data.history
    first = history.days[0]
    actual = pd.Series(history.actual.reshape(-1), index=pd.date_range(first, periods=history.actual.size, freq="h"))
    models, parts = {}, []
    for origin in pd.date_range(start, end - DAYS * e10.DAY, freq=f"{STEP}D"):
        trained = start + ((origin - start) // (EVERY * e10.DAY)) * (EVERY * e10.DAY)
        if trained not in models:
            hours = data.hours[(data.hours >= trained) & (data.hours < end)]
            old = e10.fit(data, "old", "LightGBM", trained)
            models = {trained: (e10.fit(data, "new", "LightGBM", trained)[0],
                                pd.Series(e10.predict(data, "old", old, hours), index=hours))}
        new, old = models[trained]
        forecast = history.forecast(new, origin, days=DAYS)["forecast"]
        row = (origin - first).days
        week = np.tile(history.target[row - 7:row].reshape(-1), 5)[:DAYS * 24]   # the last 7 known days, repeated
        part = pd.DataFrame({"day_ahead": np.repeat(np.arange(1, DAYS + 1), 24), "actual": actual.reindex(forecast.index).to_numpy(),
                             "new": forecast.to_numpy(), "week": week, "old": old.reindex(forecast.index).to_numpy()})
        parts.append(part.dropna())
    table = pd.concat(parts)
    rows = [{"situation": situation, "day_ahead": day, "hours": len(g), "origins": len(parts),
             **{f"{way}_wape": e10.wape(g.actual, g[way]) for way in ("week", "old", "new")},
             # Above zero: forecasts too high on the whole, in percent of the traffic.
             **{f"{way}_bias": 100 * (g[way].sum() / g.actual.sum() - 1) for way in ("week", "old", "new")}}
            for day, g in table.groupby("day_ahead")]
    show = {r["day_ahead"]: r for r in rows}
    print(f"{situation:18s} {time.perf_counter() - began:4.0f} s  " + "  ".join(
        f"ngày {d}: mới {show[d]['new_wape']:.1f} tuần trước {show[d]['week_wape']:.1f}" for d in (1, 7, 14, 30)), flush=True)
    return rows


def main():
    words = sys.argv[1:]
    with ProcessPoolExecutor(2) as pool:
        table = pd.DataFrame([row for rows in pool.map(one, [s for s in e10.SCORING if all(w in s for w in words)]) for row in rows])
    if not words:
        e10.save(table, "step3_horizon.csv")
    seventh = table[table.day_ahead == 7]
    print(f"3. day 7 not worse than last week: {(seventh.new_wape <= seventh.week_wape).sum()}/{len(seventh)}")


if __name__ == "__main__":
    main()
