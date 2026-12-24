"""E10 step 2: score the chosen inputs ONCE on the scoring group (E10 design 3.3).

Every day is forecast from its own 00:00. Three ways on the same hours: the same hour one week earlier, the trees
before the change (they are given the actual weather of the forecast hour) and the new trees. A new model every
28 days (RandomForest every 91), 24-month window, seed 42.
Usage: e10_step2_score.py [situation words ...] [algorithm]
Output: outputs/e10/step2_score.csv, step2_weekly.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e10_common as e10

EVERY = {"LightGBM": 28, "XGBoost": 28, "RandomForest": 91}
WAYS = ("cùng giờ tuần trước", "cây cũ", "cây mới")


def change_interval(weekly, way, against, draws=2000):
    """95% interval of the change of the summed absolute error, drawing whole weeks with replacement."""
    a, b = (weekly[weekly.way == w].sort_values("week_start").error_sum.to_numpy() for w in (way, against))
    picks = np.random.default_rng(e10.SEED).integers(0, len(a), (draws, len(a)))
    return np.percentile(100 * (a[picks].sum(axis=1) / b[picks].sum(axis=1) - 1), [2.5, 97.5])


def one(task):
    situation, algorithm = task
    dataset, start, end = e10.SCORING[situation]
    data, every, began = e10.load(dataset), EVERY[algorithm], time.perf_counter()
    hours = e10.scored_hours(data, start, end)
    actual = data.tables["new"].loc[hours, data.target].astype(float)
    forecasts = {WAYS[0]: data.tables["new"].loc[hours, data.last_week],
                 WAYS[1]: e10.replay(data, "old", algorithm, start, end, every),
                 WAYS[2]: e10.replay(data, "new", algorithm, start, end, every)}
    week = pd.Timestamp(start) + ((hours - pd.Timestamp(start)) // (7 * e10.DAY)) * (7 * e10.DAY)
    weekly = pd.concat([pd.DataFrame({"week_start": week, "actual_sum": actual.to_numpy(),
                                      "error_sum": np.abs(f.to_numpy() - actual.to_numpy())})
                        .groupby("week_start").sum().reset_index().assign(way=way) for way, f in forecasts.items()])
    weekly = weekly.assign(situation=situation, algorithm=algorithm)
    row = {"situation": situation, "algorithm": algorithm, "hours": len(hours), "actual_mean": actual.mean()}
    for name, way in zip(("week", "old", "new"), WAYS):
        row[f"{name}_mae"] = np.abs(forecasts[way] - actual).mean()
        row[f"{name}_wape"] = e10.wape(actual, forecasts[way])
    for name, way in zip(("week", "old"), WAYS):
        row[f"new_vs_{name}"] = 100 * (row["new_mae"] / row[f"{name}_mae"] - 1)
        row[f"new_vs_{name}_low"], row[f"new_vs_{name}_high"] = change_interval(weekly, WAYS[2], way)
    print(f"{situation:18s} {algorithm:12s} {time.perf_counter() - began:5.0f} s  WAPE tuần trước {row['week_wape']:.2f}  "
          f"cũ {row['old_wape']:.2f}  mới {row['new_wape']:.2f}", flush=True)
    return row, weekly


def main():
    words = sys.argv[1:]
    tasks = [(s, a) for a in EVERY for s in e10.SCORING if all(w in f"{s} {a}" for w in words)]
    with ProcessPoolExecutor(2) as pool:
        rows, weekly = zip(*pool.map(one, tasks))
    table = pd.DataFrame(rows)
    if not words:
        e10.save(table, "step2_score.csv")
        e10.save(pd.concat(weekly)[["situation", "algorithm", "way", "week_start", "actual_sum", "error_sum"]], "step2_weekly.csv")
    print(f"1. better than last week: {(table.new_wape < table.week_wape).sum()}/{len(table)}   "
          f"2. better than the old trees: {(table.new_wape < table.old_wape).sum()}/{len(table)}")


if __name__ == "__main__":
    main()
