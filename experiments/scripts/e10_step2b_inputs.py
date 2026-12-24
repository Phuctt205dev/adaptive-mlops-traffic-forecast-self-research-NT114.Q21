"""E10 step 2b: do the conclusions of step 2 depend on keeping the weather inputs? (E10 section 4.1)

The new trees without the weather of the day before, on the hours, schedule and seed of step 2; the full set is
read from the outputs of step 2. Run after the scoring, to check the choice of inputs, not to make it.
Usage: e10_step2b_inputs.py [situation words ...] [algorithm]
Output: outputs/e10/step2b_inputs.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e10_common as e10
from e10_step2_score import EVERY, change_interval

LEAN = "bỏ thời tiết"


def one(task):
    situation, algorithm = task
    dataset, start, end = e10.SCORING[situation]
    data, began = e10.load(dataset), time.perf_counter()
    columns = e10.input_sets(data)[LEAN]
    forecast = e10.replay(data, "new", algorithm, start, end, EVERY[algorithm], columns)
    actual = data.tables["new"].loc[forecast.index, data.target].astype(float)

    full = pd.read_csv(e10.OUT / "step2_weekly.csv", parse_dates=["week_start"])
    full = full[(full.situation == situation) & (full.algorithm == algorithm) & (full.way == "cây mới")]
    first = pd.Timestamp(start)
    week = first + ((forecast.index - first) // (7 * e10.DAY)) * (7 * e10.DAY)
    lean = np.abs(forecast - actual).groupby(week).sum()
    assert list(lean.index) == list(full.week_start)   # the same hours as step 2
    weekly = pd.concat([full[["way", "week_start", "error_sum"]],
                        pd.DataFrame({"way": LEAN, "week_start": lean.index, "error_sum": lean.to_numpy()})])
    low, high = change_interval(weekly, LEAN, "cây mới")
    row = {"situation": situation, "algorithm": algorithm, "columns": len(columns),
           "full_wape": 100 * full.error_sum.sum() / actual.sum(), "lean_wape": e10.wape(actual, forecast),
           "lean_vs_full": 100 * (lean.sum() / full.error_sum.sum() - 1),
           "lean_vs_full_low": low, "lean_vs_full_high": high}
    print(f"{situation:18s} {algorithm:12s} {time.perf_counter() - began:5.0f} s  đầy đủ {row['full_wape']:.2f}  "
          f"{LEAN} {row['lean_wape']:.2f}  ({row['lean_vs_full']:+.1f}%, {low:+.1f} to {high:+.1f})", flush=True)
    return row


def main():
    words = sys.argv[1:]
    tasks = [(s, a) for a in EVERY for s in e10.SCORING if all(w in f"{s} {a}" for w in words)]
    with ProcessPoolExecutor(2) as pool:
        table = pd.DataFrame(pool.map(one, tasks))
    if not words:
        e10.save(table, "step2b_inputs.csv")
    score = pd.read_csv(e10.OUT / "step2_score.csv")[["situation", "algorithm", "week_wape", "old_wape"]]
    table = table.merge(score, on=["situation", "algorithm"], validate="one_to_one")
    print(f"without weather: better than last week {(table.lean_wape < table.week_wape).sum()}/{len(table)}, "
          f"better than the old trees {(table.lean_wape < table.old_wape).sum()}/{len(table)}; "
          f"mean change {table.lean_vs_full.mean():+.2f}%")


if __name__ == "__main__":
    main()
