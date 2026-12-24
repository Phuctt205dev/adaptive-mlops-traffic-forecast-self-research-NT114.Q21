"""E10 step 2b: does the choice of step 1 hold on the scoring group? (E10 section 4.1)

Step 1 left out the weather of the day before. Here it is put back, on the hours, schedule and seed of step 2, and
compared with the outputs of step 2. Run after the scoring: it checks the choice of inputs, it does not make it.
Usage: e10_step2b_inputs.py [situation words ...] [algorithm]
Output: outputs/e10/step2b_inputs.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e10_common as e10
from e10_step2_score import EVERY, WAYS, change_interval

WITH_WEATHER = "đầy đủ"


def one(task):
    situation, algorithm = task
    dataset, start, end = e10.SCORING[situation]
    data, began = e10.load(dataset), time.perf_counter()
    columns = e10.input_sets(data)[WITH_WEATHER]
    forecast = e10.replay(data, "candidates", algorithm, start, end, EVERY[algorithm], columns)
    actual = data.tables["new"].loc[forecast.index, data.target].astype(float)

    chosen = pd.read_csv(e10.OUT / "step2_weekly.csv", parse_dates=["week_start"])
    chosen = chosen[(chosen.situation == situation) & (chosen.algorithm == algorithm) & (chosen.way == WAYS[2])]
    first = pd.Timestamp(start)
    week = first + ((forecast.index - first) // (7 * e10.DAY)) * (7 * e10.DAY)
    errors = np.abs(forecast - actual).groupby(week).sum()
    assert list(errors.index) == list(chosen.week_start)   # the same hours as step 2
    weekly = pd.concat([chosen[["way", "week_start", "error_sum"]], pd.DataFrame(
        {"way": WITH_WEATHER, "week_start": errors.index, "error_sum": errors.to_numpy()})])
    low, high = change_interval(weekly, WAYS[2], WITH_WEATHER)
    row = {"situation": situation, "algorithm": algorithm, "columns_with_weather": len(columns),
           "with_weather_wape": e10.wape(actual, forecast), "chosen_wape": 100 * chosen.error_sum.sum() / actual.sum(),
           "chosen_vs_with_weather": 100 * (chosen.error_sum.sum() / errors.sum() - 1),
           "chosen_vs_with_weather_low": low, "chosen_vs_with_weather_high": high}
    print(f"{situation:18s} {algorithm:12s} {time.perf_counter() - began:5.0f} s  có thời tiết {row['with_weather_wape']:.2f}  "
          f"đã chọn {row['chosen_wape']:.2f}  ({row['chosen_vs_with_weather']:+.1f}%, {low:+.1f} to {high:+.1f})", flush=True)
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
    print(f"with weather: better than last week {(table.with_weather_wape < table.week_wape).sum()}/{len(table)}, "
          f"better than the old trees {(table.with_weather_wape < table.old_wape).sum()}/{len(table)}; the chosen inputs "
          f"change the error by {table.chosen_vs_with_weather.mean():+.2f}% on average")


if __name__ == "__main__":
    main()
