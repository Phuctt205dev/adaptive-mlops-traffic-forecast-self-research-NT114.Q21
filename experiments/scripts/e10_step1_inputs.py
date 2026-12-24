"""E10 step 1: which past-only inputs to keep, on the probe group only (E10 design 3.2).

Each input set is trained and scored the same way as the trees before the change. LightGBM learns again every
28 days; XGBoost (traffic) every 91 and RandomForest every 182, on bikes 28 and 61, because they train slower.
Usage: e10_step1_inputs.py [situation words ...] [algorithm]     default: everything (about an hour on 2 x 2 cores)
Output: outputs/e10/step1_inputs.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import e10_common as e10

EVERY = {"LightGBM": (28, 28), "XGBoost": (91, 28), "RandomForest": (182, 61)}   # (traffic, bikes)


def one(task):
    situation, algorithm = task
    dataset, start, end = e10.PROBE[situation]
    data, every = e10.load(dataset), EVERY[algorithm][dataset == "Thuê xe"]
    hours = e10.scored_hours(data, start, end)
    actual = data.tables["new"].loc[hours, data.target]
    base = {"situation": situation, "algorithm": algorithm, "every_days": every, "hours": len(hours)}
    rows = [{**base, "inputs": "cùng giờ tuần trước", "columns": 1,
             "wape": e10.wape(actual, data.tables["new"].loc[hours, data.last_week])}]
    began = time.perf_counter()
    rows.append({**base, "inputs": "cây cũ", "columns": len(data.inputs["old"]),
                 "wape": e10.wape(actual, e10.replay(data, "old", algorithm, start, end, every))})
    for name, columns in e10.input_sets(data).items():
        rows.append({**base, "inputs": name, "columns": len(columns),
                     "wape": e10.wape(actual, e10.replay(data, "candidates", algorithm, start, end, every, columns))})
    print(f"{situation:20s} {algorithm:12s} {time.perf_counter() - began:5.0f} s  "
          + "  ".join(f"{r['inputs']} {r['wape']:.2f}" for r in rows), flush=True)
    return rows


def main():
    words = sys.argv[1:]
    tasks = [(s, a) for a in EVERY for s in e10.PROBE if all(w in f"{s} {a}" for w in words)]
    with ProcessPoolExecutor(2) as pool:
        table = pd.DataFrame([row for rows in pool.map(one, tasks) for row in rows])
    if not words:
        e10.save(table, "step1_inputs.csv")


if __name__ == "__main__":
    main()
