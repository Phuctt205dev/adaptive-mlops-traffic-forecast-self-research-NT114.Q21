"""E11 step 1, question 8: what should a network learn from a closed road (E11 section 4.1)? Exploration group only.

Two weeks of the training days are set to zero, as a closed road or a dead sensor records them, from 100 to 86 days
before the first scored day. The 91 scored days and their inputs stay as recorded. A window of 24 months and one of 6
months. Ways:
  open      nothing is closed
  before    closed, every day teaches (the system until 25/12/2026)
  reopened  closed, the first days after it teach nothing (src/day_ahead_networks.py, ordinary_days)
  both      closed, the days whose last 7 days were all zero teach nothing either
Usage: e11_step1c_closure.py [--workers 3]
Output: outputs/e11/step1c_closure.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd

import e11_common as e11
from e11_common import DAY, e10
from src.day_ahead_features import HOURS, DayAheadHistory, input_columns
from src.day_ahead_networks import _lowest_level, ordinary_days

SCORED, SEEDS, WAYS = {"I-94": "2016-10-01", "GD1501_A": "2022-10-01"}, (42, 1), ("open", "before", "reopened", "both")


def one(task):
    from src import day_ahead_network_training as training
    dataset, months, network, seed, way = task
    data, day = e10.load(dataset), pd.Timestamp(SCORED[dataset])
    profile = data.history.profile
    raw = pd.read_csv(e10.ROOT / e10.DATA[dataset][0], usecols=["date_time", "is_holiday", data.target])
    if way != "open":
        raw.loc[pd.to_datetime(raw.date_time).between(day - 100 * DAY, day - 86 * DAY, inclusive="left"), data.target] = 0
    days = DayAheadHistory.from_rows(raw, profile).training_days().set_index("date_time")
    rows = days[(days.index >= max(data.first, day - pd.DateOffset(months=months))) & (days.index < day)]

    def teaches(rows, target, level):
        if way == "before":
            return np.ones(len(target), dtype=bool)
        useful = rows[level].to_numpy(dtype=float)[::HOURS] > _lowest_level(target)
        return ordinary_days(rows, target, level) & (useful | (way != "both"))

    with patch.object(training, "ordinary_days", teaches):
        model = training.fit_network(network, rows, rows[data.target], input_columns(profile), level=e11.level_column(profile), random_state=seed)
    forecast = data.history.replay(model, pd.date_range(day, periods=91))["forecast"]
    hours = e10.scored_hours(data, day, day + 91 * DAY)
    return {"dataset": dataset, "months": months, "network": network, "seed": seed, "way": way, "hours": len(hours),
            "wape": e10.wape(data.tables["new"].loc[hours, data.target], forecast[hours]), "target_spread": model.scales["target_spread"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3)
    workers = parser.parse_args().workers
    tasks = [(dataset, months, network, seed, way) for dataset in SCORED for months in (24, 6)
             for network in e11.NETWORKS for seed in SEEDS for way in WAYS]
    rows = []
    for first in range(0, len(tasks), 12 * workers):
        with ProcessPoolExecutor(workers) as pool:
            rows += pool.map(one, tasks[first:first + 12 * workers])
        print(f"{len(rows)}/{len(tasks)}", flush=True)
    table = pd.DataFrame(rows)
    print(table.pivot_table(index=["months", "dataset", "network"], columns="way", values="wape", sort=False).round(1).to_string())
    print(table.pivot_table(index="months", columns="way", values=["wape", "target_spread"], sort=False).round(2).to_string())
    e11.save(table, "step1c_closure.csv")


if __name__ == "__main__":
    main()
