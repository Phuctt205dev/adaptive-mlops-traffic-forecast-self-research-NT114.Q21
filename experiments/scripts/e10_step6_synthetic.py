"""E10 step 6: the synthetic datasets of the demo regions (E10 design 3.9). Nothing is chosen here.

1. Does a day say anything about the next one? Every day's traffic against the mean of its (month, weekday, hour), then the
   correlation of that deviation with the one of the day before, for the synthetic and the real datasets.
2. What the Models page will show for the demo regions: run_pipeline with the old and the new inputs, as in step 4.
3. Which inputs help there: the calendar alone, with the actual weather of the forecast hour, with past traffic.
Usage: e10_step6_synthetic.py [memory|system|inputs]
Output: outputs/e10/step6_memory.csv, step6_system.csv, step6_inputs.csv
"""
import sys

import numpy as np
import pandas as pd

import e10_common as e10
import e10_step4_system as step4
from src.day_ahead_features import is_past_target
from src.model_variants import DAY_AHEAD_TREES, WEATHER_CALENDAR_TREES
from src.problem_profiles import TRAFFIC

SYNTHETIC = "data/synthetic/TrafficVolumeData_{}_synthetic.csv"
e10.DATA |= {"HCM (tự tạo)": (SYNTHETIC.format("HCM_2015_2030"), "2015-01-01", TRAFFIC),
             "Hà Nội (tự tạo)": (SYNTHETIC.format("Hanoi_2026_2030"), "2026-01-01", TRAFFIC)}
WINDOWS = {"HCM (tự tạo)": ("2024-01-01", "2026-01-01"), "Hà Nội (tự tạo)": ("2026-01-01", "2028-01-01")}
TWO_YEARS = {**WINDOWS, "GD1351_R": ("2021-10-01", "2023-10-01"), "GD0801": ("2021-10-01", "2023-10-01"),
             "GD1501_A": ("2021-10-01", "2023-10-01"), "I-94": ("2016-07-01", "2018-07-01"), "Thuê xe": ("2011-01-01", "2013-01-01")}


def memory(dataset):
    data = e10.load(dataset)
    start, end = TWO_YEARS[dataset]
    traffic = data.tables["new"].loc[lambda t: (t.index >= start) & (t.index < end), data.target]
    usual = traffic.groupby([traffic.index.month, traffic.index.dayofweek, traffic.index.hour]).transform("mean")
    by_day = [values.groupby(values.index.normalize()).sum() for values in (traffic, usual)]
    deviation = (by_day[0] / by_day[1]).asfreq("D")
    return {"dataset": dataset, "real": dataset not in WINDOWS, "days": int(deviation.notna().sum()),
            "deviation_percent": 100 * deviation.std(), "correlation_with_day_before": deviation.corr(deviation.shift(1)),
            "correlation_with_week_before": deviation.corr(deviation.shift(7))}


def inputs(dataset):
    """LightGBM on the final test of step 6.2. The old trees' own calendar is the same five values."""
    start, end = WINDOWS[dataset]
    data, system = e10.trained_from(e10.load(dataset), start), pd.read_csv(e10.OUT / "step6_system.csv", parse_dates=["test_start"])
    test_start = system[(system.dataset == dataset) & (system.family == DAY_AHEAD_TREES)].test_start.iloc[0]
    hours = e10.scored_hours(data, test_start, end)
    actual = data.tables["new"].loc[hours, data.target]
    calendar = [name for name in data.inputs["new"] if not is_past_target(name)]
    row = {"dataset": dataset, "test_hours": len(hours),
           "last_week": np.abs(data.tables["new"].loc[hours, data.last_week] - actual).mean()}
    for name, kind, columns in (("calendar", "new", calendar), ("calendar_and_weather_of_the_hour", "old", None),
                                ("calendar_and_past_traffic", "new", None)):
        fitted = e10.fit(data, kind, "LightGBM", test_start.normalize(), columns)
        row[name] = np.abs(e10.predict(data, kind, fitted, hours) - actual).mean()
    return row


def main():
    wanted = sys.argv[1:] or ["memory", "system", "inputs"]
    if "memory" in wanted:
        table = pd.DataFrame([memory(dataset) for dataset in TWO_YEARS])
        print(table.round(2).to_string(index=False), flush=True)
        e10.save(table, "step6_memory.csv")
    if "system" in wanted:
        step4.WINDOWS = WINDOWS
        rows = [row for dataset in WINDOWS for family in (WEATHER_CALENDAR_TREES, DAY_AHEAD_TREES) for row in step4.one(dataset, family)]
        e10.save(pd.DataFrame(rows), "step6_system.csv")
    if "inputs" in wanted:
        table = pd.DataFrame([inputs(dataset) for dataset in WINDOWS])
        print(table.round(1).to_string(index=False), flush=True)
        e10.save(table, "step6_inputs.csv")


if __name__ == "__main__":
    main()
