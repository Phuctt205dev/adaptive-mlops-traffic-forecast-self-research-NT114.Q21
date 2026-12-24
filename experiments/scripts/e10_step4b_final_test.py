"""E10 step 4b: the final tests of step 4 for all three trees, with 95% intervals (E10 section 4.5).

run_pipeline scores only the tree it selects, so step 4 cannot tell whether a difference comes from the inputs, from
the tree that happened to be selected, or from chance. Here every tree learns the same window, up to 00:00 of the
first test day, and is scored on the same hours, with the old inputs, the new ones, and the new ones plus the weather of
the day before. Run after step 4: it explains the numbers, it does not choose anything.
Usage: e10_step4b_final_test.py [dataset]
Output: outputs/e10/step4b_final_test.csv
"""
import sys

import numpy as np
import pandas as pd

import e10_common as e10
from e10_step2_score import change_interval
from e10_step4_system import WINDOWS
from src.model_variants import DAY_AHEAD_TREES, WEATHER_CALENDAR_TREES

FAMILY = {"old": WEATHER_CALENDAR_TREES, "new": DAY_AHEAD_TREES, "candidates": DAY_AHEAD_TREES + " with weather"}
WEEK = "last week"


def one(dataset):
    start, end = WINDOWS[dataset]
    data = e10.trained_from(e10.load(dataset), start)
    system = pd.read_csv(e10.OUT / "step4_system.csv", parse_dates=["test_start"])
    selected = system[(system.dataset == dataset) & system.selected].set_index("family")
    test_start = selected.test_start.iloc[0]
    day, hours = test_start.normalize(), e10.scored_hours(data, test_start, end)
    actual = data.tables["new"].loc[hours, data.target].to_numpy(dtype=float)
    learned = data.tables["new"].loc[pd.Timestamp(start):day - pd.Timedelta(hours=1), data.target]

    forecasts = {WEEK: data.tables["new"].loc[hours, data.last_week].to_numpy()}
    for algorithm in e10.TRAINERS:
        for kind in FAMILY:
            forecasts[kind, algorithm] = e10.predict(data, kind, e10.fit(data, kind, algorithm, day), hours)
    week = day + ((hours - day) // (7 * e10.DAY)) * (7 * e10.DAY)
    weekly = pd.concat([pd.DataFrame({"week_start": week, "error_sum": np.abs(forecast - actual)})
                        .groupby("week_start").sum().reset_index().assign(way=str(way)) for way, forecast in forecasts.items()])

    before = ("old", selected.algorithm[FAMILY["old"]])   # what the website served before the change
    rows = []
    for way, forecast in forecasts.items():
        if way == WEEK:
            continue
        mae = np.abs(forecast - actual).mean()
        row = {"dataset": dataset, "family": FAMILY[way[0]], "algorithm": way[1],
               "selected": selected.algorithm.get(FAMILY[way[0]]) == way[1], "test_mae": mae,
               "total_error_percent": 100 * (forecast.sum() / actual.sum() - 1),
               "test_hours": len(hours), "test_weeks": week.nunique(), "learned_mean": learned.mean(), "test_mean": actual.mean()}
        for name, other in (("last_week", WEEK), ("old_selected", before)):
            row[f"vs_{name}"] = 100 * (mae / np.abs(forecasts[other] - actual).mean() - 1)
            row[f"vs_{name}_low"], row[f"vs_{name}_high"] = change_interval(weekly, str(way), str(other))
        if way[0] == "new" and row["selected"]:   # the same setting as step 4
            assert abs(mae / selected.test_mae[FAMILY["new"]] - 1) < 0.001
        rows.append(row)
        print(f"{dataset:9s} {way[0]:10s} {way[1]:12s} {'selected' if row['selected'] else '':8s} MAE {mae:6.1f}  total "
              f"{row['total_error_percent']:+5.1f}%  against last week {row['vs_last_week']:+5.1f}% ({row['vs_last_week_low']:+.1f} to "
              f"{row['vs_last_week_high']:+.1f})  against the old tree {row['vs_old_selected']:+5.1f}% "
              f"({row['vs_old_selected_low']:+.1f} to {row['vs_old_selected_high']:+.1f})", flush=True)
    return rows


def main():
    names = [name for name in WINDOWS if all(word in name for word in sys.argv[1:])]
    table = pd.DataFrame([row for name in names for row in one(name)])
    if not sys.argv[1:]:
        e10.save(table, "step4b_final_test.csv")


if __name__ == "__main__":
    main()
