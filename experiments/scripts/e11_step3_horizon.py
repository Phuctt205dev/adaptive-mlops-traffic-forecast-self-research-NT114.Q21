"""E11 step 3: how good is a forecast 1 to 30 days ahead (E11 design 3.4)? From the saved forecasts, nothing is trained.

The origins, hours and rules of step 3 of E10: at 00:00 of every third day the network of seed 42 forecasts 30 days in a
row. Next to it, repeating the last known week and the LightGBM of E10.
Usage: e11_step3_horizon.py
Output: outputs/e11/step3_horizon.csv
"""
import pandas as pd

import e11_common as e11
from e11_common import e10
from e11_step2_score import forecasts


def one(situation, network, trees):
    dataset, start, end = e10.SCORING[situation]
    data = e10.load(dataset)
    table = forecasts("scoring", situation, network, "ahead")
    table["day_ahead"] = (table.date_time.dt.normalize() - table.origin).dt.days + 1
    table = table[table.date_time.isin(e10.scored_hours(data, start, end))]
    table["actual"] = data.tables["new"].loc[table.date_time, data.target].to_numpy(dtype=float)
    rows = []
    for day, part in table.groupby("day_ahead"):
        tree = trees.loc[(situation, day)]
        assert len(part) == tree.hours and abs(part.actual.mean() - tree.actual_mean) < .001     # the hours of E10
        rows.append({"situation": situation, "network": network, "day_ahead": day, "hours": len(part), "origins": part.origin.nunique(),
                     "actual_mean": part.actual.mean(), "week_wape": tree.week_wape, "lightgbm_wape": tree.new_wape,
                     "new_wape": e10.wape(part.actual, part.forecast), "new_bias": 100 * (part.forecast.sum() / part.actual.sum() - 1)})
    return rows


def main():
    trees = pd.read_csv(e10.OUT / "step3_horizon.csv").set_index(["situation", "day_ahead"])
    table = pd.DataFrame([row for situation in e10.SCORING for network in e11.NETWORKS for row in one(situation, network, trees)])
    e11.save(table, "step3_horizon.csv")
    periods = pd.cut(table.day_ahead, [0, 1, 7, 14, 30], labels=["1", "2-7", "8-14", "15-30"])
    total = table.actual_mean * table.hours
    sums = table[["week_wape", "lightgbm_wape", "new_wape"]].mul(total, axis=0).assign(total=total)
    sums = sums.groupby([table.situation, table.network, periods], sort=False, observed=True).sum()
    print((sums.div(sums.total, axis=0)).drop(columns="total").unstack().round(1).to_string())
    seventh = table[table.day_ahead == 7]
    print(seventh[["situation", "network", "week_wape", "lightgbm_wape", "new_wape"]].round(1).to_string(index=False))
    print(f"4. day 7 not worse than last week: {(seventh.new_wape <= seventh.week_wape).sum()}/{len(seventh)}")


if __name__ == "__main__":
    main()
