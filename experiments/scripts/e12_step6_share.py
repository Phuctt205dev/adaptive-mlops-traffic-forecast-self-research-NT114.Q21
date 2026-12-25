"""E12 step 6: should the network that is served still learn the whole window (E12 design 3.7)?

Step 6 of E9 with the new networks. On the same eight retraining days one network learns the first 85% of the hours of
the 24-month window, which is the network that is scored, and one learns all of it, which is the one that is served.
Both forecast the next 28 days, each day from its own 00:00. The error is the mean of three seeds.
Usage: e12_step6_share.py [--workers 4]
Output: outputs/e12/step6_share.csv
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import e12_common as e12
from e12_common import DAY, e10
from src.training_splits import split_window

DAYS = {"GD1351_R": ("2020-04-06", "2020-06-01", "2020-09-07", "2022-12-05", "2023-04-03"),     # e9_step6_neural.py
        "I-94": ("2016-10-03", "2017-03-06", "2017-10-02")}


def one(task):
    dataset, day, network, seed, share = task
    data, day = e10.load(dataset), pd.Timestamp(day)
    start, until = max(data.first, day - pd.DateOffset(months=e10.WINDOW_MONTHS)), None
    if share < 1:
        window = pd.DataFrame({"date_time": e10.scored_hours(data, start, day)})
        until = split_window(window, 1 - share, day_ahead=True)[1].date_time.min().normalize()
    model = e12.fit(dataset, network, day, seed, until)
    forecast = data.history.replay(model, pd.date_range(day, periods=e12.EVERY))["forecast"]
    hours = e10.scored_hours(data, day, day + e12.EVERY * DAY)
    actual = data.tables["new"].loc[hours, data.target]
    return {"dataset": dataset, "decision": f"{day:%Y-%m-%d}", "network": network, "seed": seed, "share": share,
            "hours": len(hours), "mae": (forecast[hours] - actual).abs().mean()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    began = time.time()
    tasks = [(dataset, day, network, seed, share) for dataset, days in DAYS.items() for day in days
             for network in e12.NETWORKS for seed in e12.SEEDS for share in (.85, 1.0)]
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        table = pd.DataFrame(list(pool.map(one, tasks)))
    wide = table.pivot_table(index=["network", "dataset", "decision"], columns="share", values="mae", sort=False).set_axis(["mae_85", "mae_100"], axis=1)
    wide["change"] = 100 * (wide.mae_100 / wide.mae_85 - 1)
    print(wide.round(1).to_string())
    for network, part in wide.groupby(level="network", sort=False):
        better = int((part.mae_100 < part.mae_85).sum())
        print(f"{network}: 100% better on {better}/{len(part)} days, mean change {part.change.mean():+.1f}% "
              f"-> {'100%' if better >= 6 and part.change.mean() <= 0 else '85%'}")
    e12.save(table, "step6_share.csv")
    print(f"ALL DONE in {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
