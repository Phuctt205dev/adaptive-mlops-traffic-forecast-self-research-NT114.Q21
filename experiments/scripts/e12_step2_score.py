"""E12 step 2, second half: the tables of the first day, from the saved forecasts (E12 design 3.3). Nothing is trained.

Every day is forecast from its own 00:00 and scored on the hours of E10. On the same hours: the same hour one week
earlier, the trees of E10, the networks before E12 and the new networks. The error of a new network is the mean of its
three seeds. The older networks are scored twice: forecasting the whole day alone, and one hour ahead with the actual
hour before, which is how the system scored them.
Usage: e12_step2_score.py [--group scoring|probe [--only situation]]
Output: outputs/e12/step2_score.csv, step2_weekly.csv (probe: step1_system.csv)
"""
import argparse

import pandas as pd

import e12_common as e12
from e10_step2_score import change_interval
from e12_common import e10
from e12_fits import path, tasks

WEEK, HOUR, OLD, TREE = "cùng giờ tuần trước", "mạng cũ, biết giờ ngay trước", "mạng cũ", "LightGBM"
seed_way = "mạng mới, seed {}".format


def forecasts(group, situation, network, way):
    """The saved forecasts of one network over a period: a column per way of forecasting."""
    parts = []
    for task in tasks(group):
        if task[:2] == (situation, network):
            saved = pd.read_csv(path(task), parse_dates=["date_time"])
            if way == "ahead" and "origin" not in saved:       # this fit made no forecasts of 30 days
                continue
            names = {"day": seed_way(task[3]) if task[2] == "new" else OLD, "hour": HOUR, "ahead": seed_way(task[3])}
            parts.append(saved[saved.way.isin(["ahead"] if way == "ahead" else ["day", "hour"])]
                         .assign(name=lambda t, names=names: t.way.map(names)))
    table = pd.concat(parts)
    return table.assign(origin=pd.to_datetime(table.origin)) if way == "ahead" else table


def one(group, situation, network):
    dataset, start, end = getattr(e10, group.upper())[situation]
    data, start = e10.load(dataset), pd.Timestamp(start)
    hours = e10.scored_hours(data, start, end)
    table = forecasts(group, situation, network, "day").pivot(index="date_time", columns="name", values="forecast").loc[hours]
    table[WEEK] = data.tables["new"].loc[hours, data.last_week]
    actual = data.tables["new"].loc[hours, data.target].astype(float)
    error = table.sub(actual, axis=0).abs()
    if error.isna().any(axis=None):
        raise ValueError(f"{situation} {network}: some hours have no forecast.")
    seeds = [seed_way(seed) for seed in e12.SEEDS]
    error[network] = error[seeds].mean(axis=1)
    week = start + ((hours - start) // (7 * e10.DAY)) * (7 * e10.DAY)
    weekly = error.assign(actual_sum=actual).groupby(week.rename("week_start")).sum()
    weekly = weekly.reset_index().melt(["week_start", "actual_sum"], var_name="way", value_name="error_sum")
    row = {"situation": situation, "network": network, "hours": len(hours), "actual_mean": actual.mean(),
           **{f"{name}_wape": 100 * error[way].sum() / actual.sum()
              for name, way in (("week", WEEK), ("old_hour", HOUR), ("old", OLD), ("new", network))},
           **{f"new_seed{seed}_wape": 100 * error[seed_way(seed)].sum() / actual.sum() for seed in e12.SEEDS}}
    return row, weekly.assign(situation=situation, network=network)


def add_trees(group, rows, weekly):
    """The trees of E10 on the same hours. Their weekly errors were saved for the scoring group only."""
    if group == "probe":
        scores = pd.read_csv(e10.OUT / "step1_inputs.csv")
        scores = scores[(scores.inputs == "bỏ thời tiết") & (scores.algorithm == TREE)].set_index("situation")
        for row in rows:
            assert row["hours"] == scores.hours[row["situation"]]
            row["lightgbm_wape"] = scores.wape[row["situation"]]
        return weekly
    scores, saved = pd.read_csv(e10.OUT / "step2_score.csv"), pd.read_csv(e10.OUT / "step2_weekly.csv", parse_dates=["week_start"])
    saved = saved[(saved.algorithm == TREE) & (saved.way == "cây mới")]
    for row in rows:
        for algorithm, tree in scores[scores.situation == row["situation"]].set_index("algorithm").iterrows():
            assert row["hours"] == tree.hours and abs(row["actual_mean"] - tree.actual_mean) < .001 and abs(row["week_wape"] - tree.week_wape) < .001
            row[f"{algorithm.lower()}_wape"] = tree.new_wape
    return pd.concat([weekly, *(saved.assign(way=TREE, network=network)[weekly.columns] for network in e12.NETWORKS)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", choices=("scoring", "probe"), default="scoring")
    parser.add_argument("--only", help="probe: score this situation again and keep the saved rows of the others")
    args = parser.parse_args()
    group, situations = args.group, list(getattr(e10, args.group.upper()))
    if args.only and (group != "probe" or args.only not in situations):
        parser.error(f"--only takes a situation of the exploration group: {', '.join(e10.PROBE)}")
    rows, weekly = zip(*(one(group, situation, network) for situation in situations for network in e12.NETWORKS
                         if args.only in (None, situation)))
    weekly = add_trees(group, rows, pd.concat(weekly))
    for row in rows:
        mine = weekly[(weekly.situation == row["situation"]) & (weekly.network == row["network"])]
        for name, way in (("week", WEEK), ("old", OLD), ("lightgbm", TREE)):
            row[f"new_vs_{name}"] = 100 * (row["new_wape"] / row[f"{name}_wape"] - 1)
            if (mine.way == way).any():
                row[f"new_vs_{name}_low"], row[f"new_vs_{name}_high"] = change_interval(mine, row["network"], way)
    table = pd.DataFrame(rows)
    if args.only:
        saved = pd.read_csv(e12.OUT / "step1_system.csv")
        table = pd.concat([saved[saved.situation != args.only], table])
        table = table.sort_values("situation", key=lambda names: names.map(situations.index), kind="stable")
    print(table[[c for c in table if "wape" in c or "_vs_" in c or c in ("situation", "network")]].round(1).to_string(index=False))
    for network, part in table.groupby("network"):
        print(f"{network}: mean change against LightGBM {part.new_vs_lightgbm.mean():+.1f}%, against last week "
              f"{part.new_vs_week.mean():+.1f}%, against the older network {part.new_vs_old.mean():+.1f}%")
    print(f"1. better than last week: {(table.new_wape < table.week_wape).sum()}/{len(table)}   "
          f"2. better than the older networks: {(table.new_wape < table.old_wape).sum()}/{len(table)}")
    if group == "probe":
        e12.save(table, "step1_system.csv")
    else:
        e12.save(table, "step2_score.csv")
        e12.save(weekly[["situation", "network", "way", "week_start", "actual_sum", "error_sum"]], "step2_weekly.csv", digits=1)


if __name__ == "__main__":
    main()
