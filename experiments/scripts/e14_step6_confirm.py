"""E14 step 6, the second round (design 3.10): is a 56-day schedule fine on data that chose nothing so far?

Round 1 chose 168 days on the exploration group and failed on the scoring group. 56 days looked fine there, but that was
seen after scoring, so it is scored again: trees on five new situations, and what was never run for 56 days on the
scoring group (RandomForest, LSTM, GRU).
Usage: e14_step6_confirm.py trees <LightGBM|XGBoost|RandomForest> [--workers 3]
       e14_step6_confirm.py networks [--workers 2]                 (needs the forecasts kept by step 4)
       e14_step6_confirm.py verdict
Output: outputs/e14/step6_*.csv, step6_verdict.json
"""
import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import e12_common as e12  # noqa: F401  first: it sets one thread a process before TensorFlow is loaded
import pandas as pd

import e14_common as e14
from e14_common import EVENLY, LEVELS, NOW, SCHEDULE
from e14_step3_score import COVID, FEWER, MEAN_LIMIT, NETWORK_LIMIT, WORST_LIMIT, by_situation, summary

EVERY = 56
FRESH = {
    "GD1351_R 03/2022": ("GD1351_R", "2022-03-01", "2022-10-01"), "GD0801 03/2022": ("GD0801", "2022-03-01", "2022-10-01"),
    "GD1501_A 03/2022": ("GD1501_A", "2022-03-01", "2022-10-01"), "I-94 10/2013": ("I-94", "2013-10-01", "2014-08-01"),
    "I-94 07/2015": ("I-94", "2015-07-01", "2016-07-01"),
}
WANTED = ((LEVELS, NOW), (SCHEDULE, NOW), (LEVELS, EVERY), (EVENLY, EVERY))


def trees(algorithm, workers):
    """Every type on the new situations; RandomForest also on the scoring group, where it never ran with 56 days."""
    groups = {"fresh": FRESH, **({"scoring": e14.SCORING} if algorithm == "RandomForest" else {})}
    for group, situations in groups.items():
        wanted = WANTED if group == "fresh" else ((LEVELS, EVERY), (EVENLY, EVERY))
        table, weekly, _ = e14.run_all(situations, (algorithm,), wanted, workers)
        e14.save(table, f"step6_{group}_{algorithm}.csv")
        e14.save(weekly, f"step6_{group}_weekly_{algorithm}.csv", digits=1)
    print(f"{algorithm}: ALL DONE", flush=True)


def networks(workers):
    from e14_step4_networks import one
    began, rows = time.time(), []
    tasks = [(name, spec, network, EVERY) for name, spec in e14.SCORING.items() for network in e14.NETWORKS]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        for future in as_completed([pool.submit(one, task) for task in tasks]):
            rows.append(future.result())
            print(f"[{time.time() - began:5.0f} s] {len(rows)}/{len(tasks)} {rows[-1]['situation']} {rows[-1]['algorithm']}", flush=True)
    order = {name: position for position, name in enumerate(e14.SCORING)}
    table = pd.DataFrame(rows).sort_values("algorithm")
    e14.save(table.sort_values("situation", key=lambda column: column.map(order), kind="stable"), "step6_networks.csv")
    print("networks: ALL DONE", flush=True)


def read(name, types=e14.TREES):
    return pd.concat([pd.read_csv(e14.OUT / name.format(a)) for a in types], ignore_index=True)


def compare(table, weekly, against):
    """Error and number of retrains of three levels + 56 days against another way, mean of the types of model."""
    new, count = (LEVELS, EVERY), table.groupby(["way", "every", "situation"]).retrains.mean()
    change = by_situation(e14.change(table, against), new)
    return {**summary(change), "interval_95": e14.interval(weekly, new, against), "retrains": round(float(count[new].sum()), 1),
            "retrains_of_the_other": round(float(count[against].sum()), 1),
            "fewer_retrains_percent": round(100 * float(1 - count[new].sum() / count[against].sum()), 1)}


def verdict():
    fresh, fresh_weekly = read("step6_fresh_{}.csv"), read("step6_fresh_weekly_{}.csv")
    scoring = pd.concat([read("step3_{}.csv"), pd.read_csv(e14.OUT / "step6_scoring_RandomForest.csv")], ignore_index=True)
    weekly = pd.concat([read("step3_weekly_{}.csv"), pd.read_csv(e14.OUT / "step6_scoring_weekly_RandomForest.csv")], ignore_index=True)
    nets = pd.concat([pd.read_csv(e14.OUT / "step4_networks.csv"), pd.read_csv(e14.OUT / "step6_networks.csv")], ignore_index=True)
    lockdown = by_situation(e14.change(scoring[scoring.situation.isin(COVID)], column="wape_after_lockdown"), (LEVELS, EVERY))
    by_network = e14.change(nets)[(LEVELS, EVERY)].unstack("algorithm")
    result = {"every": EVERY}
    for name, table, weeks in (("fresh", fresh, fresh_weekly), ("scoring", scoring, weekly)):
        result[name] = {"against_the_system": compare(table, weeks, (LEVELS, NOW)), "against_a_fixed_28_day_schedule": compare(table, weeks, (SCHEDULE, NOW)),
                        "against_the_same_number_at_equal_distances": compare(table, weeks, (EVENLY, EVERY))}
    result |= {"eleven_weeks_after_lockdown": summary(lockdown), "networks": {name: summary(by_network[name]) for name in by_network}}
    now = {name: result[name]["against_the_system"] for name in ("fresh", "scoring")}
    result["criteria"] = {
        "1 mean <= +2% in both groups": all(group["mean"] <= MEAN_LIMIT for group in now.values()),
        "2 no situation > +5% in either group": all(group["worst"] <= WORST_LIMIT for group in now.values()),
        "3 after the lockdown <= +5% at both": bool(lockdown.max() <= WORST_LIMIT),
        "4 at least 1/3 fewer retrains in both groups": all(group["fewer_retrains_percent"] >= 100 * FEWER for group in now.values()),
        "5 LSTM and GRU each <= +5%": bool((by_network.mean() <= NETWORK_LIMIT).all())}
    numbers = ["wape", "mae", "retrains", "from_schedule", "cpu_seconds"]
    e14.save(fresh.groupby(["situation", "algorithm", "way", "every"], sort=False)[numbers].mean().reset_index(), "step6_scores.csv")
    e14.save_json(result, "step6_verdict.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("trees", "networks", "verdict"))
    parser.add_argument("algorithm", nargs="?", choices=e14.TREES)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    verdict() if args.command == "verdict" else networks(args.workers) if args.command == "networks" else trees(args.algorithm, args.workers)


if __name__ == "__main__":
    main()
