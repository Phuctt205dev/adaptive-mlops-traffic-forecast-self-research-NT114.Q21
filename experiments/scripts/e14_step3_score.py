"""E14 step 3: score ONCE on the scoring group; the schedule comes from step 2 and is not changed here.

Usage: e14_step3_score.py run <LightGBM|XGBoost|RandomForest> [--workers 2]
       e14_step3_score.py verdict                     the criteria of design 3.6 (number 5 needs step 4)
RandomForest is slow to train, so it only runs the ways the criteria need. The other schedules draw the trade-off.
Output: outputs/e14/step3_<algorithm>.csv, step3_weekly_<algorithm>.csv, step3_aging.csv, step3_scores.csv, step3_verdict.json
"""
import argparse
import json
import time

import pandas as pd

import e14_common as e14
from e14_common import EVENLY, LEVELS, NOW, SCHEDULE

FEWER, MEAN_LIMIT, WORST_LIMIT, NETWORK_LIMIT, TIMING = 1 / 3, 2.0, 5.0, 5.0, 2.0
COVID = ["GD1351_R COVID", "GD0801 COVID"]


def chosen():
    return json.loads((e14.OUT / "step2_choice.json").read_text(encoding="utf-8"))["every"]


def run(algorithm, workers):
    began, every = time.time(), chosen()
    needed = {} if algorithm != "RandomForest" else {"wanted": ((LEVELS, NOW), (SCHEDULE, NOW), (LEVELS, every), (EVENLY, every))}
    table, weekly, aging = e14.run_all(e14.SCORING, (algorithm,), workers=workers, **needed)
    e14.save(table, f"step3_{algorithm}.csv")
    e14.save(weekly, f"step3_weekly_{algorithm}.csv", digits=1)
    if len(aging):
        e14.save(aging, f"step3_aging_{algorithm}.csv", digits=1)
    print(f"{algorithm}: ALL DONE in {time.time() - began:.0f} s", flush=True)


def by_situation(changes, way):
    """Mean of the types of model for each situation."""
    return changes[way].groupby("situation", sort=False).mean()


def summary(values):
    return {"mean": round(float(values.mean()), 2), "worst": round(float(values.max()), 2),
            "by_situation": {name: round(float(value), 2) for name, value in values.items()}}


def verdict():
    every = chosen() or 0
    new = (LEVELS, every)
    table = pd.concat([pd.read_csv(e14.OUT / f"step3_{a}.csv") for a in e14.TREES], ignore_index=True)
    weekly = pd.concat([pd.read_csv(e14.OUT / f"step3_weekly_{a}.csv") for a in e14.TREES], ignore_index=True)
    numbers = ["wape", "mae", "retrains", "from_schedule", "cpu_seconds", "wape_after_lockdown", "worst_4_weeks"]
    scores = table.groupby(["situation", "algorithm", "way", "every"], sort=False)[numbers].mean().reset_index()
    e14.save(scores, "step3_scores.csv")
    count = scores.pivot_table(index="situation", columns=["way", "every"], values="retrains", sort=False)     # mean of the types of model

    error = by_situation(e14.change(table), new)
    lockdown = by_situation(e14.change(table[table.situation.isin(COVID)], column="wape_after_lockdown"), new)
    saved = 1 - count[new].sum() / count[(LEVELS, NOW)].sum()
    fixed, saved_fixed = by_situation(e14.change(table, (SCHEDULE, NOW)), new), 1 - count[new].sum() / count[(SCHEDULE, NOW)].sum()
    timing = by_situation(e14.change(table, (EVENLY, every)), new)
    in_covid = float(timing[COVID].mean())
    result = {
        "every": every or None,
        "against_the_system": {**summary(error), "interval_95": e14.interval(weekly, new),
                               "retrains_now": round(float(count[(LEVELS, NOW)].sum()), 1), "retrains_new": round(float(count[new].sum()), 1),
                               "fewer_retrains_percent": round(100 * float(saved), 1)},
        "eleven_weeks_after_lockdown": summary(lockdown),
        "against_a_fixed_28_day_schedule": {**summary(fixed), "interval_95": e14.interval(weekly, new, (SCHEDULE, NOW)),
                                            "retrains_fixed": round(float(count[(SCHEDULE, NOW)].sum()), 1),
                                            "fewer_retrains_percent": round(100 * float(saved_fixed), 1)},
        "against_the_same_number_at_equal_distances": {**summary(timing), "mean_covid": round(in_covid, 2),
                                                       "interval_95_covid": e14.interval(weekly, new, (EVENLY, every), COVID)},
        "criteria": {"1 mean <= +2%": bool(error.mean() <= MEAN_LIMIT), "2 no situation > +5%": bool(error.max() <= WORST_LIMIT),
                     "3 after the lockdown <= +5% at both": bool(lockdown.max() <= WORST_LIMIT), "4 at least 1/3 fewer retrains": bool(saved >= FEWER)},
        "question_2": {"fewer retrains, not worse than a fixed schedule": bool(saved_fixed >= FEWER and fixed.mean() <= MEAN_LIMIT),
                       "right moment": "helps" if in_covid <= -TIMING else "worse" if in_covid >= TIMING else "about the same"}}
    networks = e14.OUT / "step4_networks.csv"
    if networks.exists():
        changes = e14.change(pd.read_csv(networks))[new].unstack("algorithm")
        result["networks"] = {name: summary(changes[name]) for name in changes}
        result["criteria"]["5 LSTM and GRU each <= +5%"] = bool((changes.mean() <= NETWORK_LIMIT).all())

    pd.set_option("display.width", 220)
    print("WAPE, mean of the turns and of the types of model that ran")
    print(scores.pivot_table(index=["way", "every"], columns="situation", values="wape", sort=False).round(2).to_string())
    print("\nretrains, mean of the turns")
    print(count.T.round(1).to_string())
    trade = e14.change(table[table.algorithm != "RandomForest"])
    print("\nchange against the system, %, LightGBM and XGBoost")
    print(trade.groupby("situation", sort=False).mean().T.round(1).assign(mean=trade.mean().round(2)).to_string())
    e14.save_json(result, "step3_verdict.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "verdict"))
    parser.add_argument("algorithm", nargs="?", choices=e14.TREES)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    verdict() if args.command == "verdict" else run(args.algorithm, args.workers)


if __name__ == "__main__":
    main()
