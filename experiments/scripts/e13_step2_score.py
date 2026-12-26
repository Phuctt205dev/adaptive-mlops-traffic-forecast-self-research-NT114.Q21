"""E13 step 2: score ONCE on the scoring group; the challenger comes from step 1 and is not changed here.

Usage: e13_step2_score.py run <LightGBM|XGBoost|RandomForest>     one algorithm, all situations and ways
       e13_step2_score.py verdict                                 the three criteria of design 3.3
Output: outputs/e13/step2_<algorithm>.csv, step2_weekly_<algorithm>.csv, step2_scores.csv, step2_verdict.json
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import e13_common as e13


def run(algorithm):
    started = time.time()
    table, weekly = e13.run_all([(name, spec, way, algorithm) for name, spec in e13.SCORING.items() for way in e13.WAYS], 4)
    e13.save(table, f"step2_{algorithm}.csv")
    e13.save(weekly, f"step2_weekly_{algorithm}.csv")
    print(f"{algorithm}: {time.time() - started:.0f} s", flush=True)


def interval(weekly, way, rounds=2000):
    """95% interval of the mean change over the situations, drawing whole weeks again (pairs kept together)."""
    rng, draws = np.random.default_rng(42), []
    cells = [(g[g.way == way].sort_values("week"), g[g.way == e13.NOW].sort_values("week"))
             for _, g in weekly.groupby(["scenario", "algorithm"])]
    cells = [(a.error.to_numpy(), b.error.to_numpy()) for a, b in cells]
    for _ in range(rounds):
        changes = []
        for new, old in cells:
            pick = rng.integers(0, len(new), len(new))
            changes.append(100 * (new[pick].sum() / old[pick].sum() - 1))
        draws.append(np.mean(changes))
    return [round(float(v), 2) for v in np.percentile(draws, [2.5, 97.5])]


def verdict():
    table = pd.concat([pd.read_csv(e13.OUT / f"step2_{a}.csv") for a in e13.EVERY], ignore_index=True)
    weekly = pd.concat([pd.read_csv(e13.OUT / f"step2_weekly_{a}.csv") for a in e13.EVERY], ignore_index=True)
    e13.save(table, "step2_scores.csv")
    way = json.loads((e13.OUT / "step1_choice.json").read_text(encoding="utf-8"))["way"]
    change = e13.against_now(table).groupby("scenario", sort=False).mean()[list(e13.WAYS)]
    mine = change[way]
    differs = mine[mine.abs() > 1e-9]
    result = {"way": way, "mean_change": round(float(mine.mean()), 2), "interval_95": interval(weekly, way),
              "better_in": int((mine < -1e-9).sum()), "situations": len(mine), "worst_change": round(float(mine.max()), 2),
              "where_it_differs": {"situations": len(differs), "mean_change": round(float(differs.mean()), 2)}}
    result["criteria"] = {"1 mean <= -3%": result["mean_change"] <= -3, "2 better in >= 6/8": result["better_in"] >= 6,
                          "3 none worse by > 2%": result["worst_change"] <= 2}
    (e13.OUT / "step2_verdict.json").write_bytes(json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"))
    print("WAPE, mean of the three algorithms")
    print(table.pivot_table(index="scenario", columns="way", values="wape", sort=False)[list(e13.WAYS)].round(2).to_string())
    print("\nchange against 24 months, %")
    print(change.round(1).to_string())
    print("mean", change.mean().round(2).to_dict())
    print({w: interval(weekly, w) for w in e13.WAYS if w != e13.NOW})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    verdict() if sys.argv[1] == "verdict" else run(sys.argv[2])
