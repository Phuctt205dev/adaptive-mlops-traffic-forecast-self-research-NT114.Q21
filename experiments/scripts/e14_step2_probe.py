"""E14 step 2: run every schedule on the probe group and pick ONE with the rule of design 3.5.

Usage: e14_step2_probe.py [--workers 2]
Output: outputs/e14/step2_probe.csv, step2_choice.json
"""
import argparse
import time

import e14_common as e14

MEAN_LIMIT, WORST_LIMIT, ALGORITHMS = 2.0, 5.0, ("LightGBM", "XGBoost")


def choose(table):
    """The sparsest schedule such that it and every denser one keep the error (design 3.5)."""
    changes = e14.change(table)[e14.LEVELS].groupby("situation", sort=False).mean()
    chosen, passed = e14.NOW, {}
    for every in e14.EVERY[1:]:
        mine = changes[every or 0]
        passed[str(every or "không có lịch")] = {"mean": round(float(mine.mean()), 2), "worst": round(float(mine.max()), 2),
                                                 "passes": bool(mine.mean() <= MEAN_LIMIT and mine.max() <= WORST_LIMIT)}
    for every in e14.EVERY[1:]:
        if not passed[str(every or "không có lịch")]["passes"]:
            break
        chosen = every
    return changes, {"every": chosen, "levels": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2)
    began = time.time()
    table, _weekly, _aging = e14.run_all(e14.PROBE, ALGORITHMS, workers=parser.parse_args().workers)
    e14.save(table, "step2_probe.csv")
    changes, choice = choose(table)
    print("WAPE, mean of the turns and of the two types of model")
    print(table.groupby(["situation", "way", "every"], sort=False).wape.mean().unstack("every").round(2).to_string())
    print("\nretrains, mean of the turns")
    print(table.groupby(["situation", "way", "every"], sort=False).retrains.mean().unstack("every").round(1).to_string())
    print("\nchange against three levels + 28 days, %")
    print(changes.round(2).to_string())
    e14.save_json(choice, "step2_choice.json")
    print(f"ALL DONE in {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
