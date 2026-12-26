"""E14 step 7 (design 3.11): the two synthetic cities, the only regions whose data reaches today on the live system.
Chooses nothing; an error more than 5% higher in either city would keep the new schedule off the system.
Usage: e14_step7_synthetic.py [--workers 3]
Output: outputs/e14/step7_synthetic.csv, step7_verdict.json"""
import argparse

import e10_step6_synthetic  # noqa: F401  it adds the two files to e10.DATA
import e14_common as e14
from e14_common import LEVELS, NOW, e9, e10
from e14_step3_score import WORST_LIMIT, by_situation, summary
from e14_step6_confirm import EVERY

CITIES = {"TP.HCM 2026": ("HCM (tự tạo)", "2026-01-01", "2027-01-01"), "Hà Nội 2027": ("Hà Nội (tự tạo)", "2027-01-01", "2028-01-01")}
e9.DATA |= {dataset: e10.DATA[dataset] for dataset, *_ in CITIES.values()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3)
    table, weekly, _ = e14.run_all(CITIES, e14.TREES, ((LEVELS, NOW), (LEVELS, EVERY)), parser.parse_args().workers)
    e14.save(table, "step7_synthetic.csv")
    change, count = by_situation(e14.change(table), (LEVELS, EVERY)), table.groupby(["every", "situation"]).retrains.mean()
    e14.save_json({**summary(change), "interval_95": e14.interval(weekly, (LEVELS, EVERY)),
                   "retrains": {f"{days} days": {city: float(count[days, city]) for city in CITIES} for days in (NOW, EVERY)},
                   "from_drift": int((table.retrains - table.from_schedule).sum()), "no city more than 5% worse": bool(change.max() <= WORST_LIMIT)}, "step7_verdict.json")
