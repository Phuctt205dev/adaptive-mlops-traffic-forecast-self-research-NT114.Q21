"""E14 step 1: before anything new, the replay must give the numbers E10 already published, and e9.psi_at's drift measure.

Usage: e14_step1_check.py
Output: outputs/e14/step1_check.csv (this replay next to outputs/e10/step5_policies.csv); fails when they differ
"""
import numpy as np
import pandas as pd

import e14_common as e14
from e14_common import e9, e10


def same_psi(dataset, pairs=250):
    """How far the drift measure is from e9.psi_at on random pairs of training day and check day."""
    raw, rng = e9.raw({"I-94": "i94"}.get(dataset, dataset)), np.random.default_rng(7)
    traffic, days, worst, skipped = e14.Traffic(dataset), pd.date_range(raw.date_time.min().ceil("D"), raw.date_time.max().floor("D")), 0.0, 0
    for _ in range(pairs):
        train_end = days[rng.integers(40, len(days) - 5)]
        day = train_end + int(rng.integers(1, 200)) * e14.DAY
        expected, got = e9.psi_at(raw, train_end, day)[1], traffic.psi(train_end, day)
        assert (expected is None) == (got is None), (dataset, train_end, day, expected, got)
        skipped += expected is None
        worst = max(worst, 0 if expected is None else abs(expected - got))
    return worst, skipped


def main():
    for dataset in ("GD1501_A", "GD1351_R", "GD0801", "I-94"):
        worst, skipped = same_psi(dataset)
        print(f"PSI {dataset}: largest difference {worst:.6f}, {skipped}/250 checks skipped by both", flush=True)
        assert worst == 0
    published, rows = pd.read_csv(e10.OUT / "step5_policies.csv").set_index(["scenario", "policy"]), []
    for scenario, (dataset, start, end) in e9.REAL.items():
        replay = e14.Replay({"i94": "I-94"}.get(dataset, dataset), start, end, "LightGBM")
        three = replay.run(True, e14.NOW)
        runs = {"Không cập nhật": replay.run(False), "Theo lịch 28 ngày": replay.run(False, e14.NOW), "Ba mức": three,
                "Đối chứng: lịch cùng số lần": replay.evenly(len(three["retrains"]))}
        for policy, run in runs.items():
            old = published.loc[(scenario, policy)]
            rows.append({"scenario": scenario, "policy": policy, "wape": replay.wape(run["errors"]), "wape_e10": old.wape,
                         "retrains": len(run["retrains"]), "retrains_e10": int(old.retrains),
                         "from_schedule": sum(why == "schedule" for _, why in run["retrains"]), "from_schedule_e10": int(old.from_schedule)})
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    same = (table.wape - table.wape_e10).abs().max() < 1e-3 and (table.retrains == table.retrains_e10).all() \
        and (table.from_schedule == table.from_schedule_e10).all()
    e14.save(table, "step1_check.csv")
    assert same, "the replay does not give the numbers of E10"
    print("same as E10")


if __name__ == "__main__":
    main()
