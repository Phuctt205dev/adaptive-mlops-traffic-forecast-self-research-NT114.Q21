"""E10 step 5: do E9's conclusions about when to retrain still hold with the new inputs (E10 design 3.6)?

E9's own simulator, situations, thresholds and scoring; only the rows the model learns from are replaced. The four
numbers of the three levels are NOT searched again.
Usage: e10_step5_policies.py [situation words ...]
Output: outputs/e10/step5_policies.csv
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e9_common as e9
import e10_common as e10

CHOICE = json.loads((e9.OUT / "step3_choice.json").read_text(encoding="utf-8"))["3b all three"]
THREE = (CHOICE["warn"], CHOICE["big"], int(CHOICE["repeats"]), CHOICE["growth"])


class DayAheadSimulator(e9.Simulator):
    """E9's day-by-day replay of one situation with the inputs known at 00:00."""

    def __init__(self, dataset, m0_end, end):
        super().__init__(dataset, m0_end, end)
        data = e10.load({"i94": "I-94"}.get(dataset, dataset))
        before = len(self.times)
        self.df = data.tables["new"].loc[data.hours].rename_axis("date_time").reset_index()
        self.ahead = self.df[(self.df.date_time >= self.m0_end) & (self.df.date_time < self.end)]
        self.times, self.actual = self.ahead.date_time.to_numpy(), self.ahead[e9.TARGET].to_numpy(dtype=float)
        assert len(self.times) == before, "both kinds must be scored on the same hours"


def one(item):
    name, (dataset, m0_end, end) = item
    sim = DayAheadSimulator(dataset, m0_end, end)
    three = sim.run(THREE, every=28)
    count, length = len(three["retrains"]), (sim.end - sim.m0_end).days
    evenly = {sim.m0_end + round(i * length / (count + 1)) * e9.DAY for i in range(1, count + 1)}
    runs = {"Không cập nhật": sim.run(), "Theo lịch 28 ngày": sim.run(every=28), "Cập nhật ngay": sim.run((THREE[0], THREE[0], None, None)),
            "Đang chạy (lịch + PSI > 1,0)": sim.run(e9.CURRENT, every=28), "Ba mức": three,
            "Đối chứng: lịch cùng số lần": sim.run(on_days=evenly)}
    data = e10.load({"i94": "I-94"}.get(dataset, dataset))
    hours = pd.DatetimeIndex(sim.times)
    week = e10.wape(sim.actual, data.tables["new"].loc[hours, data.last_week])
    rows = [{"scenario": name, "policy": policy, "wape": r["wape"], "mae": r["mae"], "retrains": len(r["retrains"]),
             "from_schedule": sum(why == "schedule" for _, why in r["retrains"]),
             "warning_checks": sum(level == "warning" for _, level, _ in r["log"]), "last_week_wape": week}
            for policy, r in runs.items()]
    print(f"{name:24s} " + "  ".join(f"{r['policy']} {r['wape']:.2f} ({r['retrains']})" for r in rows), flush=True)
    return rows


def main():
    words = sys.argv[1:]
    items = [item for item in e9.REAL.items() if all(word in item[0] for word in words)]
    with ProcessPoolExecutor(2) as pool:
        table = pd.DataFrame([row for rows in pool.map(one, items) for row in rows])
    if not words:
        e10.save(table, "step5_policies.csv")


if __name__ == "__main__":
    main()
