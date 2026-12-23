"""E9 step 4: score the chosen three-level rule ONCE on the scoring group and compare it with the other ways
(E9 design 3.5-3.8). The four numbers are read from outputs/e9/step3_choice.json and are not changed here.

  synthetic: Glasgow GD0801, 17 models, same changes and counting as step 3, deployed rule vs three levels
  real:      the five E3 scenarios, one year each; the pass/fail rows use the three scoring scenarios only
Usage: e9_step4_score.py          the one scoring run
       e9_step4_score.py --dry    same code on tuning data only, to test the script (writes nothing)
Output: outputs/e9/step4_synthetic.csv, step4_policies.csv, step4_weekly.csv, step4_retrains.csv, step4_verdict.json
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e9_common as e9
import e9_step3_tune as step3

CHOICE = json.loads((e9.OUT / "step3_choice.json").read_text(encoding="utf-8"))["3b all three"]
THREE = (CHOICE["warn"], CHOICE["big"], int(CHOICE["repeats"]), CHOICE["growth"])
NOW = (CHOICE["warn"], CHOICE["warn"], None, None)      # "update at once": retrain on any detected change
SCORING = ("Glasgow COVID", "Glasgow ổn định", "I-94 (M0 đến 07/2017)")
SCORE_POINTS = [("GD0801", t) for t in pd.date_range("2022-11-01", "2023-06-15", freq="14D")]
DRY_REAL = {"I-94 07/2016 (dry)": ("i94", "2016-07-01", "2016-11-01")}
DRY_POINTS = [("GD1501_A", t) for t in pd.date_range("2022-11-01", "2022-12-01", freq="14D")]


def one_scenario(task):
    name, (dataset, m0_end, end) = task
    sim = e9.Simulator(dataset, m0_end, end)
    before = e9.Simulator(dataset, m0_end, end, share=0.85)
    three = sim.run(THREE, every=28)
    count, length = len(three["retrains"]), (sim.end - sim.m0_end).days
    evenly = {sim.m0_end + round(i * length / (count + 1)) * e9.DAY for i in range(1, count + 1)}
    runs = {"Không cập nhật": sim.run(), "Theo lịch 28 ngày": sim.run(every=28), "Cập nhật ngay": sim.run(NOW),
            "Đang chạy (lịch + PSI > 1,0)": sim.run(e9.CURRENT, every=28), "Ba mức": three,
            "Đối chứng: lịch cùng số lần": sim.run(on_days=evenly),
            "Tham khảo: trước cải tiến (85%)": before.run(e9.CURRENT, every=28)}
    policies, weekly, retrains = [], [], []
    week = ((sim.times - np.datetime64(sim.m0_end)) / np.timedelta64(7, "D")).astype(int)
    for policy, r in runs.items():
        policies.append({"scenario": name, "policy": policy, "wape": r["wape"], "mae": r["mae"], "retrains": len(r["retrains"]),
                         "from_schedule": sum(why == "schedule" for _, why in r["retrains"]), "fit_seconds": r["fit_seconds"],
                         "warning_checks": sum(level == "warning" for _, level, _ in r["log"])})
        for w in np.unique(week):
            pick = week == w
            weekly.append({"scenario": name, "policy": policy, "week_start": (sim.m0_end + 7 * int(w) * e9.DAY).date(),
                           "hours": int(pick.sum()), "wape": 100 * r["errors"][pick].sum() / sim.actual[pick].sum()})
        reasons = {day: psi for day, _, psi in r["log"]}
        retrains += [{"scenario": name, "policy": policy, "day": day.date(), "why": why, "psi": reasons.get(day)}
                     for day, why in r["retrains"]]
    return policies, weekly, retrains


def one_model(task):
    return e9.signals(*task)


def main():
    dry, started = "--dry" in sys.argv, time.time()
    real, points = (DRY_REAL, DRY_POINTS) if dry else (e9.REAL, SCORE_POINTS)
    dataset = points[0][0]
    with ProcessPoolExecutor(step3.WORKERS) as pool:
        waiting = [pool.submit(one_scenario, task) for task in real.items()]
        checks = pd.DataFrame([row for part in pool.map(one_model, points) for row in part])
        print(f"[{time.time() - started:3.0f}s] synthetic changes done", flush=True)
        parts = [w.result() for w in waiting]
    print(f"[{time.time() - started:3.0f}s] real scenarios done; rule {THREE}", flush=True)
    policies, weekly, retrains = (pd.DataFrame([row for p in parts for row in p[i]]) for i in range(3))
    table = step3.Table(checks)
    synthetic = pd.DataFrame({"deployed": table.score(e9.CURRENT), "three_levels": table.score(THREE)})
    verdict = []
    if not dry:
        now, new = synthetic.deployed, synthetic.three_levels
        verdict.append({"criterion": "1 normal false alarms <= 5%", "value": new[f"{dataset}/normal"], "pass": new[f"{dataset}/normal"] <= 5})
        for kind in ("up_10", "down_10"):
            limit = max(10, now[f"{dataset}/{kind}"])
            verdict.append({"criterion": f"2 {kind} false alarms <= {limit:.1f}%", "value": new[f"{dataset}/{kind}"],
                            "pass": new[f"{dataset}/{kind}"] <= limit})
        for kind in ("down_30", "down_50"):
            verdict.append({"criterion": f"3 {kind} caught within 7 days >= 90%", "value": new[f"{dataset}/{kind}"],
                            "pass": new[f"{dataset}/{kind}"] >= 90})
        wide = policies.pivot(index="scenario", columns="policy", values="wape")
        for name in SCORING:
            change = wide.loc[name, "Ba mức"] - wide.loc[name, "Đang chạy (lịch + PSI > 1,0)"]
            verdict.append({"criterion": f"4 WAPE change <= +0.1: {name}", "value": change, "pass": change <= 0.1})
        verdict = [{**v, "value": round(float(v["value"]), 3), "pass": bool(v["pass"])} for v in verdict]
        checks.round(6).to_csv(e9.OUT / "step4_signals.csv", index=False, lineterminator="\n")
        synthetic.round(3).to_csv(e9.OUT / "step4_synthetic.csv", lineterminator="\n")
        for frame, name in ((policies, "policies"), (weekly, "weekly"), (retrains, "retrains")):
            frame.round(4).to_csv(e9.OUT / f"step4_{name}.csv", index=False, lineterminator="\n")
        (e9.OUT / "step4_verdict.json").write_bytes(json.dumps({"rule": THREE, "verdict": verdict}, indent=2, ensure_ascii=False).encode("utf-8"))
    print(synthetic.round(1).to_string())
    print(policies.pivot(index="policy", columns="scenario", values="wape").round(2).to_string())
    print(policies.pivot(index="policy", columns="scenario", values="retrains").to_string())
    print(retrains[(retrains.policy == "Ba mức") & (retrains.why != "schedule")].to_string())
    for v in verdict:
        print("PASS" if v["pass"] else "FAIL", v["criterion"], v["value"])


if __name__ == "__main__":
    main()
