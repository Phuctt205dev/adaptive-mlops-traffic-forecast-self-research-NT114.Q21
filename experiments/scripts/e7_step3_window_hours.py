"""E7 step 3: shorter comparison window and fewer required hours. Can any setting pass 1.2-1.7 together?

Same replay as step 2 (k2b3 scenarios, reference = 30 days before train_end with at least 151 rows), but the
current window is W days (3, 4, 5 or 7) and a check runs when the current window has at least a share H of its
hours (0.90 as deployed, or 0.75). For each check both the deployed PSI and the smoothed PSI (E, one extra
hour per group) are kept, then every threshold on a grid is scored with the K2 criteria:
  1.2 normal <= 5%; 1.3 +-10% <= 10%; 1.4 -30% and -50% >= 90% of models within 7 days;
  1.5 gradual -30% >= 90% by day 63; 1.6 COVID 3/3 sensors by 30/03; 1.7 gaps <= normal + 5 points.
A setting "passes" when some threshold passes all of them in both regions. The threshold range is read off
the same replay, so a winner still has to be checked on sensors it was not chosen on (step 3b).
Usage: e7_step3_window_hours.py [--score-only]
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "feature_drift.py").is_file())
sys.path.insert(0, str(ROOT / "experiments" / "scripts"))
import e7_step2_options as step2  # noqa: E402
replay = step2.replay

OUT = ROOT / "experiments" / "outputs" / "e7"
CHECKS = OUT / "step3_checks.csv"
RESULT = OUT / "step3_window_hours.json"
WINDOWS = (3, 4, 5, 7)
HOURS = (0.90, 0.75)
GRID = {"psi": np.round(np.arange(0.3, 3.01, 0.05), 2), "psi_e": np.round(np.arange(0.1, 1.51, 0.025), 3)}
NAMES = {"glasgow_GD0801": "Glasgow", "i94": "I-94"}


def point(series, dataset, scenario, train_end, nows, days_after):
    reference = series.between(train_end - step2.REFERENCE, train_end, True, False)
    start = series.times[np.searchsorted(series.times, np.datetime64(train_end))]
    rows = []
    for now, after in zip(nows, days_after):
        inside = start <= np.datetime64(now) <= series.times[-1]
        for window in WINDOWS:
            current = series.between(now - pd.Timedelta(days=window), now, False, True)
            row = {"dataset": dataset, "scenario": scenario, "train_end": train_end.date(), "check": now.date(),
                   "days_after_change": after, "window": window, "rows": len(current), "psi": None, "psi_e": None}
            if inside and len(reference) >= step2.MIN_ROWS and len(current) >= 2:
                row.update(psi=round(step2.psi(reference, current), 6), psi_e=round(step2.psi(reference, current, 1.0), 6))
            row["inside"] = bool(inside and len(reference) >= step2.MIN_ROWS)
            rows.append(row)
    return rows


def build():
    rows, started = [], time.time()
    for dataset, points in replay.STABLE.items():
        frame = replay.load(dataset)
        for scenario in replay.SCENARIOS:
            for train_end in points:
                change = train_end + pd.Timedelta(days=replay.CHANGE_AFTER)
                days = range(replay.FIRST_CHECK, replay.LAST_CHECK + 1)
                rows += point(step2.Series(replay.apply(frame, change, scenario)), dataset, scenario, train_end,
                              [train_end + pd.Timedelta(days=d) for d in days], [d - replay.CHANGE_AFTER for d in days])
            print(f"[{time.strftime('%H:%M:%S')}] {dataset} {scenario} done ({len(rows)} rows, "
                  f"{time.time() - started:.0f} s)", flush=True)
    for dataset in ("glasgow_GD0801", "glasgow_GD1351_R", "glasgow_GD1501_A"):
        series = step2.Series(replay.load(dataset))
        train_end, lockdown = pd.Timestamp("2020-03-01"), pd.Timestamp("2020-03-23")
        nows = list(pd.date_range("2020-03-08", "2020-05-31", freq="D"))
        rows += point(series, dataset, "covid", train_end, nows, [(n - lockdown).days for n in nows])
        print(f"[{time.strftime('%H:%M:%S')}] {dataset} covid done", flush=True)
    pd.DataFrame(rows).to_csv(CHECKS, index=False, lineterminator="\n")


def evaluate(checks, column, threshold):
    """K2 criteria for one setting (already filtered to one window, `checked` = enough hours)."""
    alarm = checks.checked & (checks[column] > threshold)
    checks = checks.assign(alarm=alarm)
    after = checks[(checks.days_after_change >= 0) & checks.checked]
    marks, values = {}, {}
    for key, name in NAMES.items():
        mine = after[after.dataset == key]
        share = mine.groupby("scenario").alarm.mean()
        sub = checks[checks.dataset == key]

        def caught(scenario, last_day):
            week = sub[(sub.scenario == scenario) & sub.days_after_change.between(0, last_day)]
            return float(week.groupby("train_end").alarm.any().mean())

        v = {"normal": float(share["normal"]), "small": float(max(share["up_10"], share["down_10"])),
             "down_30": caught("down_30", 7), "down_50": caught("down_50", 7), "gradual": caught("gradual_30", 63),
             "gap": float(max(share[g] for g in ("gap_3", "gap_7", "gap_14")) - share["normal"])}
        values[name] = v
        marks[name] = {"1.2": v["normal"] <= .05, "1.3": v["small"] <= .10,
                       "1.4": min(v["down_30"], v["down_50"]) >= .90, "1.5": v["gradual"] >= .90, "1.7": v["gap"] <= .05}
    covid = checks[(checks.scenario == "covid") & checks.days_after_change.between(-22, 7)]
    values["covid_sensors"] = int(covid.groupby("dataset").alarm.any().sum())
    marks["1.6"] = values["covid_sensors"] == 3
    passed = sum(int(m) for n in NAMES.values() for m in marks[n].values()) + int(marks["1.6"])
    return values, marks, passed


def score(table):
    result = []
    for window in WINDOWS:
        for hours in HOURS:
            need = int(hours * 24 * window)  # 7 days x 0.90 -> 151, as deployed
            setting = table[table.window == window].assign(checked=lambda t, n=need: t.inside & (t.rows >= n))
            for column, grid in GRID.items():
                best, passing = None, []
                for threshold in grid:
                    values, marks, passed = evaluate(setting, column, threshold)
                    if passed == 11:
                        passing.append(float(threshold))
                    if best is None or passed > best["passed"]:
                        best = {"threshold": float(threshold), "passed": passed, "values": values, "marks": marks}
                result.append({"window_days": window, "min_hours_share": hours, "min_hours": need,
                               "psi": "plain (A)" if column == "psi" else "no empty group (E)",
                               "passing_thresholds": passing, "best": best})
                print(f"W={window} H={hours:.2f} {column:5} pass-all thresholds: "
                      f"{(min(passing), max(passing)) if passing else 'none'}  best {best['passed']}/11 at "
                      f"{best['threshold']}", flush=True)
    return result


def main():
    if "--score-only" not in sys.argv or not CHECKS.exists():
        build()
    result = score(pd.read_csv(CHECKS))
    RESULT.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=bool), encoding="utf-8")


if __name__ == "__main__":
    main()
