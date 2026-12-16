"""E7 step 2: five ways to decide drift, scored on the K2 drift questions 1.2-1.7 (offline replay, no cluster).

Replays exactly the windows of k2b3_drift_replay.py (deployed rule: current 7 days vs the 30 days before
train_end, skip a window with fewer than 151 rows, one check per day) and, for every check, keeps what each
option needs:
  A  as deployed: PSI > 1.0.
  B  per-model threshold from history only: the 95th percentile of PSI over the weekly windows of the year
     before train_end (each week vs the 30 days before it), never below 1.0.
  C  PSI > 1.0 on two daily checks in a row ("lasts long enough").
  D  B and C together.
  E  smoothed PSI > 1.0: every group gets one extra hour in both windows, so no group is ever empty
     (idea from the user's question "why does -10% alarm but +10% does not?").
Scoring (same counting as E4: checks from the change day on, skipped checks left out):
  1.2 normal alarms <= 5%; 1.3 +-10% alarms <= 10%; 1.4 sudden -30%/-50%: >= 90% of models alarm on days 0-7;
  1.5 gradual -30%: >= 90% of models alarm by day 63; 1.6 COVID: all 3 Glasgow sensors alarm by 2020-03-30;
  1.7 data gaps: alarms not above normal + 5 points.
Usage: e7_step2_options.py [--score-only]   (checks are cached in outputs/e7/step2_checks.csv)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "feature_drift.py").is_file())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "scripts"))
import k2b3_drift_replay as replay  # noqa: E402  same data, scenarios, windows and threshold as K2

OUT = ROOT / "experiments" / "outputs" / "e7"
CHECKS = OUT / "step2_checks.csv"
RESULT = OUT / "step2_options.json"
S = replay.S
REFERENCE, WINDOW, MIN_ROWS, THRESHOLD = (pd.Timedelta(days=S.drift_reference_days),
                                          pd.Timedelta(days=S.drift_window_days), 151, S.drift_traffic_psi_threshold)
OPTIONS = ("A", "B", "C", "D", "E")


def psi(reference, current, extra=0.0, bins=10):
    """src.feature_drift._numeric_psi, plus `extra` hours added to every group (E uses 1)."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0] = min(edges[0], current.min()) - 1e-9
    edges[-1] = max(edges[-1], current.max()) + 1e-9
    ref_counts = np.histogram(reference, bins=edges)[0] + extra
    cur_counts = np.histogram(current, bins=edges)[0] + extra
    p = np.maximum(ref_counts / ref_counts.sum(), 1e-6)
    q = np.maximum(cur_counts / cur_counts.sum(), 1e-6)
    return float(np.sum((q - p) * np.log(q / p)))


class Series:
    """Fast window lookups on one (possibly scenario-changed) dataset."""

    def __init__(self, frame):
        frame = frame.dropna(subset=["traffic_volume"])
        self.times = frame["date_time"].to_numpy()
        self.values = frame["traffic_volume"].to_numpy(dtype=float)

    def between(self, start, end, include_start, include_end):
        left = np.searchsorted(self.times, np.datetime64(start), "left" if include_start else "right")
        right = np.searchsorted(self.times, np.datetime64(end), "right" if include_end else "left")
        return self.values[left:right]


def history_threshold(series, train_end):
    """Option B: only data before train_end; weekly windows of the previous year."""
    values = []
    for week in range(1, 53):
        end = train_end - pd.Timedelta(days=7 * week)
        current = series.between(end - WINDOW, end, False, True)
        reference = series.between(end - WINDOW - REFERENCE, end - WINDOW, True, False)
        if len(current) >= MIN_ROWS and len(reference) >= MIN_ROWS:
            values.append(psi(reference, current))
    threshold = max(THRESHOLD, float(np.quantile(values, .95))) if len(values) >= 10 else THRESHOLD
    return threshold, len(values)


def replay_point(series, raw, dataset, scenario, train_end, checks, days_after):
    reference = series.between(train_end - REFERENCE, train_end, True, False)
    threshold_b, weeks = history_threshold(raw, train_end)
    production_start, production_end = series.times[np.searchsorted(series.times, np.datetime64(train_end))], series.times[-1]
    rows = []
    for now, after in zip(checks, days_after):
        row = {"dataset": dataset, "scenario": scenario, "train_end": train_end.date(), "check": now.date(),
               "days_after_change": after, "threshold_b": round(threshold_b, 4), "history_weeks": weeks}
        current = series.between(now - WINDOW, now, False, True)
        if np.datetime64(now) < production_start or np.datetime64(now) > production_end:
            row.update(status="skipped_outside", psi=None, psi_e=None)
        elif len(reference) < MIN_ROWS or len(current) < MIN_ROWS:
            row.update(status="skipped_rows", psi=None, psi_e=None)
        else:
            row.update(status="checked", psi=round(psi(reference, current), 6), psi_e=round(psi(reference, current, 1.0), 6))
        rows.append(row)
    return rows


def build():
    rows, started = [], time.time()
    for dataset, points in replay.STABLE.items():
        frame = replay.load(dataset)
        raw = Series(frame)
        for scenario in replay.SCENARIOS:
            for train_end in points:
                change = train_end + pd.Timedelta(days=replay.CHANGE_AFTER)
                days = range(replay.FIRST_CHECK, replay.LAST_CHECK + 1)
                rows += replay_point(Series(replay.apply(frame, change, scenario)), raw, dataset, scenario, train_end,
                                     [train_end + pd.Timedelta(days=d) for d in days],
                                     [d - replay.CHANGE_AFTER for d in days])
            print(f"[{time.strftime('%H:%M:%S')}] {dataset} {scenario} done ({len(rows)} checks, "
                  f"{time.time() - started:.0f} s)", flush=True)
    for dataset in ("glasgow_GD0801", "glasgow_GD1351_R", "glasgow_GD1501_A"):
        raw = Series(replay.load(dataset))
        train_end, lockdown = pd.Timestamp("2020-03-01"), pd.Timestamp("2020-03-23")
        nows = list(pd.date_range("2020-03-08", "2020-05-31", freq="D"))
        rows += replay_point(raw, raw, dataset, "covid", train_end, nows, [(n - lockdown).days for n in nows])
        print(f"[{time.strftime('%H:%M:%S')}] {dataset} covid done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CHECKS, index=False, lineterminator="\n")


def decide(checks):
    """Add one alarm column per option; C and D need the previous day's check of the same model."""
    checks = checks.sort_values(["dataset", "scenario", "train_end", "check"]).copy()
    ok = checks.status == "checked"
    checks["A"] = ok & (checks.psi > THRESHOLD)
    checks["B"] = ok & (checks.psi > checks.threshold_b)
    checks["E"] = ok & (checks.psi_e > THRESHOLD)
    previous = checks.groupby(["dataset", "scenario", "train_end"])
    checks["C"] = checks.A & previous.A.shift(1, fill_value=False)
    checks["D"] = checks.B & previous.B.shift(1, fill_value=False)
    return checks


def score(checks):
    names = {"glasgow_GD0801": "Glasgow", "i94": "I-94"}
    after = checks[(checks.days_after_change >= 0) & (checks.status == "checked")]
    result = {}
    for option in OPTIONS:
        row = {}
        for key, name in names.items():
            share = lambda s: float(after[(after.dataset == key) & (after.scenario == s)][option].mean())  # noqa: E731

            def caught(scenario, last_day):
                window = checks[(checks.dataset == key) & (checks.scenario == scenario)
                                & checks.days_after_change.between(0, last_day)]
                hits = window.groupby("train_end")[option].any()
                first = window[window[option]].groupby("train_end").days_after_change.min()
                return float(hits.mean()), (float(first.median()) if len(first) else None)

            row[name] = {"1.2 normal": share("normal"), "1.3 up 10%": share("up_10"), "1.3 down 10%": share("down_10"),
                         "1.4 down 30%": caught("down_30", 7)[0], "1.4 down 50%": caught("down_50", 7)[0],
                         "1.4 median days to alarm (-30%)": caught("down_30", 7)[1],
                         "1.5 gradual 30%": caught("gradual_30", 63)[0],
                         "1.7 worst gap minus normal": max(share(g) for g in ("gap_3", "gap_7", "gap_14")) - share("normal")}
        covid = checks[(checks.scenario == "covid") & checks.days_after_change.between(-22, 7)]
        row["1.6 covid sensors by 30/03"] = int(covid.groupby("dataset")[option].any().sum())
        result[option] = row
    return result


def passes(row):
    marks = {}
    for name in ("Glasgow", "I-94"):
        r = row[name]
        marks[name] = {"1.2": r["1.2 normal"] <= .05, "1.3": max(r["1.3 up 10%"], r["1.3 down 10%"]) <= .10,
                       "1.4": min(r["1.4 down 30%"], r["1.4 down 50%"]) >= .90, "1.5": r["1.5 gradual 30%"] >= .90,
                       "1.7": r["1.7 worst gap minus normal"] <= .05}
    marks["1.6"] = row["1.6 covid sensors by 30/03"] == 3
    return marks


def main():
    if "--score-only" not in sys.argv or not CHECKS.exists():
        build()
    checks = decide(pd.read_csv(CHECKS))
    result = score(checks)
    thresholds = checks.drop_duplicates(["dataset", "train_end"]).groupby("dataset").threshold_b.describe()
    RESULT.write_text(json.dumps({"options": result, "passes": {o: passes(r) for o, r in result.items()},
                                  "threshold_b": thresholds.round(3).to_dict(orient="index")},
                                 indent=2, ensure_ascii=False, default=bool), encoding="utf-8")
    for option, row in result.items():
        print(option, json.dumps(row, ensure_ascii=False))
    print(thresholds.round(2))


if __name__ == "__main__":
    main()
