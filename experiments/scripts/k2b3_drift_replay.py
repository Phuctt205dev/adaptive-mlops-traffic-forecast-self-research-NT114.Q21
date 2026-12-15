"""K2 block 3, questions 1.2-1.7: replay the deployed drift decision day by day on past data.

The live daily check (backend/app/services/drift_monitoring.py::_check_region) looks at the
7 days ending *now*, so on the real-data regions (data ends 2018/2023) it always skips. This
replays the same rule with "now" set to each past day:
  reference = dataset rows in [train_end - 30 d, train_end)
  current   = rows after train_end in (now - 7 d, now]
  skipped   when either window has fewer than MIN_ROWS rows (168 before 15/12/2026: any missing
            hour skipped the week; 151 = 90% after the K2 fix). Usage: k2b3_drift_replay.py [MIN_ROWS]
  drift     = src.feature_drift.calculate_traffic_drift(...)["drift"] with the deployed threshold.
Scenarios change only the rows after the change day C = train_end + 14 d (the reference stays real).
Checks run every day at 00:00 from train_end + 7 d to train_end + 84 d.

Criteria, fixed before running:
  1.2 normal: alarms on <= 5% of checks.          1.3 +-10% change: alarms on <= 10% of checks after C.
  1.4 sudden -30%/-50%: >= 90% of models alarm within 7 days of C.
  1.5 gradual -30% over 8 weeks: >= 90% alarm by C + 63 d.
  1.6 COVID: every Glasgow sensor model trained to 2020-03-01 alarms by 2020-03-30 (lockdown 2020-03-23 + 7 d).
  1.7 3/7/14 days without data from C: alarm share not above normal + 5 points; report skipped days.
Nothing touches the database, object storage or the cluster.
"""
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "feature_drift.py").is_file())
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.app.core.config import get_settings  # noqa: E402
from src.feature_drift import calculate_traffic_drift  # noqa: E402

S = get_settings()
MIN_ROWS = int(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else S.drift_min_window_rows
OUT = ROOT / "experiments" / "outputs" / "k2b3"
DATA = {
    "glasgow_GD0801": "data/real/glasgow/TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv",
    "glasgow_GD1351_R": "data/real/glasgow/TrafficVolumeData_Glasgow_GD1351_R_2019_2023.csv",
    "glasgow_GD1501_A": "data/real/glasgow/TrafficVolumeData_Glasgow_GD1501_A_2019_2023.csv",
    "i94": "data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv",
}
STABLE = {  # train_end points every 14 days inside calm periods (as in E3)
    "glasgow_GD0801": pd.date_range("2022-11-01", "2023-06-15", freq="14D"),
    "i94": pd.date_range("2016-01-15", "2017-12-15", freq="14D"),
}
SCENARIOS = {
    "normal": ("1.2", lambda d: 1.0),
    "up_10": ("1.3", lambda d: 1.1), "down_10": ("1.3", lambda d: 0.9),
    "down_30": ("1.4", lambda d: 0.7), "down_50": ("1.4", lambda d: 0.5),
    "gradual_30": ("1.5", lambda d: 1.0 - 0.3 * min(d, 56) / 56),
    "gap_3": ("1.7", 3), "gap_7": ("1.7", 7), "gap_14": ("1.7", 14),
}
CHANGE_AFTER, FIRST_CHECK, LAST_CHECK = 14, 7, 84


def load(name):
    frame = pd.read_csv(ROOT / DATA[name])
    frame["date_time"] = pd.to_datetime(frame["date_time"], errors="raise")
    return frame.sort_values("date_time").reset_index(drop=True)


def check(frame, train_end, now):
    """Same windows and skips as _check_region (production = rows at or after train_end)."""
    production = frame[frame["date_time"] >= train_end]
    if production.empty or now < production["date_time"].min() or now > production["date_time"].max():
        return "skipped_outside", None
    reference = frame[(frame["date_time"] >= train_end - pd.Timedelta(days=S.drift_reference_days))
                      & (frame["date_time"] < train_end)]
    current = production[(production["date_time"] > now - pd.Timedelta(days=S.drift_window_days))
                         & (production["date_time"] <= now)]
    if len(reference) < MIN_ROWS or len(current) < MIN_ROWS:
        return "skipped_rows", None
    result = calculate_traffic_drift(reference, current, threshold=S.drift_traffic_psi_threshold)
    return ("drift" if result["drift"] else "stable"), result["value"]


def apply(frame, change, scenario):
    question, how = SCENARIOS[scenario]
    out = frame.copy()
    after = out["date_time"] >= change
    if question == "1.7":
        return out[~(after & (out["date_time"] < change + pd.Timedelta(days=how)))]
    days = ((out.loc[after, "date_time"] - change) / pd.Timedelta(days=1)).to_numpy()
    factor = np.array([how(d) for d in days])
    out.loc[after, "traffic_volume"] = np.round(out.loc[after, "traffic_volume"].to_numpy() * factor).astype(int)
    return out


def run_point(frame, dataset, train_end, scenario):
    change = train_end + pd.Timedelta(days=CHANGE_AFTER)
    data = apply(frame, change, scenario)
    rows = []
    for day in range(FIRST_CHECK, LAST_CHECK + 1):
        now = train_end + pd.Timedelta(days=day)
        status, psi = check(data, train_end, now)
        rows.append({"dataset": dataset, "scenario": scenario, "train_end": train_end.date(), "check": now.date(),
                     "days_after_change": (now - change).days, "status": status, "psi": psi})
    return rows


def covid():
    rows = []
    for dataset in ("glasgow_GD0801", "glasgow_GD1351_R", "glasgow_GD1501_A"):
        frame = load(dataset)
        train_end = pd.Timestamp("2020-03-01")
        for now in pd.date_range("2020-03-08", "2020-05-31", freq="D"):
            status, psi = check(frame, train_end, now)
            rows.append({"dataset": dataset, "scenario": "covid", "train_end": train_end.date(), "check": now.date(),
                         "days_after_change": (now - pd.Timestamp("2020-03-23")).days, "status": status, "psi": psi})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, points in STABLE.items():
        frame = load(dataset)
        for scenario in SCENARIOS:
            for train_end in points:
                rows += run_point(frame, dataset, train_end, scenario)
        print(dataset, "done", len(rows), flush=True)
    rows += covid()
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"drift_replay_checks_{MIN_ROWS}.csv", index=False, lineterminator="\n")
    print("wrote", len(table), "checks", flush=True)


if __name__ == "__main__":
    main()
