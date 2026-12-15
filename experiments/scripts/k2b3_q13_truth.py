"""K2 block 3, question 1.3: were the alarms on a slight (+-10%) change unnecessary? Judged with E3's answer.

The replay (k2b3_drift_replay.py, 168 hours) alarmed on 23.4% of I-94 checks after a -10% step, so
question 1.3 ("slight change: no retrain") failed. E3 defines when a retrain is worth it: at decision
day d, a LightGBM trained on the 24 months before d (the system's tree trainer, E3 step 5.2) lowers the
MAE of the next 28 days by >= 15% compared with keeping the model trained at train_end (M0).

For every replay model (train_end) whose -10% / +10% scenario alarmed, d = its first alarm on or after
the change day C. The E3 answer is computed at d on the changed data, and on the unchanged data at the
same d as a control (how much a retrain helps anyway).

Rule, fixed before running: if E3 says "retrain" at >= 50% of these first alarms, the alarms are useful
and question 1.3's expected answer ("no retrain") conflicts with E3; below 50% the system alarms too
easily and 1.3 stays failed.
Usage: python experiments/scripts/k2b3_q13_truth.py [REPLAY_CSV]   (default: drift_replay_checks_168.csv)
Nothing touches the database, object storage or the cluster.
"""
import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "feature_drift.py").is_file())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "scripts"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import k2b3_drift_replay as replay  # noqa: E402
from src.pipeline import train_lightgbm  # noqa: E402
from src.preprocess import preprocess  # noqa: E402

warnings.filterwarnings("ignore")
SEED, GAIN, WINDOW_MONTHS, HORIZON = 42, 0.15, 24, pd.Timedelta(days=28)   # same as E3
DATA_START = {"i94": "2012-10-01", "glasgow_GD0801": "2019-10-01"}
OUT = ROOT / "experiments" / "outputs" / "k2b3"


def features(raw):
    return preprocess(raw.copy()).sort_values("date_time").reset_index(drop=True)


def fit(df, start, end):
    part = df[(df.date_time >= start) & (df.date_time < end)]
    X = part.drop(columns=["traffic_volume", "date_time"])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        model = train_lightgbm(X, part.traffic_volume, SEED)
    return model, list(X.columns)


def mae(model, cols, part):
    X = part.drop(columns=["traffic_volume", "date_time"]).reindex(columns=cols, fill_value=0)
    return float(np.mean(np.abs(part.traffic_volume.to_numpy() - np.asarray(model.predict(X)).reshape(-1))))


def gain_at(df, data_start, train_end, decision, m0):
    nxt = df[(df.date_time >= decision) & (df.date_time < decision + HORIZON)]
    if len(nxt) < 14 * 24:   # E3: skip when the next 28 days miss more than half of the hours
        return None
    fresh = fit(df, max(pd.Timestamp(data_start), decision - pd.DateOffset(months=WINDOW_MONTHS)), decision)
    old_mae, fresh_mae = mae(*m0, nxt), mae(*fresh, nxt)
    return {"old_mae": old_mae, "fresh_mae": fresh_mae, "gain": 1 - fresh_mae / old_mae}


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "drift_replay_checks_168.csv"
    checks = pd.read_csv(OUT / source, parse_dates=["train_end", "check"])
    rows = []
    for dataset in ("i94", "glasgow_GD0801"):
        raw = replay.load(dataset)
        plain = features(raw)
        for scenario in ("down_10", "up_10"):
            alarms = checks[(checks.dataset == dataset) & (checks.scenario == scenario)
                            & (checks.status == "drift") & (checks.days_after_change >= 0)]
            first = alarms.groupby("train_end").check.min()
            for train_end, decision in first.items():
                data_start = DATA_START[dataset]
                m0 = fit(plain, max(pd.Timestamp(data_start), train_end - pd.DateOffset(months=WINDOW_MONTHS)), train_end)
                changed = features(replay.apply(raw, train_end + pd.Timedelta(days=replay.CHANGE_AFTER), scenario))
                result = gain_at(changed, data_start, train_end, decision, m0)
                control = gain_at(plain, data_start, train_end, decision, m0)
                rows.append({"dataset": dataset, "scenario": scenario, "train_end": train_end.date(),
                             "first_alarm": decision.date(),
                             "days_after_change": (decision - train_end).days - replay.CHANGE_AFTER,
                             **({f"changed_{k}": v for k, v in result.items()} if result else {}),
                             **({f"control_{k}": v for k, v in control.items()} if control else {})})
                print(dataset, scenario, train_end.date(), decision.date(),
                      round(result["gain"], 3) if result else None, round(control["gain"], 3) if control else None, flush=True)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT / "q13_truth.csv", index=False, lineterminator="\n")
    summary = {}
    for (dataset, scenario), part in table.groupby(["dataset", "scenario"]):
        scored = part.dropna(subset=["changed_gain"])
        summary[f"{dataset}/{scenario}"] = {
            "first_alarms": int(len(part)), "scored": int(len(scored)),
            "retrain_worth_it": int((scored.changed_gain >= GAIN).sum()),
            "share_worth_it": round(float((scored.changed_gain >= GAIN).mean()), 3) if len(scored) else None,
            "median_gain_changed": round(float(scored.changed_gain.median()), 3) if len(scored) else None,
            "median_gain_control": round(float(scored.control_gain.median()), 3) if len(scored) else None,
        }
    (OUT / "q13_truth.json").write_text(json.dumps({"source": source, "rule_gain": GAIN, "summary": summary},
                                                   indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
