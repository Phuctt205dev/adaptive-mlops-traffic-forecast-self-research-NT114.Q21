"""E9 step 1b: is the replay the same as the deployed check? (E9 design 3.9, step 1)

Calls the real drift_monitoring._check_region (database, dataset download and model lookup replaced by
in-memory objects, automatic retraining off) on ten chosen days of the real datasets and compares status
and PSI with e9_common.psi_at. Must match to 6 decimals.
Output: experiments/outputs/e9/step1_check_system.csv
"""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import pandas as pd

import e9_common as e9
from backend.app.services import drift_monitoring as drift

DAYS = [("GD1351_R", "2020-03-01", d) for d in ("2020-03-08", "2020-03-22", "2020-03-24", "2020-03-30", "2020-05-15")] + \
       [("i94", "2016-07-01", d) for d in ("2016-07-08", "2016-10-12", "2017-01-20")] + \
       [("i94", "2016-01-29", d) for d in ("2016-02-20", "2016-03-25")]   # early 2016: many missing hours


def system_check(dataset, train_end, day):
    frame = e9.raw(dataset)
    source = SimpleNamespace(configuration_json={"train_end_date": str(train_end.date())})
    objects = (SimpleNamespace(id=uuid.uuid4()), source, SimpleNamespace(id=uuid.uuid4()))
    with ExitStack() as stack:
        stack.enter_context(patch.object(drift, "_active_context", return_value=objects))
        stack.enter_context(patch.object(drift, "_download_dataset_frame", return_value=frame))
        stack.enter_context(patch.object(drift, "_production_frame", return_value=frame[frame.date_time >= train_end]))
        stack.enter_context(patch.object(drift, "_create_check", side_effect=lambda db, **kwargs: kwargs))
        result = drift._check_region(None, SimpleNamespace(id=uuid.uuid4()), auto_retrain=False,
                                     current_end_at=day, check_method="manual")
    status = result["status"].value
    value = result["drift_report"]["summary"]["traffic_psi"] if "drift_report" in result else None
    return status, value, result.get("error_message")


def main():
    rows = []
    for dataset, train_end, day in DAYS:
        train_end, day = pd.Timestamp(train_end), pd.Timestamp(day)
        status, value, message = system_check(dataset, train_end, day)
        kind, psi = e9.psi_at(e9.raw(dataset), train_end, day)
        mine = "skipped" if kind != "checked" else "drift_detected" if psi > e9.S.drift_traffic_psi_threshold else "stable"
        rows.append({"dataset": dataset, "train_end": train_end.date(), "day": day.date(), "system_status": status,
                     "system_psi": value, "replay_status": mine, "replay_psi": psi,
                     "same": status == mine and value == psi, "system_message": message})
    table = pd.DataFrame(rows)
    e9.OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(e9.OUT / "step1_check_system.csv", index=False, lineterminator="\n")
    print(table.drop(columns="system_message").to_string())
    print(f"match: {int(table.same.sum())}/{len(table)}; min hours per window: {e9.S.drift_min_window_rows}")


if __name__ == "__main__":
    main()
