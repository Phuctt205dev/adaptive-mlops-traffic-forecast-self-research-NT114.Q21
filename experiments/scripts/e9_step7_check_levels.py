"""E9 step 7: does the deployed three-level check take the same decisions as the experiment?

Runs the real drift_monitoring._check_region day by day for one unchanged model. Drift checks are stored in a
temporary SQLite database, the model is the experiment's LightGBM, and starting a training run is replaced by a
marker. Compares level, reason, days in a row and error growth with e9_common.Watcher on the same days.
Output: outputs/e9/step7_check_levels.csv
"""
from contextlib import ExitStack
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import e9_common as e9
from backend.app.db.models import Base, DriftCheck, Region, User, UserRole
from backend.app.services import drift_monitoring as drift, drift_settings, model_quality

# (dataset, training end, kind of change from day 14 on, last day checked)
CASES = [("GD1351_R", "2020-03-01", "normal", 60), ("GD1351_R", "2022-06-01", "normal", 84),
         ("GD0801", "2022-03-01", "gradual_30", 84), ("GD0801", "2022-03-01", "down_30", 40),
         ("i94", "2017-09-04", "gradual_30", 84), ("i94", "2017-09-04", "down_20", 60)]
NAMES = {"normal": ("normal", None), "warning": ("warning", None), "retrain_big": ("retrain", "large_change"),
         "retrain_long": ("retrain", "repeated_warning"), "retrain_error": ("retrain", "error_growth")}


@event.listens_for(DriftCheck, "before_insert")
def _creation_time(mapper, connection, check):
    """SQLite keeps whole seconds; give each stored check its own time, as PostgreSQL does."""
    _creation_time.count = getattr(_creation_time, "count", 0) + 1
    check.created_at = datetime(2026, 1, 1) + timedelta(minutes=_creation_time.count)


def replay(dataset, train_end, kind, last_day):
    train_end = pd.Timestamp(train_end)
    df, change = e9.features(dataset), train_end + e9.CHANGE_AFTER * e9.DAY
    after = df[(df.date_time >= train_end) & (df.date_time < train_end + (last_day + 1) * e9.DAY)]
    guess, times = e9.predict(e9.fit(df, dataset, train_end, 1.0), after), after.date_time.to_numpy()
    raw = e9.raw(dataset)
    raw = e9.changed(raw[raw.date_time >= train_end - 31 * e9.DAY], change, kind).reset_index(drop=True)
    errors = np.abs(e9.changed(after, change, kind)[e9.TARGET].to_numpy() - guess)
    predicted = {pd.Timestamp(t).to_pydatetime(): float(v) for t, v in zip(times, guess)}

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = Session(engine)
    admin = User(email="admin@example.test", password_hash="unused", role=UserRole.ADMIN)
    region = Region(name=dataset, latitude=1, longitude=1, timezone="UTC")
    db.add_all([admin, region])
    db.commit()
    drift_settings.update_settings(db, region.id, True, admin.id)
    model = SimpleNamespace(id=uuid.uuid4())
    training = SimpleNamespace(configuration_json={"train_end_date": str(train_end.date())})
    data = SimpleNamespace(id=uuid.uuid4(), configuration_json=None, profile_json=None, metadata_json=None)
    fake_db = SimpleNamespace(get=lambda cls, _id: region if cls is Region else model)
    region_id, real_errors = region.id, model_quality.window_errors

    def window_errors(_db, _region_id, starts, **kwargs):
        with patch.object(model_quality.predictions, "_active_training_context", return_value=(training, data)), \
                patch.object(model_quality.predictions, "run_problem", return_value=e9_problem()), \
                patch.object(model_quality.predictions, "_download_dataset_frame", return_value=raw), \
                patch.object(model_quality, "_predict_points", side_effect=lambda m, t, d, rows, problem: {
                    k: predicted[k] for k in (pd.Timestamp(w).to_pydatetime() for w in rows.date_time) if k in predicted}):
            fake_region = SimpleNamespace(id=region_id, timezone="UTC", active_model_version_id=model.id)
            fake_db.get = lambda cls, _id: fake_region if cls is Region else model
            return real_errors(fake_db, region_id, starts, **kwargs)

    watcher, rows = e9.Watcher(1.0, 1.5, 3, .5), []
    with ExitStack() as stack:
        for name, value in (("_active_context", (model, training, data)), ("_download_dataset_frame", raw),
                            ("_production_frame", raw[raw.date_time >= train_end]),
                            ("_trigger_retraining", None), ("_has_recent_retrain", False)):
            stack.enter_context(patch.object(drift, name, return_value=value))
        drift._trigger_retraining.side_effect = lambda *a, **k: SimpleNamespace(id=uuid.uuid4())
        stack.enter_context(patch.object(model_quality, "window_errors", side_effect=window_errors))
        for n in range(e9.FIRST_CHECK, last_day + 1):
            day = train_end + n * e9.DAY
            check = drift._check_region(db, region, auto_retrain=True, current_end_at=day)
            assert check.status.value != "failed", check.error_message
            summary = (check.feature_drift_json or {}).get("summary", {})
            _, psi = e9.psi_at(raw, train_end, day)
            growth = e9.error_growth(times, errors, train_end, day)
            level = watcher.level(psi, growth)
            expected = NAMES.get(level, (None, None))
            measured = (summary.get("error_growth") or {}).get("value")
            same = (summary.get("drift_level"), summary.get("drift_level_reason")) == expected \
                and (level == "skipped" or summary["warning_checks"] == watcher.run) \
                and ("error_growth" not in summary or (measured is None) == (growth is None)
                     and (growth is None or abs(measured - growth) < 1e-4))
            rows.append({"dataset": dataset, "train_end": train_end.date(), "kind": kind, "day": n, "psi": psi,
                         "experiment": level, "system_status": check.status.value, "system_level": summary.get("drift_level"),
                         "system_reason": summary.get("drift_level_reason"), "days_in_a_row": summary.get("warning_checks"),
                         "growth_experiment": growth, "growth_system": measured, "same": same})
    db.close()
    engine.dispose()
    return rows


def e9_problem():
    from src.problem_profiles import DEFAULT_PROFILE
    return DEFAULT_PROFILE


def main():
    rows = [row for case in CASES for row in replay(*case)]
    table = pd.DataFrame(rows)
    table.to_csv(e9.OUT / "step7_check_levels.csv", index=False, lineterminator="\n")
    print(table[~table.same].head(20).to_string())
    print(pd.crosstab([table.dataset, table.kind], table.experiment).to_string())
    print(f"growth compared on {int(table.growth_system.notna().sum())} days")
    print(f"match: {int(table.same.sum())}/{len(table)} days")


if __name__ == "__main__":
    main()
