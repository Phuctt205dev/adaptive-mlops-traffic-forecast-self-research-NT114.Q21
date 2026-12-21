"""Score "same hour last week" on a training run's own test hours (E1 proposal 3, K2 question 1.1).

Read-only and best effort: registration keeps working when the dataset cannot be read.
"""
import logging
import math

import pandas as pd

from backend.app.services import predictions
from src.problem_profiles import DEFAULT_PROFILE, TIME_COLUMN

logger = logging.getLogger(__name__)


LAG_HOURS = 168
SAME_WITHIN_PERCENT = 0.5  # Same rule as the Model Quality tab.


def _wall_time(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("missing time")
    return stamp.tz_localize(None) if stamp.tzinfo is not None else stamp


def last_week_on_test(frame, split_policy, model_test_mae, target_column=DEFAULT_PROFILE.target_column):
    """MAE of "same hour last week" on the test hours; None when it cannot be scored."""
    try:
        start = _wall_time(split_policy["final_test_start"])
        end = _wall_time(split_policy["final_test_end"])
        model_mae = float(model_test_mae)
        times = pd.to_datetime(frame[TIME_COLUMN], errors="coerce")
        values = pd.to_numeric(frame[target_column], errors="coerce")
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(model_mae):
        return None
    if getattr(times.dt, "tz", None) is not None:
        times = times.dt.tz_localize(None)
    traffic = pd.Series(values.to_numpy(), index=times)
    traffic = traffic[traffic.index.notna() & traffic.notna() & (traffic >= 0)]
    traffic = traffic[~traffic.index.duplicated(keep="last")]
    test = traffic[(traffic.index >= start) & (traffic.index <= end)]
    past = traffic.reindex(test.index - pd.Timedelta(hours=LAG_HOURS)).to_numpy()
    paired = ~pd.isna(past)
    if not paired.any():
        return None
    baseline_mae = float(abs(test.to_numpy()[paired] - past[paired]).mean())
    change = (model_mae - baseline_mae) / baseline_mae * 100 if baseline_mae > 0 else None
    return {
        "method": "same_hour_last_week", "lag_hours": LAG_HOURS, "paired_points": int(paired.sum()),
        "test_MAE": round(baseline_mae, 4), "model_test_MAE": round(model_mae, 4),
        # Positive means the model has a larger error than simply repeating last week.
        "relative_change_percent": round(change, 2) if change is not None else None,
        "model_worse": change is not None and change > SAME_WITHIN_PERCENT,
    }


def for_registration(dataset, model_info):
    policy = model_info.get("split_policy") or {}
    if not policy.get("final_test_start") or not policy.get("final_test_end") or model_info.get("test_MAE") is None:
        return None
    try:
        return last_week_on_test(predictions._download_dataset_frame(dataset),
                                 model_info.get("split_policy") or {}, model_info.get("test_MAE"),
                                 predictions.dataset_problem(dataset).target_column)
    except Exception as error:  # Never block a finished training run on this note.
        logger.warning("Naive baseline skipped: %s", type(error).__name__)
        return None
