"""Dataset quality rules approved 13/12/2026 (experiment E5, step 5.5).

U2: a dataset needs at least 90 days of distinct hours (60 days of training plus
    30 days after it). A share of missing hours alone is never a reason to refuse,
    because models learn and are scored on real hours only (E5 step 5.3).
U3: the check counts duplicates, conflicting targets (traffic counts) and missing hours, and warns
    when more than 20% of hours are missing or a gap is longer than 7 days.
U1: duplicate hours are merged with the system's own rule
    (src.time_series_preprocess.aggregate_duplicate_hours) when the file is saved.
T1/T2: a manual training window needs 60 days of real hours inside it and 30
    days of data after it; automatic retraining chooses its own window.
"""
from io import StringIO

import numpy as np
import pandas as pd

from backend.app.core.errors import ApplicationError
from src.problem_profiles import DEFAULT_PROFILE
from src.time_series_preprocess import (
    TIME_COLUMN,
    aggregate_duplicate_hours,
)


MIN_DATASET_DAYS = 90
MIN_TRAINING_DAYS = 60
MIN_DAYS_AFTER_TRAINING = 30
MISSING_WARNING_PERCENT = 20.0
LONG_GAP_WARNING_HOURS = 7 * 24
STORED_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def hourly_profile(frame: pd.DataFrame, timestamps: pd.Series, problem=None) -> dict:
    """Count duplicates and missing hours without changing anything (well under a second)."""
    target = (problem or DEFAULT_PROFILE).target_column
    duplicated_rows = timestamps.duplicated(keep=False)
    duplicate_groups = timestamps[duplicated_rows]
    conflicts = 0
    if not duplicate_groups.empty and target in frame:
        conflicts = int((frame.loc[duplicated_rows, target]
                         .groupby(duplicate_groups).nunique() > 1).sum())

    hours = pd.DatetimeIndex(timestamps.drop_duplicates().sort_values())
    if hours.empty:  # a header without rows: the length rule refuses it
        return {"observed_hours": 0, "expected_hours": 0, "missing_hours": 0, "missing_percent": 0.0,
                "gap_count": 0, "longest_gap_hours": 0, "longest_gap_start": None, "duplicate_extra_rows": 0,
                "duplicate_hour_groups": 0, "duplicate_hours_with_target_conflict": 0}
    expected = len(pd.date_range(hours[0], hours[-1], freq="h"))
    # Whole hours between neighbouring rows (pandas 3 may store seconds, micro- or nanoseconds).
    steps = (np.diff(hours.values) / np.timedelta64(1, "h")).astype(np.int64)
    gap_lengths = steps[steps > 1] - 1
    gap_starts = hours[:-1][steps > 1] + pd.Timedelta(hours=1)
    longest = int(gap_lengths.max()) if len(gap_lengths) else 0
    missing = int(gap_lengths.sum()) if len(gap_lengths) else 0
    return {
        "observed_hours": len(hours),
        "expected_hours": expected,
        "missing_hours": missing,
        "missing_percent": round(missing / expected * 100, 2) if expected else 0.0,
        "gap_count": int(len(gap_lengths)),
        "longest_gap_hours": longest,
        "longest_gap_start": str(gap_starts[int(np.argmax(gap_lengths))]) if longest else None,
        "duplicate_extra_rows": int(timestamps.duplicated().sum()),
        "duplicate_hour_groups": int(duplicate_groups.nunique()),
        "duplicate_hours_with_target_conflict": conflicts,
    }


def profile_warnings(profile: dict, problem=None) -> list[dict]:
    problem = problem or DEFAULT_PROFILE
    warnings = []
    if profile["duplicate_extra_rows"]:
        warnings.append({"code": "duplicate_hours_merged", "message": (
            f"{profile['duplicate_extra_rows']:,} repeated rows in {profile['duplicate_hour_groups']:,} hours "
            "will be merged into one row per hour when the dataset is saved.")})
    if profile["duplicate_hours_with_target_conflict"]:
        # The code keeps its traffic name for every problem; the website reads the code.
        warnings.append({"code": "duplicate_traffic_conflict", "message": (
            f"{profile['duplicate_hours_with_target_conflict']:,} repeated hours have different "
            f"{problem.target_label.lower()} values; their average is kept.")})
    if profile["missing_percent"] > MISSING_WARNING_PERCENT:
        warnings.append({"code": "many_missing_hours", "message": (
            f"{profile['missing_percent']:.1f}% of hours are missing. Models learn only from real hours, "
            "so results describe fewer hours than the date range suggests.")})
    if profile["longest_gap_hours"] > LONG_GAP_WARNING_HOURS:
        warnings.append({"code": "long_gap", "message": (
            f"The longest gap is {profile['longest_gap_hours'] / 24:.1f} days from {profile['longest_gap_start']}. "
            "Filled values inside long gaps are rough; avoid training windows that are mostly gap.")})
    return warnings


def merge_duplicate_hours(frame: pd.DataFrame, timestamps: pd.Series, problem=None) -> bytes:
    """One row per hour, merged by the system's own rule, written in the source format.

    Repeated hours take the mean of numbers and the most common text value
    (aggregate_duplicate_hours), rounded as the source writes them. Hours that
    appear once keep their values. Only the required columns are kept.
    """
    problem = problem or DEFAULT_PROFILE
    parsed = frame[problem.required_columns].copy()
    parsed[TIME_COLUMN] = timestamps
    repeated = timestamps.duplicated(keep=False)
    single = parsed[~repeated].set_index(TIME_COLUMN)
    groups = aggregate_duplicate_hours(parsed[repeated].sort_values(TIME_COLUMN, kind="stable"), problem)
    groups = groups[single.columns]
    for column, decimals in problem.rounding_rules.items():
        groups[column] = groups[column].round(decimals)
    for column in single.columns:
        whole = groups[column].dropna()
        if pd.api.types.is_integer_dtype(single[column].dtype) and (whole == whole.round()).all():
            groups[column] = groups[column].astype(single[column].dtype)
    merged = pd.concat([single, groups]).sort_index(kind="stable").reset_index()
    merged[TIME_COLUMN] = merged[TIME_COLUMN].dt.strftime(STORED_TIME_FORMAT)
    buffer = StringIO()
    # "None" is how the source files write an ordinary day in is_holiday.
    merged.to_csv(buffer, index=False, na_rep="None", lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def training_window_problem(timestamps: pd.Series, train_start: str, train_end: str):
    """Return (code, message) when a manual window breaks T1/T2, otherwise None.

    The dataset's first and last hours come from the data itself.
    """
    times = pd.to_datetime(timestamps)
    first, last = times.min(), times.max()
    start, end = pd.Timestamp(train_start), pd.Timestamp(train_end)
    dataset_range = f"{first.date()} to {last.date()}"
    if start < first.normalize() or start >= last or end > last:
        return ("training_window_outside_dataset",
                f"The training window must lie inside the dataset, which covers {dataset_range}.")
    latest_end = (last - pd.Timedelta(days=MIN_DAYS_AFTER_TRAINING)).normalize()
    if end > latest_end:
        return ("training_window_no_production", (
            f"Leave at least {MIN_DAYS_AFTER_TRAINING} days of data after training for forecasts and "
            f"monitoring: end the window on {latest_end.date()} or earlier (dataset ends {last.date()})."))
    hours = times[(times >= start) & (times < end)].nunique()
    if hours < MIN_TRAINING_DAYS * 24:
        return ("training_window_too_short", (
            f"The training window needs at least {MIN_TRAINING_DAYS} days of real hours "
            f"({MIN_TRAINING_DAYS * 24:,}); this window has {hours:,} hours of data."))
    return None


def _load_dataset_frame(dataset) -> pd.DataFrame:
    from backend.app.services.drift_monitoring import _download_dataset_frame
    return _download_dataset_frame(dataset)


def require_training_window(dataset, train_start: str, train_end: str, load_frame=None) -> None:
    frame = (load_frame or _load_dataset_frame)(dataset)
    if frame.empty or TIME_COLUMN not in frame:
        raise ApplicationError("dataset_csv_invalid", "The dataset file has no rows to train on.", 422)
    problem = training_window_problem(frame[TIME_COLUMN], train_start, train_end)
    if problem is not None:
        raise ApplicationError(problem[0], problem[1], 422)
