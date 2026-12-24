"""Short, read-only replay reports for the active model. Never fit a model here."""

import copy
import json
import math
import threading
import time
from collections import OrderedDict
from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from backend.app.core.errors import ApplicationError
from backend.app.db.models import ModelVersion, Region
from backend.app.services import predictions
from src.day_ahead_features import NotEnoughHistoryError
from src.inference import MissingFeatureError
from src.model_variants import DAY_AHEAD_FAMILIES
from src.time_series_inference import InsufficientHistoryError


MAX_HOURS = 336
RECENT_HOURS = (24, 168, 336)
CACHE_SECONDS = 60
# A "low traffic" hour has fewer than a quarter of the window's mean actual target
# (traffic: vehicles); its percent error looks large even when the absolute error is small.
LOW_TRAFFIC_SHARE = 0.25
BASELINE_LAG_HOURS = 168  # Naive comparison: the same wall-clock hour one week earlier.
ONE_STEP_REPLAY = "post_training_one_step_replay_with_dataset_inputs"
DAY_AHEAD_REPLAY = "post_training_day_ahead_replay"  # every day from its own 00:00 (E10)
_reports = OrderedDict()
_evaluation_lock = threading.Lock()


def _acquire_serving(serving_runtime):
    """Take the serving runtime exclusively without waiting; returns its release or None.

    The deployed runtime exposes an inference gate (predictions share it, a report takes
    it alone); older runtimes exposed a plain lock.
    """
    if serving_runtime is None:
        return lambda: None
    if hasattr(serving_runtime, "try_exclusive"):
        return serving_runtime.release_exclusive if serving_runtime.try_exclusive() else None
    lock = serving_runtime.lock
    return lock.release if lock.acquire(blocking=False) else None


def _local_time(value, timezone):
    """Naive CSV times are region wall times; aware times represent instants."""
    result = pd.Timestamp(value)
    if pd.isna(result):
        raise ValueError("Missing timestamp")
    if result.tzinfo is not None:
        result = result.tz_convert(timezone).tz_localize(None)
    return result


def _flag(value):
    if value is None or pd.isna(value):
        return None
    return {"true": True, "false": False, "1": True, "0": False,
            "1.0": True, "0.0": False}.get(str(value).strip().lower())


def label_source(row):
    """A filled target is never an observation. Missing audit means unknown."""
    raw_observed = row.get("target_observed")
    raw_imputed = row.get("target_is_imputed")
    observed = _flag(raw_observed)
    imputed = _flag(raw_imputed)
    if observed is False or imputed is True:
        return "synthetic"
    for raw, parsed in ((raw_observed, observed), (raw_imputed, imputed)):
        if raw is not None and not pd.isna(raw) and parsed is None:
            return "unknown"
    if observed is True:
        return "observed"
    return "unknown"


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _predict_points(model_version, training_run, dataset, rows, problem=None):
    """Use serving preprocessing for each supported family, with one model load."""
    if rows.empty:
        return {}
    problem = problem or predictions.run_problem(training_run, dataset)
    target = problem.target_column
    family = (training_run.configuration_json or {}).get("model_family")
    # Audit columns must not be model inputs or affect preprocess.dropna().
    snapshots = rows[problem.required_columns].drop(columns=target).to_dict("records")
    for snapshot in snapshots:
        snapshot["date_time"] = pd.Timestamp(snapshot["date_time"]).isoformat()

    if family == "neural_sequence":
        return predictions._predict_neural_sequence_batch(
            model_version, training_run, dataset, snapshots,
        )

    if family in DAY_AHEAD_FAMILIES:
        # Each day as it would have been forecast at its own 00:00.
        model = predictions.load_day_ahead_model(model_version, training_run)
        times = pd.DatetimeIndex(rows["date_time"])
        try:
            values = predictions.day_ahead_history(dataset, problem).replay(model, times)["forecast"]
        except NotEnoughHistoryError as error:
            raise ApplicationError("prediction_history_insufficient", str(error), 409) from None
        return {when.to_pydatetime(): float(values[when.floor("h")]) for when in times}
    if family not in {None, "legacy_sklearn", "tree_autoregressive"}:
        raise ApplicationError("quality_model_unsupported", "This model family does not support replay.", 409)
    model = predictions._load_model(model_version)
    if family == "tree_autoregressive":
        # Walk history once. A target enters history only AFTER its prediction.
        hourly, audit = predictions._hourly_context(dataset)
        source = hourly.merge(audit[["date_time", "target_observed"]], on="date_time",
                              validate="one_to_one").sort_values("date_time")
        first = pd.Timestamp(rows["date_time"].min())
        last = pd.Timestamp(rows["date_time"].max())
        history = predictions.TargetHistory.from_dataframe(source[source.date_time < first], problem)
        wanted = set(rows["date_time"])
        results = {}
        for row in source[(source.date_time >= first) & (source.date_time <= last)].to_dict("records"):
            when = pd.Timestamp(row["date_time"])
            if when in wanted:
                exogenous = {key: row[key] for key in problem.exogenous_columns}
                try:
                    value, _features = predictions.predict_next_hour(model, when, exogenous, history)
                    results[when.to_pydatetime()] = problem.bound_target(value)
                except InsufficientHistoryError:
                    pass  # Keep a gap until enough past hours exist.
            history.append(when, row[target], row["target_observed"])
        return results

    # Same encoding as serving (every category, aligned to the trained columns), so the
    # result does not depend on which hours the selected window contains.
    try:
        features = pd.concat([predictions.prepare_input(snapshot, model, problem) for snapshot in snapshots],
                             ignore_index=True)
    except MissingFeatureError:
        raise ApplicationError("quality_features_missing", "Some replay rows have incomplete model inputs.", 409) from None
    if len(features) != len(snapshots):
        raise ApplicationError("quality_features_missing", "Some replay rows have incomplete model inputs.", 409)
    values = np.asarray(model.predict(features)).reshape(-1)
    if len(values) != len(rows):
        raise ApplicationError("quality_prediction_mismatch", "Model returned an unexpected number of predictions.", 409)
    return {pd.Timestamp(when).to_pydatetime(): problem.bound_target(value)
            for when, value in zip(rows["date_time"], values)}


def _replay_basis(training_run):
    """What a replayed forecast is made from. Errors of two models compare fairly when it is the same."""
    family = (training_run.configuration_json or {}).get("model_family")
    if family in DAY_AHEAD_FAMILIES:
        return "forecasts a whole day at 00:00"
    if family in {"neural_sequence", "tree_autoregressive"}:
        return "forecasts one hour ahead, knowing every hour before it"
    return "reads the recorded weather of the hour it forecasts"


def _mean(values):
    return math.fsum(values) / len(values) if values else None


def _error_share(points, frame, timeline, target=None):
    """Add percent views of the same pairs used by MAE/RMSE. Mutates points.

    WAPE = total |error| / total actual traffic. Per-hour percent is relative
    to that hour's actual value, so it is undefined when actual traffic is 0.
    """
    paired = [point for point in points if point["absolute_error"] is not None]
    actual_total = math.fsum(point["reference"] for point in paired)
    actual_mean = _mean([point["reference"] for point in paired])
    low_below = actual_mean * LOW_TRAFFIC_SHARE if actual_mean is not None else None
    for point in points:
        reference, error = point["reference"], point["absolute_error"]
        point["percent_error"] = error / reference * 100 if error is not None and reference > 0 else None
        point["low_traffic"] = (reference < low_below
                                if reference is not None and low_below is not None else None)

    # Training rows are allowed here: last week's value is known before the forecast hour.
    target = target or predictions.problem_profiles.DEFAULT_PROFILE.target_column
    last_week = dict(zip(frame["date_time"], frame[target]))
    lag = pd.Timedelta(hours=BASELINE_LAG_HOURS)
    model_errors, baseline_errors = [], []
    for when, point in zip(timeline, points):
        if point["absolute_error"] is None:
            continue
        past = _number(last_week.get(when - lag))
        if past is None or past < 0:
            continue
        model_errors.append(point["absolute_error"])
        baseline_errors.append(abs(point["reference"] - past))
    baseline_mae, model_mae = _mean(baseline_errors), _mean(model_errors)
    return {
        "wape_percent": math.fsum(point["absolute_error"] for point in paired) / actual_total * 100
                        if actual_total > 0 else None,
        "actual_mean": actual_mean,
        "low_traffic_below": low_below,
        "baseline": {
            "method": "same_hour_last_week", "lag_hours": BASELINE_LAG_HOURS,
            "paired_points": len(baseline_errors), "mae": baseline_mae, "model_mae": model_mae,
            # Negative means the model has a smaller error than last week's value.
            "relative_change_percent": (model_mae - baseline_mae) / baseline_mae * 100
                                       if baseline_mae else None,
        },
    }


def _recent_start(timezone, now, hours):
    return _local_time(now, timezone).floor("h") - pd.Timedelta(hours=hours)


def _build_report(region, model, training, dataset, frame, mode, start_at, hours,
                  *, window="replay", now=None):
    now = now if now is not None else datetime.now(UTC)
    problem = predictions.run_problem(training, dataset)
    target = problem.target_column
    try:
        timezone = ZoneInfo(region.timezone)
        training_end = _local_time((training.configuration_json or {})["train_end_date"], timezone)
        frame = frame.copy()
        frame["date_time"] = frame["date_time"].map(lambda value: _local_time(value, timezone))
    except (KeyError, ValueError, TypeError, ZoneInfoNotFoundError) as error:
        raise ApplicationError("quality_timeline_invalid", "Dataset timezone or training boundary is invalid.", 409) from error
    if frame["date_time"].duplicated().any():
        raise ApplicationError("quality_duplicate_times", "Dataset contains ambiguous or duplicate local hours.", 409)
    production = frame[frame.date_time >= training_end].sort_values("date_time")
    if production.empty and window == "replay":
        raise ApplicationError("quality_no_holdout", "No dataset rows exist after the training boundary.", 409)
    try:
        if window == "recent":
            window_end = _local_time(now, timezone).floor("h")
            selected_start = _recent_start(timezone, now, hours)
            start = min(window_end, max(selected_start, training_end.ceil("h")))
        else:
            start = _local_time(start_at, timezone) if start_at else production.date_time.min()
    except (ValueError, TypeError) as error:
        raise ApplicationError("quality_start_invalid", "Replay start time is invalid.", 422) from error
    if start != start.floor("h"):
        raise ApplicationError("quality_start_invalid", "Select a whole hour for replay.", 422)
    if window == "replay" and (start < training_end or start < production.date_time.min() or start > production.date_time.max()):
        raise ApplicationError("quality_outside_window", "Select a time inside the available post-training window.", 409)

    if window == "recent":
        timeline = (pd.date_range(start, window_end, freq="h", inclusive="left")
                    if start < window_end else pd.DatetimeIndex([]))
    else:
        timeline = pd.date_range(start, periods=hours, freq="h")
        window_end = timeline[-1] + pd.Timedelta(hours=1)
    rows = production[production.date_time.isin(timeline)].copy()
    if not set(problem.required_columns).issubset(rows.columns):
        raise ApplicationError("quality_schema_invalid", "Dataset is missing replay input columns.", 409)
    try:
        predicted = _predict_points(model, training, dataset, rows, problem=problem)
    except predictions.ApplicationError as error:
        if error.code != "prediction_history_insufficient":
            raise
        predicted = {}
    by_time = {pd.Timestamp(row["date_time"]): row for row in rows.to_dict("records")}
    points = []
    counts = {"observed": 0, "synthetic": 0, "unknown": 0}
    for when in timeline:
        row = by_time.get(when)
        source = label_source(row) if row is not None else "missing"
        if row is not None:
            counts[source] += 1
        reference = _number(row.get(target)) if row is not None else None
        if reference is not None and reference < 0:
            reference = None
        if mode == "observed" and source != "observed":
            reference = None
        value = _number(predicted.get(when.to_pydatetime())) if row is not None else None
        error = _number(abs(reference - value)) if reference is not None and value is not None else None
        points.append({"forecast_for": when.to_pydatetime(), "reference": reference,
                       "prediction": value, "absolute_error": error, "label_source": source})

    errors = [point["absolute_error"] for point in points if point["absolute_error"] is not None]
    error_share = _error_share(points, frame, timeline, target)
    warnings =["Predictions are recalculated with the active model and historical dataset inputs."]
    day_ahead = (training.configuration_json or {}).get("model_family") in DAY_AHEAD_FAMILIES
    if day_ahead:
        warnings.append("Each day is forecast from 00:00 of that day, with the data recorded before it.")
    if mode == "reference":
        warnings.append(f"MAE/RMSE compare predictions with {target} in the dataset at the same hour.")
    if mode == "observed" and counts["unknown"]:
        warnings.append("Some rows have no label provenance. They are excluded from observed-label metrics.")
    if window == "recent":
        warnings.append("The selected recent window uses completed hours and starts no earlier than the model's training boundary.")
    if not errors:
        warnings.append("No eligible prediction/reference pairs exist in this window. Quality metrics are unavailable.")
    if any(point["prediction"] is None for point in points):
        warnings.append("Some hours have no prediction (missing rows or insufficient model history). They are excluded from metrics.")

    def as_iso(value):
        # Preserve dataset wall time and its region offset, independent of browser timezone.
        try:
            localized = pd.Timestamp(value).tz_localize(timezone, ambiguous='NaT', nonexistent='NaT')
            if pd.isna(localized):
                raise ValueError('CSV wall time has no unique timezone offset')
            return localized.isoformat()
        except ValueError as error:
            raise ApplicationError("quality_timeline_invalid", "Replay includes an ambiguous or nonexistent local hour.", 409) from error

    for point in points:
        point["forecast_for"] = as_iso(point["forecast_for"])
    return {
        "region_id": region.id, "active_model_version_id": model.id,
        "model_version": model.version, "model_variant": model.variant,
        "dataset_id": dataset.id, "dataset_filename": dataset.original_filename,
        "timezone": region.timezone, "mode": mode, "window": window,
        # Stored value kept for every problem: it means "the dataset's own target column".
        "reference_source": "dataset_traffic_volume" if mode == "reference" else "declared_observations",
        "problem": predictions.problem_display(problem),
        "evaluation_policy": DAY_AHEAD_REPLAY if day_ahead else ONE_STEP_REPLAY,
        "generated_at": pd.Timestamp(now).isoformat(),
        "server_time": pd.Timestamp(now).isoformat(),
        "next_refresh_at": as_iso(_local_time(now, timezone).floor("h") + pd.Timedelta(hours=1)),
        "selected_hours": hours,
        "start_at": as_iso(start), "end_at": as_iso(timeline[-1]) if len(timeline) else None,
        "window_end_at": as_iso(window_end),
        "available_start_at": as_iso(production.date_time.min()) if not production.empty else None,
        "available_end_at": as_iso(production.date_time.max()) if not production.empty else None,
        "training_end_at": as_iso(training_end),
        "metrics": {"mae": math.fsum(error / len(errors) for error in errors) if errors else None,
                    "rmse": math.hypot(*(error / math.sqrt(len(errors)) for error in errors)) if errors else None,
                    **error_share},
        "coverage": {"requested_points": len(timeline), "dataset_points": len(rows),
                     "predicted_points": sum(point["prediction"] is not None for point in points),
                     "paired_points": len(errors), "observed_labels": counts["observed"],
                     "synthetic_labels": counts["synthetic"], "unknown_labels": counts["unknown"]},
        "warnings": warnings, "points": points,
    }


def get_model_quality(db, region_id, *, mode="reference", start_at=None, hours=168,
                      window="recent", expected_model_id=None, serving_runtime=None):
    if window not in {"recent", "replay"} or mode not in {"reference", "observed"} or not 1 <= hours <= MAX_HOURS:
        raise ApplicationError("quality_request_invalid", "Select a valid mode and between 1 and 336 hours.", 422)
    if window == "recent" and (mode != "reference" or start_at is not None or hours not in RECENT_HOURS):
        raise ApplicationError("quality_request_invalid", "Recent quality supports 24 hours, 7 days or 14 days with the dataset's own values.", 422)
    region = db.get(Region, region_id)
    if region is None or not region.is_active:
        raise ApplicationError("region_not_found", "Region was not found.", 404)
    model = db.get(ModelVersion, region.active_model_version_id) if region.active_model_version_id else None
    if model is None:
        raise ApplicationError("active_model_not_configured", "Region does not have an active model version.", 409)
    if expected_model_id is not None and model.id != expected_model_id:
        raise ApplicationError("quality_active_model_changed", "Active model changed. Refresh the region before evaluating.", 409)
    training, dataset = predictions._active_training_context(db, model)
    now = datetime.now(UTC)
    try:
        window_key = str(_recent_start(ZoneInfo(region.timezone), now, hours)) if window == "recent" else str(start_at)
    except (ValueError, TypeError, ZoneInfoNotFoundError) as error:
        raise ApplicationError("quality_timeline_invalid", "Region timezone is invalid.", 409) from error
    key = (str(region.id), str(model.id), model.artifact_uri, str(dataset.id), dataset.sha256,
           region.timezone, json.dumps(training.configuration_json or {}, sort_keys=True),
           mode, window, window_key, hours)

    # Reject competing reports instead of building an unbounded evaluation queue.
    if not _evaluation_lock.acquire(blocking=False):
        raise ApplicationError("quality_busy", "A quality report is already being calculated. Try again shortly.", 503)
    release = None
    try:
        cached = _reports.get(key)
        if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
            result = copy.deepcopy(cached[1])
            result["server_time"] = datetime.now(UTC).isoformat()
            return result
        # The deployed runtime: no report while predictions run, no prediction while it runs.
        release = _acquire_serving(serving_runtime)
        if release is None:
            raise ApplicationError("quality_busy", "Prediction service is busy. Try the quality report again shortly.", 503)
        report = _build_report(region, model, training, dataset,
                               predictions._download_dataset_frame(dataset), mode, start_at, hours,
                               window=window, now=now)
        _reports[key] = (time.monotonic(), copy.deepcopy(report))
        _reports.move_to_end(key)
        while len(_reports) > 4:
            _reports.popitem(last=False)
        report["server_time"] = datetime.now(UTC).isoformat()
        return report
    finally:
        if release is not None:
            release()
        _evaluation_lock.release()


def window_errors(db, region_id, starts, *, hours, expected_model_id, serving_runtime=None):
    """Mean absolute error of the active model in each window [start, start + hours).

    Read-only, used by the drift check. One lock covers all windows. Returns
    [{"mae": float | None, "hours": hours with both a prediction and an actual value}].
    """
    region = db.get(Region, region_id)
    model = db.get(ModelVersion, region.active_model_version_id) if region and region.active_model_version_id else None
    if model is None or model.id != expected_model_id:
        raise ApplicationError("quality_active_model_changed", "Active model changed. Refresh the region before evaluating.", 409)
    training, dataset = predictions._active_training_context(db, model)
    problem = predictions.run_problem(training, dataset)
    if not _evaluation_lock.acquire(blocking=False):
        raise ApplicationError("quality_busy", "A quality report is already being calculated. Try again shortly.", 503)
    release = None
    try:
        release = _acquire_serving(serving_runtime)
        if release is None:
            raise ApplicationError("quality_busy", "Prediction service is busy. Try again shortly.", 503)
        frame = predictions._download_dataset_frame(dataset)
        timezone = ZoneInfo(region.timezone)
        times = frame["date_time"].map(lambda value: _local_time(value, timezone))
        results = []
        for start in starts:
            start = _local_time(start, timezone)
            inside = (times >= start) & (times < start + pd.Timedelta(hours=hours))
            rows = frame[inside].assign(date_time=times[inside]).sort_values("date_time")
            if rows["date_time"].duplicated().any():
                raise ApplicationError("quality_duplicate_times", "Dataset contains ambiguous or duplicate local hours.", 409)
            predicted = _predict_points(model, training, dataset, rows, problem=problem) if len(rows) else {}
            errors = []
            for when, actual in zip(rows["date_time"], rows[problem.target_column]):
                actual, value = _number(actual), _number(predicted.get(pd.Timestamp(when).to_pydatetime()))
                if actual is not None and actual >= 0 and value is not None:
                    errors.append(abs(actual - value))
            results.append({"mae": _mean(errors), "hours": len(errors)})
        return results
    finally:
        if release is not None:
            release()
        _evaluation_lock.release()


COMPARE_HOURS = 168  # One week keeps the shared prediction lock short.
SAME_WITHIN_PERCENT = 0.5  # Matches frontend/src/modelQualityText.js.


def _comparison(status, message, candidate, active=None, **values):
    result = {"status": status, "message": message,
              "candidate_model_version_id": candidate.id, "candidate_version": candidate.version,
              "active_model_version_id": active.id if active else None,
              "active_version": active.version if active else None,
              "start_at": None, "end_at": None, "paired_points": 0, "candidate_mae": None,
              "active_mae": None, "change_percent": None, "verdict": None,
              "candidate_vs_last_week_percent": None, "note": None}
    result.update(values)
    return result


def compare_with_active(db, model_version_id, *, serving_runtime=None):
    """Score a model and the serving model on the same week, after both training windows.

    Read-only. Used before Activate so a worse model is not switched on by accident.
    """
    candidate = db.get(ModelVersion, model_version_id)
    if candidate is None:
        raise ApplicationError("model_version_not_found", "Model version was not found.", 404)
    region = db.get(Region, candidate.region_id)
    if region is None:
        raise ApplicationError("region_not_found", "Region was not found.", 404)
    active = db.get(ModelVersion, region.active_model_version_id) if region.active_model_version_id else None
    if active is None:
        return _comparison("no_active_model", "No model is serving this region yet.", candidate)
    if active.id == candidate.id:
        return _comparison("already_active", "This model is already serving the region.", candidate, active)
    candidate_training, candidate_dataset = predictions._active_training_context(db, candidate)
    active_training, active_dataset = predictions._active_training_context(db, active)
    if candidate_dataset.sha256 != active_dataset.sha256:
        return _comparison("different_data", "The two models were trained on different dataset files, "
                           "so they cannot be scored on the same hours.", candidate, active)

    if not _evaluation_lock.acquire(blocking=False):
        raise ApplicationError("quality_busy", "A quality report is already being calculated. Try again shortly.", 503)
    release = None
    try:
        release = _acquire_serving(serving_runtime)
        if release is None:
            raise ApplicationError("quality_busy", "Prediction service is busy. Try the comparison again shortly.", 503)
        frame = predictions._download_dataset_frame(candidate_dataset)
        try:
            timezone = ZoneInfo(region.timezone)
            boundary = max(_local_time(training.configuration_json["train_end_date"], timezone)
                           for training in (candidate_training, active_training))
            times = frame["date_time"].map(lambda value: _local_time(value, timezone))
        except (KeyError, TypeError, ValueError, ZoneInfoNotFoundError) as error:
            raise ApplicationError("quality_timeline_invalid", "Dataset timezone or training boundary is invalid.", 409) from error
        after = times[times >= boundary]
        if after.empty:
            return _comparison("no_shared_hours", "The dataset has no hours after both models' training "
                               "windows, so they cannot be compared.", candidate, active)
        start = after.min().ceil("h")
        reports = {}
        for name, model, training in (("candidate", candidate, candidate_training),
                                      ("active", active, active_training)):
            reports[name] = _build_report(region, model, training, candidate_dataset, frame, "reference",
                                          start, COMPARE_HOURS, window="replay")
    finally:
        if release is not None:
            release()
        _evaluation_lock.release()

    pairs = [(new["absolute_error"], old["absolute_error"])
             for new, old in zip(reports["candidate"]["points"], reports["active"]["points"])
             if new["absolute_error"] is not None and old["absolute_error"] is not None]
    window = {"start_at": reports["candidate"]["start_at"], "end_at": reports["candidate"]["end_at"]}
    if not pairs:
        return _comparison("no_shared_hours", "Neither model has a prediction for the same hours in "
                           "the week after both training windows.", candidate, active, **window)
    new_mae = _mean([pair[0] for pair in pairs])
    old_mae = _mean([pair[1] for pair in pairs])
    change = (new_mae - old_mae) / old_mae * 100 if old_mae else None
    if change is None:
        verdict = "same" if new_mae == old_mae else "worse"
    else:
        verdict = "same" if abs(change) <= SAME_WITHIN_PERCENT else "better" if change < 0 else "worse"
    words = {"better": "smaller", "worse": "larger", "same": "about the same"}[verdict]
    unit = predictions.run_problem(candidate_training, candidate_dataset).unit_short
    message = (f"On {len(pairs)} shared hours, {candidate.version} has a {words} average error "
               f"than {active.version} ({new_mae:.1f} vs {old_mae:.1f} {unit}).")
    if verdict == "same":
        message = (f"On {len(pairs)} shared hours, {candidate.version} and {active.version} have about "
                   f"the same average error ({new_mae:.1f} vs {old_mae:.1f} {unit}).")
    if verdict == "worse":
        message += " The new model is worse on these hours."
    baseline = (reports["candidate"]["metrics"].get("baseline") or {}).get("relative_change_percent")
    new_basis, old_basis = _replay_basis(candidate_training), _replay_basis(active_training)
    note = None if new_basis == old_basis else (
        f"The two errors do not measure the same task: {candidate.version} {new_basis}, "
        f"{active.version} {old_basis}.")
    return _comparison("compared", message, candidate, active, **window, paired_points=len(pairs),
                       candidate_mae=new_mae, active_mae=old_mae, change_percent=change, verdict=verdict,
                       candidate_vs_last_week_percent=baseline, note=note)
