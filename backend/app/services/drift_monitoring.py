from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.models import (
    Dataset,
    DatasetStatus,
    DriftCheck,
    DriftCheckStatus,
    ModelVersion,
    Region,
    TrainingRun,
    TrainingRunStatus,
)
from backend.app.services import airflow_client, dataset_frames, drift_levels, model_registry, drift_settings
from backend.app.services.predictions import _production_frame
from backend.app.services.training_policy import allowed_accelerator
from src import problem_profiles
from src.feature_drift import calculate_feature_drift, calculate_traffic_drift
from src.training_configuration import NEURAL_BATCH_DAYS, NEURAL_EPOCHS


# Every automatic retrain keeps trigger_source="feature_drift" (other services
# recognise drift retrains by it); trigger_reason says why it was started.
DRIFT_TRIGGER_SOURCE = "feature_drift"
REASON_TRAFFIC = "traffic_drift"
REASON_SCHEDULED = "scheduled"
INACTIVE_RUN_STATUSES = {TrainingRunStatus.FAILED, TrainingRunStatus.CANCELLED}

RUNNING_TRAINING_STATUSES = {
    TrainingRunStatus.QUEUED,
    TrainingRunStatus.VALIDATING,
    TrainingRunStatus.PREPROCESSING,
    TrainingRunStatus.TRAINING,
    TrainingRunStatus.EVALUATING,
}


def _download_dataset_frame(dataset: Dataset) -> pd.DataFrame:
    """The dataset sorted by time; the CSV is read once per process (shared cache)."""
    return dataset_frames.dataset_frame_by_time(dataset)


def _current_window_end(current_end_at=None) -> pd.Timestamp:
    timestamp = pd.Timestamp(current_end_at) if current_end_at else pd.Timestamp.now()
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)
    return timestamp.floor("h")


def _active_context(db: Session, region: Region) -> tuple[ModelVersion, TrainingRun, Dataset]:
    if region.active_model_version_id is None:
        raise ValueError("Region does not have an active model.")
    model_version = db.get(ModelVersion, region.active_model_version_id)
    if model_version is None:
        raise ValueError("Active model version was not found.")
    training_run = db.get(TrainingRun, model_version.training_run_id)
    if training_run is None:
        raise ValueError("Training run for active model was not found.")
    dataset = db.get(Dataset, training_run.dataset_id)
    if dataset is None or dataset.status != DatasetStatus.VALID:
        raise ValueError("Active model dataset was not found or is not valid.")
    return model_version, training_run, dataset


def _has_running_training(db: Session, region_id: uuid.UUID) -> bool:
    return bool(
        db.scalar(
            select(TrainingRun.id)
            .where(
                TrainingRun.region_id == region_id,
                TrainingRun.status.in_(RUNNING_TRAINING_STATUSES),
            )
            .limit(1)
        )
    )


def _has_recent_retrain(db: Session, region_id: uuid.UUID, cooldown_hours: int) -> bool:
    if cooldown_hours <= 0:
        return False
    cutoff = datetime.now(UTC) - timedelta(hours=cooldown_hours)
    return bool(
        db.scalar(
            select(DriftCheck.id)
            .where(
                DriftCheck.region_id == region_id,
                DriftCheck.triggered_training_run_id.is_not(None),
                DriftCheck.created_at >= cutoff,
            )
            .limit(1)
        )
    )


def _recent_drift_retrains(db: Session, region_id: uuid.UUID, days: int) -> list[TrainingRun]:
    """Drift-started runs of the region in the last `days`, ignoring failed or cancelled ones.

    Training runs are used instead of drift checks because only the latest ten
    checks per region are kept.
    """
    cutoff = datetime.now(UTC) - timedelta(days=days)
    runs = db.scalars(
        select(TrainingRun).where(TrainingRun.region_id == region_id, TrainingRun.created_at >= cutoff)
    )
    return [run for run in runs
            if (run.configuration_json or {}).get("trigger_source") == DRIFT_TRIGGER_SOURCE
            and run.status not in INACTIVE_RUN_STATUSES]


def _warning_checks(db: Session, region_id: uuid.UUID, model_id, current_end, threshold: float) -> int:
    """Days in a row above the warning threshold for this model, before the current check."""
    checks = db.scalars(
        select(DriftCheck)
        .where(
            DriftCheck.region_id == region_id,
            DriftCheck.active_model_version_id == model_id,
            DriftCheck.current_end_at.is_not(None),
            DriftCheck.status.not_in([DriftCheckStatus.SKIPPED, DriftCheckStatus.FAILED]),
        )
        .order_by(DriftCheck.created_at.desc(), DriftCheck.id.desc())
    )
    summaries = [(check.current_end_at, (check.feature_drift_json or {}).get("summary") or {}) for check in checks]
    return drift_levels.warnings_in_a_row(
        [(end, summary.get("traffic_psi"), summary.get("warning_checks")) for end, summary in summaries],
        current_end, threshold)


def _error_growth(db: Session, region: Region, model_id, train_end, current_end, settings, serving_runtime) -> dict:
    """Average error of the last 7 days against the model's first 7 days after training.

    `value` is None, with a reason, when it cannot be measured; the rule then ignores it.
    """
    result = {"value": None}
    week = pd.Timedelta(days=settings.drift_window_days)
    if current_end - train_end < 2 * week:
        return {**result, "reason": "model_too_new"}
    try:
        from backend.app.services import model_quality
        hours = int(week / pd.Timedelta(hours=1))
        first, last = model_quality.window_errors(
            db, region.id, [train_end, current_end - week], hours=hours,
            expected_model_id=model_id, serving_runtime=serving_runtime)
    except Exception as error:   # a report that cannot be made must not fail the drift check
        db.rollback()
        return {**result, "reason": getattr(error, "code", "quality_unavailable")}
    needed = settings.retrain_quality_min_coverage * hours
    if min(first["hours"], last["hours"]) < needed or not first["mae"]:
        return {**result, "reason": "quality_coverage_insufficient"}
    return {**result, "value": round(last["mae"] / first["mae"] - 1, 4),
            "first_week_mae": round(first["mae"], 4), "last_week_mae": round(last["mae"], 4)}


def _retrain_reason(db: Session, region_id: uuid.UUID, model_id, train_end, current_end, traffic_drift: bool,
                    settings) -> tuple[str | None, str | None]:
    """Return (reason, skip_reason) for an automatic retrain, before running/cooldown guards.

    - traffic drift (level "retrain", not "warning"): retrain, unless a drift retrain from
      this same active model ran in the last `drift_pending_candidate_days` (its candidate is
      waiting for Activate; retraining again would only repeat the same work every cooldown period);
    - otherwise scheduled: when the active model's data ends `drift_scheduled_retrain_days`
      or more before the check and no drift retrain ran in that period.
    """
    if traffic_drift:
        pending = _recent_drift_retrains(db, region_id, settings.drift_pending_candidate_days)
        if any((run.configuration_json or {}).get("retrain_source_model_id") == str(model_id) for run in pending):
            return None, "candidate_pending"
        return REASON_TRAFFIC, None
    days = int(settings.drift_scheduled_retrain_days)
    if days > 0 and current_end - train_end >= pd.Timedelta(days=days) and not _recent_drift_retrains(db, region_id, days):
        return REASON_SCHEDULED, None
    return None, None


def _create_check(
    db: Session,
    *,
    region_id: uuid.UUID,
    dataset_id: uuid.UUID | None = None,
    model_version_id: uuid.UUID | None = None,
    reference_start_at=None,
    reference_end_at=None,
    current_start_at=None,
    current_end_at=None,
    status: DriftCheckStatus,
    drift_report: dict | None = None,
    triggered_training_run_id: uuid.UUID | None = None,
    error_message: str | None = None,
    check_method: str = "auto",
) -> DriftCheck:
    report = drift_report or {}
    summary = report.setdefault("summary", {})
    summary.setdefault("check_method", check_method)
    drift_check = DriftCheck(
        region_id=region_id,
        dataset_id=dataset_id,
        active_model_version_id=model_version_id,
        reference_start_at=reference_start_at,
        reference_end_at=reference_end_at,
        current_start_at=current_start_at,
        current_end_at=current_end_at,
        status=status,
        drift_detected=bool(summary.get("drift_detected", False)),
        drifted_feature_count=int(summary.get("drifted_feature_count", 0)),
        feature_count=int(summary.get("feature_count", 0)),
        feature_drift_json=report,
        triggered_training_run_id=triggered_training_run_id,
        error_message=error_message,
    )
    db.add(drift_check)
    db.commit()
    db.refresh(drift_check)
    _prune_region_checks(db, region_id)
    return drift_check


def _prune_region_checks(db: Session, region_id: uuid.UUID, keep: int = 10) -> None:
    stale_ids = list(
        db.scalars(
            select(DriftCheck.id)
            .where(DriftCheck.region_id == region_id)
            .order_by(DriftCheck.created_at.desc(), DriftCheck.id.desc())
            .offset(keep)
        )
    )
    if stale_ids:
        db.query(DriftCheck).filter(DriftCheck.id.in_(stale_ids)).delete(
            synchronize_session=False
        )
        db.commit()


def _selected_models_from_previous(previous: dict) -> list[str]:
    selected = previous.get("selected_models") or previous.get("selected_from_candidates")
    if selected:
        return list(dict.fromkeys(str(item).strip().lower() for item in selected))

    comparison = previous.get("model_comparison") or []
    name_to_variant = {
        "randomforest": "random_forest_lag",
        "random forest": "random_forest_lag",
        "xgboost": "xgboost_lag",
        "lightgbm": "lightgbm_lag",
        "lstm": "lstm",
        "gru": "gru",
    }
    inferred = []
    for item in comparison:
        name = str(item.get("model_name") or "").strip().lower()
        variant = name_to_variant.get(name)
        if variant and variant not in inferred:
            inferred.append(variant)
    if inferred:
        return inferred

    return ["random_forest_lag", "xgboost_lag", "lightgbm_lag"]


def _training_configuration(training_run: TrainingRun, current_end_at: pd.Timestamp) -> dict:
    settings = get_settings()
    previous = training_run.configuration_json or {}
    train_end = pd.Timestamp(current_end_at).normalize()
    train_start = train_end - pd.DateOffset(months=settings.drift_retrain_window_months)
    selected_models = _selected_models_from_previous(previous)
    return {
        "train_start_date": str(train_start.date()),
        "training_backend": "kaggle",
        "train_end_date": str(train_end.date()),
        "artifact_root": previous.get("artifact_root", "models/regions"),
        "model_role": "candidate",
        "cv_splits": int(previous.get("cv_splits") or 3),
        "random_state": int(previous.get("random_state") or 42),
        "selected_models": selected_models,
        "neural_epochs": int(previous.get("neural_epochs") or NEURAL_EPOCHS),
        "neural_batch_days": int(previous.get("neural_batch_days") or NEURAL_BATCH_DAYS),
        "neural_accelerator": allowed_accelerator("gpu" if previous.get("neural_accelerator") == "gpu" else "cpu"),
        "final_test_ratio": float(previous.get("final_test_ratio") or 0.15),
        "trigger_source": DRIFT_TRIGGER_SOURCE,
        "drift_current_end": str(current_end_at),
        "shap": dict(previous.get("shap") or {}),
    }


def retrain_plan_for_region(
    db: Session,
    region_id: uuid.UUID,
    *,
    current_end_at=None,
) -> dict:
    region = db.get(Region, region_id)
    if region is None:
        raise ValueError("Region was not found.")
    model_version, training_run, dataset = _active_context(db, region)
    production = _production_frame(training_run, dataset)
    if production.empty:
        raise ValueError("No production data exists after active model train_end_date.")
    current_end = _current_window_end(current_end_at)
    production_start = production["date_time"].min()
    production_end = production["date_time"].max()
    if current_end < production_start or current_end > production_end:
        raise ValueError(
            "Current drift window end is outside production data "
            f"from {production_start.isoformat()} to {production_end.isoformat()}."
        )
    configuration = _training_configuration(training_run, current_end)
    configuration["retrain_source_model_id"] = str(model_version.id)
    return {
        "region_id": str(region.id),
        "active_model_version_id": str(model_version.id),
        "source_training_run_id": str(training_run.id),
        "dataset": {
            "id": str(dataset.id),
            "region_id": str(dataset.region_id),
            "original_filename": dataset.original_filename,
            "row_count": dataset.row_count,
            "start_at": dataset.start_at,
            "end_at": dataset.end_at,
            "status": dataset.status.value,
        },
        "configuration": configuration,
        "selected_models": configuration["selected_models"],
    }


def _trigger_retraining(
    db: Session,
    dataset: Dataset,
    training_run: TrainingRun,
    current_end_at: pd.Timestamp,
    serving_runtime=None,
    reason: str = REASON_TRAFFIC,
) -> TrainingRun:
    settings = get_settings()
    configuration = _training_configuration(training_run, current_end_at)
    configuration["trigger_reason"] = reason
    if configuration["training_backend"] == "kaggle" and not (settings.training_control_enabled and settings.cloud_training_enabled):
        raise ValueError("Kaggle retraining is unavailable; automatic fallback is disabled.")
    region = db.get(Region, dataset.region_id)
    model, active_training, active_dataset = _active_context(db, region)
    if active_training.id != training_run.id or active_dataset.id != dataset.id:
        raise ValueError("Active model changed before retraining.")
    from backend.app.services.retrain_selection import prepare_retrain_selection
    configuration["retrain_source_model_id"] = str(model.id)
    configuration["feature_selection"] = prepare_retrain_selection(
        db, region, model, training_run, dataset, configuration, _download_dataset_frame(dataset),
        serving_runtime=serving_runtime)
    if settings.training_control_enabled:
        configuration["_execution_protocol"] = 2
    dag_run_id = f"drift-training-{dataset.id}-{uuid.uuid4()}"
    queued_run = model_registry.create_queued_training_run(
        db,
        dataset.id,
        dataset.uploaded_by,
        configuration,
        dag_run_id,
    )
    conf = {
        **configuration,
        "region_id": str(dataset.region_id),
        "dataset_id": str(dataset.id),
        "training_run_id": str(queued_run.id),
        "drift_triggered": True,
    }
    try:
        airflow_client.trigger_dag(
            settings.training_dag_id,
            conf,
            dag_run_id=dag_run_id,
        )
    except Exception as error:
        if configuration.get("_execution_protocol") == 2:
            from backend.app.services.training_execution import fail_dispatch
            db.rollback()
            fail_dispatch(db, queued_run.id)
        else:
            model_registry.mark_training_run_failed(db, queued_run.id, f"Drift retrain trigger failed: {error}")
        raise
    return queued_run


def _too_few_hours(window: str, days: int, rows: int, needed: int) -> str:
    return (f"The {window} {days}-day window has {rows} of {days * 24} hours with data; "
            f"at least {needed} are needed.")


def _check_region(
    db: Session,
    region: Region,
    *,
    auto_retrain: bool,
    force_retrain: bool = False,
    current_end_at=None,
    check_method: str = "auto",
    serving_runtime=None,
) -> DriftCheck:
    settings = get_settings()
    try:
        model_version, training_run, dataset = _active_context(db, region)
        config = training_run.configuration_json or {}
        train_end_date = config.get("train_end_date")
        if not train_end_date:
            raise ValueError("Active model train_end_date is missing.")

        frame = _download_dataset_frame(dataset)
        train_end = pd.Timestamp(train_end_date)
        reference_end = train_end
        reference_start = reference_end - pd.Timedelta(days=settings.drift_reference_days)
        production = _production_frame(training_run, dataset)
        if production.empty:
            return _create_check(
                db,
                region_id=region.id,
                dataset_id=dataset.id,
                model_version_id=model_version.id,
                status=DriftCheckStatus.SKIPPED,
                check_method=check_method,
                error_message="No production data exists after active model train_end_date.",
            )

        current_end = _current_window_end(current_end_at)
        production_start = production["date_time"].min()
        production_end = production["date_time"].max()
        if current_end < production_start or current_end > production_end:
            current_start = current_end - pd.Timedelta(days=settings.drift_window_days)
            return _create_check(
                db,
                region_id=region.id,
                dataset_id=dataset.id,
                model_version_id=model_version.id,
                current_start_at=current_start.to_pydatetime(),
                current_end_at=current_end.to_pydatetime(),
                status=DriftCheckStatus.SKIPPED,
                check_method=check_method,
                error_message=(
                    "Current drift window end is outside production data "
                    f"from {production_start.isoformat()} to {production_end.isoformat()}."
                ),
            )
        current_start = current_end - pd.Timedelta(days=settings.drift_window_days)
        reference = frame[
            (frame["date_time"] >= reference_start)
            & (frame["date_time"] < reference_end)
        ].copy()
        current = production[
            (production["date_time"] > current_start)
            & (production["date_time"] <= current_end)
        ].copy()

        if len(reference) < settings.drift_min_window_rows:
            return _create_check(
                db,
                region_id=region.id,
                dataset_id=dataset.id,
                model_version_id=model_version.id,
                reference_start_at=reference_start.to_pydatetime(),
                reference_end_at=reference_end.to_pydatetime(),
                current_start_at=current_start.to_pydatetime(),
                current_end_at=current_end.to_pydatetime(),
                status=DriftCheckStatus.SKIPPED,
                check_method=check_method,
                error_message=_too_few_hours("reference", settings.drift_reference_days, len(reference), settings.drift_min_window_rows),
            )
        if len(current) < settings.drift_min_window_rows:
            return _create_check(
                db,
                region_id=region.id,
                dataset_id=dataset.id,
                model_version_id=model_version.id,
                reference_start_at=reference_start.to_pydatetime(),
                reference_end_at=reference_end.to_pydatetime(),
                current_start_at=current_start.to_pydatetime(),
                current_end_at=current_end.to_pydatetime(),
                status=DriftCheckStatus.SKIPPED,
                check_method=check_method,
                error_message=_too_few_hours("current", settings.drift_window_days, len(current), settings.drift_min_window_rows),
            )

        problem = problem_profiles.resolve(config, problem_profiles.contract_of(dataset))
        drift_report = calculate_feature_drift(
            reference,
            current,
            numeric_threshold=settings.drift_psi_threshold,
            categorical_threshold=settings.drift_js_threshold,
            min_drifted_features=settings.drift_min_drifted_features,
            excluded_columns={problem.time_column, problem.target_column},
        )
        summary = drift_report["summary"]
        summary["reference_row_count"] = len(reference)
        summary["current_row_count"] = len(current)
        summary["requested_current_end"] = current_end.isoformat()
        summary["check_method"] = check_method
        # Weather/holiday drift stays in the report for reference only; the
        # decision uses the target itself (see experiments/E3-drift-retrain.md).
        # The stored keys keep their traffic names ("traffic", "traffic_psi") for every
        # problem, so old checks and the dashboard read new checks unchanged.
        traffic = calculate_traffic_drift(reference, current, threshold=settings.drift_traffic_psi_threshold,
                                          column=problem.target_column)
        drift_report["traffic"] = traffic
        summary["weather_drift_detected"] = bool(summary.get("drift_detected", False))
        summary["decision_signal"] = f"{problem.target_column}_psi"
        summary["traffic_psi"] = traffic["value"]
        summary["traffic_psi_threshold"] = traffic["threshold"]
        # The stored (rounded) value decides, so the status and the level always agree.
        drift_detected = traffic["value"] is not None and traffic["value"] > traffic["threshold"]
        summary["drift_detected"] = drift_detected
        summary["model_data_age_days"] = round((current_end - train_end) / pd.Timedelta(days=1), 2)
        summary["scheduled_retrain_days"] = int(settings.drift_scheduled_retrain_days)
        warning_checks, growth = 0, None
        if drift_detected:
            warning_checks = 1 + _warning_checks(db, region.id, model_version.id, current_end, traffic["threshold"])
            # The error is measured only during a warning, because it needs the model.
            if traffic["value"] <= settings.drift_traffic_retrain_psi_threshold:
                growth = _error_growth(db, region, model_version.id, train_end, current_end, settings, serving_runtime)
                summary["error_growth"] = growth
        level, level_reason = drift_levels.decide(
            traffic["value"], warning_checks, growth["value"] if growth else None, settings)
        summary["drift_level"] = level
        summary["drift_level_reason"] = level_reason
        summary["traffic_retrain_psi_threshold"] = float(settings.drift_traffic_retrain_psi_threshold)
        summary["warning_checks"] = warning_checks
        summary["warning_checks_needed"] = int(settings.drift_warning_checks)
        summary["error_growth_threshold"] = float(settings.drift_error_growth_threshold)
        status = (
            DriftCheckStatus.DRIFT_DETECTED
            if drift_detected
            else DriftCheckStatus.STABLE
        )
        triggered_run = None
        # Scheduler/request flags can suppress automatic work, never opt a region
        # into it. Only an explicit admin force request bypasses the preference.
        region_allows = False
        if auto_retrain and settings.drift_auto_retrain:
            region_allows = (
                (force_retrain and check_method == "manual")
                or drift_settings.auto_retrain_enabled(db, region.id)
            )
        reason = None
        if region_allows:
            if force_retrain and check_method == "manual" and drift_detected:
                reason = REASON_TRAFFIC   # admin asked explicitly; no pending-candidate guard
            else:
                reason, skip = _retrain_reason(db, region.id, model_version.id, train_end, current_end,
                                               level == drift_levels.RETRAIN, settings)
                if skip:
                    drift_report["retrain_skip_reason"] = skip
        if reason:
            if _has_running_training(db, region.id):
                drift_report["retrain_skip_reason"] = "training_already_running"
            elif (
                not force_retrain
                and _has_recent_retrain(db, region.id, settings.drift_retrain_cooldown_hours)
            ):
                drift_report["retrain_skip_reason"] = "cooldown_active"
            else:
                drift_report["force_retrain"] = force_retrain
                drift_report["retrain_reason"] = reason
                triggered_run = _trigger_retraining(
                    db,
                    dataset,
                    training_run,
                    current_end,
                    serving_runtime=serving_runtime,
                    reason=reason,
                )
                status = DriftCheckStatus.RETRAIN_TRIGGERED

        return _create_check(
            db,
            region_id=region.id,
            dataset_id=dataset.id,
            model_version_id=model_version.id,
            reference_start_at=reference_start.to_pydatetime(),
            reference_end_at=reference_end.to_pydatetime(),
            current_start_at=current_start.to_pydatetime(),
            current_end_at=current_end.to_pydatetime(),
            status=status,
            drift_report=drift_report,
            triggered_training_run_id=triggered_run.id if triggered_run else None,
            check_method=check_method,
        )
    except Exception as error:
        return _create_check(
            db,
            region_id=region.id,
            status=DriftCheckStatus.FAILED,
            check_method=check_method,
            error_message=str(error),
        )


def _serialize_check(check: DriftCheck) -> dict:
    return {
        "id": str(check.id),
        "region_id": str(check.region_id),
        "dataset_id": str(check.dataset_id) if check.dataset_id else None,
        "active_model_version_id": (
            str(check.active_model_version_id)
            if check.active_model_version_id
            else None
        ),
        "reference_start_at": check.reference_start_at,
        "reference_end_at": check.reference_end_at,
        "current_start_at": check.current_start_at,
        "current_end_at": check.current_end_at,
        "status": check.status.value,
        "drift_detected": check.drift_detected,
        "drifted_feature_count": check.drifted_feature_count,
        "feature_count": check.feature_count,
        "feature_drift_json": check.feature_drift_json,
        "triggered_training_run_id": (
            str(check.triggered_training_run_id)
            if check.triggered_training_run_id
            else None
        ),
        "error_message": check.error_message,
        "created_at": check.created_at,
        "method": (
            (check.feature_drift_json or {})
            .get("summary", {})
            .get("check_method", "auto")
        ),
    }


def list_region_drift_checks(
    db: Session,
    region_id: uuid.UUID,
    *,
    limit: int = 20,
) -> dict:
    region = db.get(Region, region_id)
    if region is None:
        raise ValueError("Region was not found.")
    _prune_region_checks(db, region_id)
    checks = list(
        db.scalars(
            select(DriftCheck)
            .where(DriftCheck.region_id == region_id)
            .order_by(DriftCheck.created_at.desc(), DriftCheck.id.desc())
            .limit(limit)
        )
    )
    latest = checks[0] if checks else None
    from backend.app.services.feature_importance import active_model_feature_usage, raw_feature_is_used
    usage = active_model_feature_usage(db, region)
    feature_names = {name for check in checks for name in (check.feature_drift_json or {}).get("features", {})}
    usage["features"] = {name: raw_feature_is_used(name, usage["input_features"]) for name in feature_names}
    return {
        "region_id": str(region_id),
        "latest": _serialize_check(latest) if latest else None,
        "items": [_serialize_check(check) for check in checks],
        "total": len(checks),
        "active_model_feature_usage": usage,
    }


def delete_region_drift_check(
    db: Session,
    region_id: uuid.UUID,
    check_id: uuid.UUID,
) -> None:
    check = db.get(DriftCheck, check_id)
    if check is None or check.region_id != region_id:
        raise ValueError("Drift check was not found.")
    db.delete(check)
    db.commit()


def _regions_for_drift_check(db: Session, limit: int) -> list[Region]:
    regions = list(
        db.scalars(
            select(Region).where(
                Region.is_active.is_(True),
                Region.active_model_version_id.is_not(None),
            )
        )
    )
    last_checked = {
        region.id: db.scalar(
            select(func.max(DriftCheck.created_at)).where(
                DriftCheck.region_id == region.id
            )
        )
        for region in regions
    }
    regions.sort(key=lambda region: (last_checked[region.id] is not None, last_checked[region.id] or datetime.min))
    return regions[:limit] if limit else regions


def check_drift_for_region(
    db: Session,
    region_id: uuid.UUID,
    *,
    auto_retrain: bool = True,
    force_retrain: bool = False,
    current_end_at=None,
    check_method: str = "auto",
    serving_runtime=None,
) -> dict:
    region = db.get(Region, region_id)
    if region is None:
        raise ValueError("Region was not found.")
    check = _check_region(
        db,
        region,
        auto_retrain=auto_retrain,
        force_retrain=force_retrain,
        current_end_at=current_end_at,
        check_method=check_method,
        serving_runtime=serving_runtime,
    )
    return {
        "checked_regions": 1,
        "drift_detected": 1 if check.drift_detected else 0,
        "retrain_triggered": 1 if check.triggered_training_run_id else 0,
        "checks": [_serialize_check(check)],
    }


def check_drift_for_regions(
    db: Session,
    *,
    auto_retrain: bool = True,
    max_regions: int | None = None,
    current_end_at=None,
    check_method: str = "auto",
    serving_runtime=None,
) -> dict:
    settings = get_settings()
    limit = max_regions or settings.drift_max_regions_per_run
    regions = _regions_for_drift_check(db, limit)
    checks = [
        _check_region(
            db,
            region,
            auto_retrain=auto_retrain,
            current_end_at=current_end_at,
            check_method=check_method,
            serving_runtime=serving_runtime,
        )
        for region in regions
    ]
    return {
        "checked_regions": len(checks),
        "drift_detected": sum(1 for check in checks if check.drift_detected),
        "retrain_triggered": sum(1 for check in checks if check.triggered_training_run_id),
        "checks": [_serialize_check(check) for check in checks],
    }
