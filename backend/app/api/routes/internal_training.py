"""Retired in-process training endpoints (``/execute/*``), kept for the v2 cloud runtime.

Live training runs through the worker role (``backend.app.services.worker_runtime``):
its ``/control/*`` endpoints use ``backend.app.services.worker_context``, and its gate
answers 409 to these ``/execute/*`` paths. This router is mounted by neither the API
(``backend.app.api.router``) nor the worker runtime; only the retired
``deployment/rke2/runtime/cloud_training_runtime.py`` still imports this module.

The context, storage and finalization helpers used to be a ~150 line copy of
``worker_context``; they are now that single implementation, re-exported here under the
same names so the retired runtime (and the result bridge it installs on this module)
keeps working.
"""
import sys
import threading
import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings  # noqa: F401  (read by the v2 runtime)
from backend.app.core.errors import ApplicationError
from backend.app.core.internal_auth import require_internal_token
from backend.app.db.models import TrainingRun, TrainingRunStatus
from backend.app.db.session import get_db
from backend.app.services import worker_context
from backend.app.services.model_registry import (
    mark_training_run_failed,
    register_training_result,
)
from backend.app.services.worker_context import (  # noqa: F401  (re-exported helpers)
    _branch_results_dir,
    _branch_xcom_response,
    _comparison_entries,
    _comparison_entry,
    _ensure_dataset_downloaded,
    _get_training_context,
    _local_dataset_path,
    _metric_entry,
    _read_branch_result,
    _read_optional_branch_result,
    _write_branch_result,
)
from src import problem_profiles
from src.pipeline import run_pipeline
from src.mlflow_regions import region_experiment_name
from src.region_training_variants import (
    selected_recurrent_variant,
    train_region_recurrent_candidate,
)


router = APIRouter()
_RECURRENT_TRAINING_LOCK = threading.Lock()


def _mark_training_started(db: Session, training_run: TrainingRun) -> None:
    if training_run.status != TrainingRunStatus.TRAINING:
        training_run.status = TrainingRunStatus.TRAINING
        db.commit()
        db.refresh(training_run)


@router.post("/training-runs/{training_run_id}/execute/tree")
def execute_tree_training_branch(
    training_run_id: uuid.UUID,
    _token: None = Depends(require_internal_token),
    db: Session = Depends(get_db),
):
    training_run, dataset, region = _get_training_context(db, training_run_id)
    _mark_training_started(db, training_run)

    config = training_run.configuration_json or {}

    try:
        data_path = _ensure_dataset_downloaded(dataset, training_run)
        model_info = run_pipeline(
            train_start_date=config["train_start_date"],
            train_end_date=config["train_end_date"],
            model_role=config.get("model_role", "candidate"),
            random_state=int(config.get("random_state", 42)),
            cv_splits=int(config.get("cv_splits", 3)),
            data_path=str(data_path),
            artifact_root=config.get("artifact_root", "models/regions"),
            region_id=training_run.region_id,
            dataset_id=training_run.dataset_id,
            experiment_name=region_experiment_name(region.name, region.id),
            shap_config=config.get("shap"),
            feature_selection=config.get("feature_selection"),
            training_run_id=training_run.id, explain_all_models=True,
            problem_profile=problem_profiles.resolve(config, problem_profiles.contract_of(dataset)),
        )
        model_info.update(
            {
                "model_family": "legacy_sklearn",
                "benchmark_only": False,
                "inference_supported": True,
                "selection_metric": "cross_validation_mean_MAE",
            }
        )
        branch_result = {
            "branch": "tree",
            "status": "completed",
            "production_candidate": model_info,
            "candidates": [model_info],
        }
        _write_branch_result(training_run, "tree", branch_result)
        return _branch_xcom_response(training_run, branch_result)
    except Exception as error:
        mark_training_run_failed(db, training_run.id, str(error))
        raise


@router.post("/training-runs/{training_run_id}/execute/recurrent/{model_name}")
def execute_recurrent_training_branch(
    training_run_id: uuid.UUID,
    model_name: str,
    _token: None = Depends(require_internal_token),
    db: Session = Depends(get_db),
):
    normalized_model_name = model_name.upper()
    if normalized_model_name not in {"LSTM", "GRU"}:
        raise ApplicationError(
            "recurrent_model_not_supported",
            "Only LSTM and GRU recurrent models are supported.",
            400,
        )

    training_run, dataset, region = _get_training_context(db, training_run_id)
    _mark_training_started(db, training_run)
    config = training_run.configuration_json or {}

    try:
        selected_variant = selected_recurrent_variant(
            config.get("selected_models"),
            normalized_model_name,
        )
        if selected_variant is None:
            branch_result = {
                "branch": normalized_model_name.lower(),
                "status": "skipped",
                "candidates": [],
            }
            _write_branch_result(
                training_run,
                normalized_model_name.lower(),
                branch_result,
            )
            return _branch_xcom_response(training_run, branch_result)

        data_path = _ensure_dataset_downloaded(dataset, training_run)
        with _RECURRENT_TRAINING_LOCK:
            branch_result = train_region_recurrent_candidate(
                selected_models=config.get("selected_models"),
                model_name=normalized_model_name,
                data_path=str(data_path),
                artifact_root=config.get("artifact_root", "models/regions"),
                region_id=training_run.region_id,
                dataset_id=training_run.dataset_id,
                training_run_id=training_run.id,
                config=config,
                region_name=region.name,
            )
        for candidate in branch_result.get("candidates", []):
            candidate["benchmark_only"] = False
            candidate["inference_supported"] = True
        _write_branch_result(
            training_run,
            normalized_model_name.lower(),
            branch_result,
        )
        return _branch_xcom_response(training_run, branch_result)
    except Exception as error:
        mark_training_run_failed(db, training_run.id, str(error))
        raise


@router.post("/training-runs/{training_run_id}/finalize")
def finalize_parallel_training_run(
    training_run_id: uuid.UUID,
    _token: None = Depends(require_internal_token),
    db: Session = Depends(get_db),
):
    # Helpers are looked up on this module, so a bridge installed here still applies.
    return worker_context.finalize_training_run(training_run_id, db, context=sys.modules[__name__])


@router.post("/training-runs/{training_run_id}/execute")
def execute_training_run(
    training_run_id: uuid.UUID,
    _token: None = Depends(require_internal_token),
    db: Session = Depends(get_db),
):
    tree_response = execute_tree_training_branch(training_run_id, _token, db)
    # Backward-compatible endpoint for manual callers. It trains and registers
    # the best selected tree model only; Airflow uses the parallel branch endpoints above.
    training_run, _dataset, _region = _get_training_context(db, training_run_id)
    tree_branch = _read_branch_result(training_run, "tree")
    tree_info = tree_branch.get("production_candidate")
    if tree_info is None:
        tree_candidates = tree_branch.get("candidates", [])
        tree_info = tree_candidates[0] if tree_candidates else None
    if tree_info is None:
        raise ApplicationError(
            "production_model_missing",
            "Tree training did not produce a production-compatible model.",
            409,
        )
    tree_info["model_comparison"] = [
        entry
        for item in tree_branch.get("candidates", [])
        for entry in _comparison_entries(item)
    ]
    tree_info["selected_model_policy"] = (
        "best_legacy_tree_model_for_web_inference"
    )
    completed_run, model_version = register_training_result(
        db,
        training_run.region_id,
        training_run.dataset_id,
        tree_info,
        training_run_id=training_run.id,
    )
    return {
        **tree_response,
        "training_run_status": completed_run.status.value,
        "model_version_id": str(model_version.id),
        "model_version_status": model_version.status.value,
    }
