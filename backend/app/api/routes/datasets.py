import tempfile
import uuid

from fastapi import APIRouter, Depends, File, Query, UploadFile, status, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.app.api.dependencies import require_admin
from backend.app.core.config import get_settings
from backend.app.core.errors import ApplicationError
from backend.app.db.models import User, Region
from backend.app.db.session import get_db
from backend.app.schemas.dataset import DatasetCheckResponse, DatasetList, DatasetRead, DatasetUploadResponse
from backend.app.schemas.model_version import (
    TrainingRunCreate,
    TrainingRunTriggerResponse,
)
from backend.app.services import airflow_client, dataset_quality, model_registry
from backend.app.services import datasets as dataset_service


router = APIRouter(dependencies=[Depends(require_admin)])

UPLOAD_CHUNK_BYTES = 1024 * 1024
# Multipart framing (boundaries, part headers) around the file itself.
MULTIPART_OVERHEAD_BYTES = 64 * 1024


def _too_large(limit: int) -> ApplicationError:
    return ApplicationError(
        "dataset_too_large",
        f"The file is larger than the {limit // (1024 * 1024)} MB upload limit.",
        413,
    )


async def read_upload_limited(request: Request, file: UploadFile, limit: int | None = None) -> bytes:
    """The uploaded bytes, refused with 413 as soon as they exceed the upload limit.

    A Content-Length above the limit is refused before the file is read. Otherwise the
    file is copied in 1 MiB chunks into a spooled temporary file while counting, so an
    oversized upload is never held in memory as a whole.
    """
    limit = limit or get_settings().dataset_max_upload_bytes
    declared = request.headers.get("content-length") if request is not None else None
    if declared and declared.isdigit() and int(declared) > limit + MULTIPART_OVERHEAD_BYTES:
        raise _too_large(limit)
    received = 0
    with tempfile.SpooledTemporaryFile(max_size=8 * UPLOAD_CHUNK_BYTES) as spool:
        while chunk := await file.read(UPLOAD_CHUNK_BYTES):
            received += len(chunk)
            if received > limit:
                raise _too_large(limit)
            spool.write(chunk)
        spool.seek(0)
        return spool.read()


@router.post("/regions/{region_id}/datasets/check", response_model=DatasetCheckResponse)
async def check_region_dataset(
    region_id: uuid.UUID,
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Scan a CSV with the same rules as upload and store nothing (rule U1)."""
    content = await read_upload_limited(request, file)
    # In a worker thread: a large file must not stall the API's other requests.
    return await run_in_threadpool(dataset_service.check_region_dataset, db, region_id, file.filename or "", content)


@router.post(
    "/regions/{region_id}/datasets",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_region_dataset(
    region_id: uuid.UUID,
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    content = await read_upload_limited(request, file)
    # In a worker thread: checking a large file takes a few seconds. The prepared hours
    # are made afterwards in the background (prepared_data.submit).
    dataset, report = await run_in_threadpool(
        dataset_service.upload_region_dataset,
        db,
        region_id,
        admin,
        file.filename or "",
        content,
        file.content_type,
    )
    return DatasetUploadResponse(dataset=_read(dataset), quality_report=report)


def _read(dataset) -> DatasetRead:
    item = DatasetRead.model_validate(dataset)
    item.prepared_status = dataset_service.prepared_status(dataset)
    return item


@router.get("/regions/{region_id}/datasets", response_model=DatasetList)
def list_region_datasets(
    region_id: uuid.UUID,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    items, total = dataset_service.list_region_datasets(
        db,
        region_id,
        page,
        page_size,
    )
    return DatasetList(items=[_read(item) for item in items], page=page, page_size=page_size, total=total)


@router.get("/datasets/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: uuid.UUID, db: Session = Depends(get_db)):
    return _read(dataset_service.get_dataset_or_404(db, dataset_id))


@router.post("/datasets/{dataset_id}/prepare", response_model=DatasetRead, status_code=status.HTTP_202_ACCEPTED)
def prepare_dataset(dataset_id: uuid.UUID, db: Session = Depends(get_db)):
    """Queue the forecast preparation of a dataset that has none (reads never start it)."""
    dataset = dataset_service.get_dataset_or_404(db, dataset_id)
    item = DatasetRead.model_validate(dataset)
    item.prepared_status = dataset_service.ensure_prepared(dataset)
    return item


@router.post(
    "/datasets/{dataset_id}/training-runs",
    response_model=TrainingRunTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_dataset_training(
    dataset_id: uuid.UUID,
    payload: TrainingRunCreate,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
    request: Request = None,
):
    from backend.app.services.training_policy import cloud_configuration, require_backend, require_unlocked
    # Permanent rules first (e.g. retraining always runs on Kaggle: 422), then the temporary locks (409).
    require_unlocked(cloud_configuration(payload.model_dump(mode="json")))
    settings = get_settings()
    require_backend(settings, payload.model_dump(mode="json"))
    if payload.training_backend == "local":
        from backend.app.api.routes.training_monitor import capabilities
        if not capabilities()["local_training"]:
            raise ApplicationError("local_training_not_ready", "Local training workers are not ready. Please try again later.", 503)
    dataset = dataset_service.get_dataset_or_404(db, dataset_id)
    dag_run_id = f"training-{dataset_id}-{uuid.uuid4()}"
    configuration = payload.model_dump(mode="json")
    from backend.app.services.training_submission import existing_submission
    existing = existing_submission(db, dataset_id, admin.id, configuration)
    if existing is not None:
        return TrainingRunTriggerResponse(training_run=existing, dag_id=settings.training_dag_id,
            dag_run_id=existing.airflow_dag_run_id, airflow_response={"reused_submission": True})
    # One run at a time in a region: after F5 the Train button came back, and Airflow
    # would only queue a second run behind the first (13/12/2026).
    from backend.app.services.training_submission import require_no_running_training
    require_no_running_training(db, dataset.region_id)
    if payload.trigger_source != "feature_drift":
        # Rules T1/T2 for a window an admin chose; a drift retrain chooses its own window.
        # After the replay check, so a retried request still gets its original run back.
        dataset_quality.require_training_window(dataset, payload.train_start_date, payload.train_end_date)
    # Build selectors on the server, not from a browser-supplied SHAP ranking.
    if payload.trigger_source == "feature_drift":
        from backend.app.services import drift_monitoring
        from backend.app.services.retrain_selection import prepare_retrain_selection
        region = db.get(Region, dataset.region_id)
        try:
            model, source_training, source_dataset = drift_monitoring._active_context(db, region)
        except ValueError as error:
            raise ApplicationError("retrain_source_changed", "Active model changed. Reopen Retrain.", 409) from error
        if payload.retrain_source_model_id != model.id or dataset.id != source_dataset.id:
            raise ApplicationError("retrain_source_changed", "Active model or dataset changed. Reopen Retrain.", 409)
        configuration["retrain_source_model_id"] = str(model.id)
        configuration["feature_selection"] = prepare_retrain_selection(
            db, region, model, source_training, dataset, configuration, drift_monitoring._download_dataset_frame(dataset),
            serving_runtime=getattr(request.app.state, "prediction_runtime", None) if request else None)
    if settings.training_control_enabled:
        configuration["_execution_protocol"] = 2
    training_run = model_registry.create_queued_training_run(
        db,
        dataset_id,
        admin.id,
        configuration,
        dag_run_id,
    )
    conf = {
        **configuration,
        "region_id": str(dataset.region_id),
        "dataset_id": str(dataset.id),
        "training_run_id": str(training_run.id),
    }
    try:
        airflow_response = airflow_client.trigger_dag(
            settings.training_dag_id, conf, dag_run_id=dag_run_id,
        )
    except Exception:
        if configuration.get("_execution_protocol") == 2:
            from backend.app.services.training_execution import fail_dispatch
            db.rollback()
            fail_dispatch(db, training_run.id)
        raise
    return TrainingRunTriggerResponse(
        training_run=training_run,
        dag_id=settings.training_dag_id,
        dag_run_id=dag_run_id,
        airflow_response=airflow_response,
    )
