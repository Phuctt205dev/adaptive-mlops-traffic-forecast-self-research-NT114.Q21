import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from backend.app.schemas.prediction import ProblemDisplay


class QualityPoint(BaseModel):
    forecast_for: datetime
    reference: float | None
    prediction: float | None
    absolute_error: float | None
    label_source: Literal["observed", "synthetic", "unknown", "missing"]
    # Added fields keep defaults so the older response shape stays valid.
    percent_error: float | None = None
    low_traffic: bool | None = None


class QualityBaseline(BaseModel):
    method: Literal["same_hour_last_week"]
    lag_hours: int
    paired_points: int
    mae: float | None
    model_mae: float | None
    relative_change_percent: float | None


class QualityMetrics(BaseModel):
    mae: float | None
    rmse: float | None
    wape_percent: float | None = None
    actual_mean: float | None = None
    low_traffic_below: float | None = None
    baseline: QualityBaseline | None = None


class QualityCoverage(BaseModel):
    requested_points: int
    dataset_points: int
    predicted_points: int
    paired_points: int
    observed_labels: int
    synthetic_labels: int
    unknown_labels: int


class ModelQualityReport(BaseModel):
    region_id: uuid.UUID
    active_model_version_id: uuid.UUID
    model_version: str
    model_variant: str
    dataset_id: uuid.UUID
    dataset_filename: str
    timezone: str
    mode: Literal["reference", "observed"]
    window: Literal["recent", "replay"]
    reference_source: Literal["dataset_traffic_volume", "declared_observations"]
    evaluation_policy: str
    generated_at: datetime
    server_time: datetime
    next_refresh_at: datetime
    selected_hours: int
    start_at: datetime
    end_at: datetime | None
    window_end_at: datetime
    available_start_at: datetime | None
    available_end_at: datetime | None
    training_end_at: datetime
    metrics: QualityMetrics
    coverage: QualityCoverage
    warnings: list[str]
    points: list[QualityPoint]
    problem: ProblemDisplay | None = None


class ModelActivationCheck(BaseModel):
    status: Literal["compared", "no_active_model", "already_active", "different_data", "no_shared_hours"]
    message: str
    candidate_model_version_id: uuid.UUID
    candidate_version: str
    active_model_version_id: uuid.UUID | None
    active_version: str | None
    start_at: datetime | None
    end_at: datetime | None
    paired_points: int
    candidate_mae: float | None
    active_mae: float | None
    change_percent: float | None
    verdict: Literal["better", "worse", "same"] | None
    # Negative means the new model beats "same hour last week" on the shared week.
    candidate_vs_last_week_percent: float | None
    # Set when the two models forecast from different moments (added 24/12/2026).
    note: str | None = None
