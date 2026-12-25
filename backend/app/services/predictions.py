import copy
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.errors import ApplicationError
from backend.app.db.models import (
    Dataset,
    DatasetStatus,
    ModelVersion,
    Prediction,
    Region,
    TrainingRun,
    User,
)
from backend.app.schemas.prediction import PredictionCreate
from backend.app.services import dataset_frames, model_cache
from src import problem_profiles
from src.day_ahead_features import DayAheadHistory, NotEnoughHistoryError
from src.day_ahead_networks import DayAheadNetwork
from src.inference import MissingFeatureError, prepare_frame, prepare_input
from src.model_variants import DAY_AHEAD_FAMILIES, DAY_AHEAD_NETWORKS
from src.sequence_serving import transform_sequence_source, prepare_sequence_source
from src.time_series_inference import (
    TargetHistory,
    TrafficHistory,
    build_next_hour_feature_row,
    predict_next_hour,
)
from src.time_series_preprocess import prepare_hourly_time_series

logger = logging.getLogger(__name__)

# How many days after today a day-ahead model can be asked for: the website's "Next month".
# From the second week on, a day repeats what its weekday of the first week looked back on (E10).
MAX_DAYS_AHEAD = 30


def _unknown_problem() -> ApplicationError:
    return ApplicationError("problem_profile_unknown",
                            "The active model belongs to a forecasting problem this system does not know.", 500)


def dataset_problem(dataset: Dataset):
    """The problem profile a stored dataset was checked against (its prepared hours use it)."""
    try:
        return problem_profiles.for_contract(problem_profiles.contract_of(dataset))
    except ValueError:
        raise _unknown_problem() from None


def problem_display(problem) -> dict:
    """What the website needs to label a problem's numbers (added 21/12/2026)."""
    return problem.display()


def run_problem(training_run: TrainingRun, dataset: Dataset):
    """The columns a model was trained with: its run's profile, else its dataset's (traffic before 21/12/2026)."""
    try:
        return problem_profiles.resolve(training_run.configuration_json, problem_profiles.contract_of(dataset))
    except ValueError:
        raise _unknown_problem() from None


def _resolve_model_path(artifact_uri: str) -> str:
    if artifact_uri.startswith("file://"):
        artifact_uri = artifact_uri.removeprefix("file://")
    return artifact_uri if os.path.isabs(artifact_uri) else os.path.abspath(artifact_uri)


def _load_model(model_version: ModelVersion):
    """The fitted tabular model, from the process model cache (loaded once per file)."""
    model_path = _resolve_model_path(model_version.artifact_uri)
    try:
        return model_cache.get_cache().load(model_path, model_id=model_version.id)
    except model_cache.ArtifactMissing:
        raise ApplicationError(
            "model_artifact_not_found",
            "Active model artifact was not found on disk.",
            500,
        ) from None


def _keras_load_model(path: str):
    import tensorflow as tf

    # Inference never needs optimizer/loss/metric state restored or compiled.
    model = tf.keras.models.load_model(path, compile=False)
    # Called directly, a recurrent layer runs its time steps one by one in Python:
    # 0.73 s of the pod's one core for a dashboard, against 0.07 s as one graph,
    # with the same numbers. Built here, at start-up, so that no viewer waits for it.
    # Kept in __dict__: Keras must not track it, and it is freed with the model.
    graph = tf.function(
        lambda values: model(values, training=False), autograph=False,
        input_signature=[tf.TensorSpec([None, *model.input_shape[1:]], tf.float32)])
    graph.get_concrete_function()
    model.__dict__["_serving_graph"] = graph
    return model


@lru_cache(maxsize=4)
def _load_keras_model_from_path(model_path: str):
    message = "Active neural model artifact was not found on disk."
    try:
        with model_cache.get_cache().resolved(model_path) as path:
            return _keras_load_model(str(path))
    except model_cache.ArtifactMissing:
        raise ApplicationError("model_artifact_not_found", message, 500) from None


def _load_keras_model(model_version: ModelVersion):
    model_path = _resolve_model_path(model_version.artifact_uri)
    return _load_keras_model_from_path(model_path)


@lru_cache(maxsize=8)
def _load_neural_preprocessors(preprocessor_path: str):
    message = "Active neural model preprocessor artifact was not found."
    try:
        with model_cache.get_cache().resolved(preprocessor_path) as path:
            return joblib.load(str(path))
    except model_cache.ArtifactMissing:
        raise ApplicationError("neural_preprocessor_not_found", message, 500) from None


# The shared, cached CSV reader (backend.app.services.dataset_frames). Kept under the old
# names because model quality, drift and region cleanup look them up here.
_parse_s3_uri = dataset_frames.parse_s3_uri
_download_dataset_frame_cached = dataset_frames.read_csv_cached


def _download_dataset_frame(dataset: Dataset) -> pd.DataFrame:
    return _download_dataset_frame_cached(dataset.storage_uri, dataset.sha256).copy()


def _hourly_context(dataset: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    hourly_df, audit_df = _hourly_context_cached(dataset.storage_uri, dataset.sha256, dataset_problem(dataset))
    return hourly_df.copy(), audit_df.copy()


@lru_cache(maxsize=8)
def _hourly_context_cached(storage_uri: str, sha256: str, problem=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Rule S1: a dataset saved since 13/12/2026 carries its prepared hours; others prepare here.
    from backend.app.services import prepared_data
    stored = prepared_data.load(storage_uri, sha256, profile=problem)
    if stored is not None:
        hourly_df, audit_df = stored
    else:
        raw_frame = _download_dataset_frame_cached(storage_uri, sha256).copy()
        hourly_df, audit_df, _report = prepare_hourly_time_series(raw_frame, include_quality_report=False,
                                                                  profile=problem)
        # Store what was just computed, so the next pod (and the dataset list) need not.
        prepared_data.submit_frames(storage_uri, sha256, hourly_df, audit_df, profile=problem)
    hourly_df["date_time"] = pd.to_datetime(hourly_df["date_time"], errors="raise")
    audit_df["date_time"] = pd.to_datetime(audit_df["date_time"], errors="raise")
    return hourly_df.sort_values("date_time"), audit_df.sort_values("date_time")


@lru_cache(maxsize=8)
def _day_ahead_history_cached(storage_uri: str, sha256: str, problem=None) -> DayAheadHistory:
    # From the CSV itself, like training: the prepared hours fill gaps with later hours too.
    return DayAheadHistory.from_rows(_download_dataset_frame_cached(storage_uri, sha256), problem)


def day_ahead_history(dataset: Dataset, problem) -> DayAheadHistory:
    """A dataset as the day-ahead models read it. Shared by every request: never modify it."""
    return _day_ahead_history_cached(dataset.storage_uri, dataset.sha256, problem)


def load_day_ahead_model(model_version: ModelVersion, training_run: TrainingRun):
    """The active day-ahead model: a tree, or an LSTM or GRU that is used like one."""
    if _family(training_run) == DAY_AHEAD_NETWORKS:
        model = _load_keras_model(model_version)
        return DayAheadNetwork(model, _load_neural_preprocessors(_neural_preprocessor_path(training_run)),
                               _forward(model))
    return _load_model(model_version)


def _day_ahead_origin(day: pd.Timestamp, now: pd.Timestamp, first: pd.Timestamp) -> pd.Timestamp:
    """The 00:00 at which a day-ahead model forecasts ``day``; ``first`` is the first hour after its training.

    A day that has started or passed is forecast from its own 00:00. A later day is forecast from
    00:00 today: the hours in between are not known yet, even when the dataset already holds them.
    On synthetic data a model can be trained past today; its first day after training then stands
    for today.
    """
    return min(day, max(now, first).normalize())


def _forecast_day_ahead(model_version, training_run, dataset, problem, origin, days: int, *, replay=False) -> pd.DataFrame:
    """The inputs the model reads and its forecasts of ``days`` days, all made at 00:00 of ``origin``.

    ``replay`` makes each at its own 00:00.
    """
    model = load_day_ahead_model(model_version, training_run)
    try:
        history = day_ahead_history(dataset, problem)
        table = (history.replay(model, pd.date_range(origin, periods=days, freq="D")) if replay
                 else history.forecast(model, origin, days))
        return table[[*model.feature_names_in_, "forecast"]]
    except NotEnoughHistoryError as error:
        raise ApplicationError("prediction_history_insufficient", str(error), 409) from None


@lru_cache(maxsize=8)
def _neural_sequence_context(
    storage_uri: str,
    sha256: str,
    preprocessor_path: str,
    dataset_problem=None,
    model_problem=None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    hourly_df, audit_df = _hourly_context_cached(storage_uri, sha256, dataset_problem)
    preprocessors = _load_neural_preprocessors(preprocessor_path)
    source = prepare_sequence_source(
        hourly_df.copy(),
        audit_df.copy(),
        model_problem,
    ).sort_values("date_time")
    source_times = pd.to_datetime(source["date_time"], errors="raise").to_numpy()
    transformed = transform_sequence_source(source, preprocessors)
    return source_times, transformed, preprocessors


def _active_training_context(
    db: Session,
    model_version: ModelVersion,
) -> tuple[TrainingRun, Dataset]:
    training_run = db.get(TrainingRun, model_version.training_run_id)
    if training_run is None:
        raise ApplicationError(
            "training_run_not_found",
            "Training run for the active model was not found.",
            500,
        )
    dataset = db.get(Dataset, training_run.dataset_id)
    if dataset is None:
        raise ApplicationError(
            "dataset_not_found",
            "Dataset for the active model was not found.",
            500,
        )
    if dataset.status != DatasetStatus.VALID:
        raise ApplicationError(
            "dataset_not_valid",
            "Dataset for the active model is not valid.",
            500,
        )
    return training_run, dataset


def _production_frame(training_run: TrainingRun, dataset: Dataset) -> pd.DataFrame:
    config = training_run.configuration_json or {}
    raw_frame = _download_dataset_frame(dataset)
    raw_frame["date_time"] = pd.to_datetime(raw_frame["date_time"], errors="raise")
    train_end_date = config.get("train_end_date")
    if not train_end_date:
        raise ApplicationError(
            "production_data_not_available",
            "Training end date is missing for the active model.",
            500,
        )

    production = raw_frame[
        raw_frame["date_time"] >= pd.Timestamp(train_end_date)
    ].copy()
    if production.empty:
        raise ApplicationError(
            "production_data_not_available",
            "No production rows exist after the active model train_end_date.",
            409,
        )
    return production.sort_values("date_time")


def get_prediction_window(
    db: Session,
    region_id: uuid.UUID,
) -> dict:
    with model_cache.inference_gate.shared():
        region, model_version, training_run, dataset = _active_models(db, region_id)
        production = _production_frame(training_run, dataset)
    first, last = production["date_time"].min(), production["date_time"].max()
    forecast_end = last
    if _family(training_run) in DAY_AHEAD_FAMILIES:
        origin = _day_ahead_origin(last.normalize(), _region_hour(region), first)
        forecast_end = min(last, origin + pd.Timedelta(days=MAX_DAYS_AHEAD, hours=23))
    return {
        "region_id": region_id,
        "active_model_version_id": model_version.id,
        "model_version": model_version.version,
        "model_variant": model_version.variant,
        "dataset_id": dataset.id,
        "dataset_filename": dataset.original_filename,
        "production_start_at": first.to_pydatetime(),
        "production_end_at": last.to_pydatetime(),
        # The last hour the active model can be asked for now (added 24/12/2026).
        "forecast_end_at": forecast_end.to_pydatetime(),
        "available_points": int(len(production)),
        "problem": problem_display(run_problem(training_run, dataset)),
    }


def _family(training_run: TrainingRun) -> str | None:
    return (training_run.configuration_json or {}).get("model_family")


def _region_hour(region: Region) -> pd.Timestamp:
    """The current hour on the region's clock, without a zone, like the hours of its dataset."""
    try:
        region_timezone = ZoneInfo(region.timezone or "UTC")
    except Exception:
        region_timezone = ZoneInfo("UTC")
    return pd.Timestamp(datetime.now(region_timezone).replace(minute=0, second=0, microsecond=0, tzinfo=None))


def _active_models(
    db: Session,
    region_id: uuid.UUID,
) -> tuple[Region, ModelVersion, TrainingRun, Dataset]:
    region = db.get(Region, region_id)
    if region is None or not region.is_active:
        raise ApplicationError("region_not_found", "Region was not found.", 404)
    if region.active_model_version_id is None:
        raise ApplicationError(
            "active_model_not_configured",
            "Region does not have an active model version.",
            409,
        )

    model_version = db.get(ModelVersion, region.active_model_version_id)
    if model_version is None:
        raise ApplicationError(
            "active_model_not_found",
            "Active model version was not found.",
            500,
        )

    training_run, dataset = _active_training_context(db, model_version)
    return region, model_version, training_run, dataset


def _active_prediction_context(
    db: Session,
    region_id: uuid.UUID,
) -> tuple[Region, ModelVersion, TrainingRun, Dataset, pd.DataFrame]:
    region, model_version, training_run, dataset = _active_models(db, region_id)
    production = _production_frame(training_run, dataset)
    return region, model_version, training_run, dataset, production


def _normalize_production_row(row: dict, problem=None) -> dict:
    row.pop((problem or problem_profiles.DEFAULT_PROFILE).target_column, None)
    normalized_row = {}
    for key, value in row.items():
        if pd.isna(value):
            normalized_row[key] = None
        elif hasattr(value, "item"):
            normalized_row[key] = value.item()
        else:
            normalized_row[key] = value
    return normalized_row


def _snap_to_available_hour(target: datetime, production: pd.DataFrame) -> pd.Timestamp | None:
    target_ts = pd.Timestamp(target).tz_localize(None).floor("h")
    matches = production[production["date_time"] == target_ts]
    if not matches.empty:
        return target_ts

    future = production[production["date_time"] >= target_ts]
    if future.empty:
        return None
    return future.iloc[0]["date_time"]


def _build_snapshots_for_targets(
    production: pd.DataFrame,
    targets: list[datetime],
    problem=None,
) -> list[dict]:
    snapshots = []
    seen = set()
    indexed = production.set_index("date_time", drop=False)
    for target in targets:
        available_time = _snap_to_available_hour(target, production)
        if available_time is None or available_time in seen:
            continue
        seen.add(available_time)
        row = indexed.loc[available_time].to_dict()
        row.pop("date_time", None)
        snapshot = _normalize_production_row(row, problem)
        snapshot["date_time"] = available_time.isoformat()
        snapshots.append(snapshot)
    return snapshots


def _missing_features_error(error: MissingFeatureError) -> ApplicationError:
    return ApplicationError(
        "prediction_features_missing",
        "The selected hours are missing model inputs: " + ", ".join(error.columns) + ".",
        422,
    )


def _prepare_batch_input(snapshots: list[dict], model, problem=None) -> pd.DataFrame:
    """Serving rows encoded exactly like training (see src.inference.prepare_frame).

    A row with a missing model input raises instead of being dropped: dropping it used
    to shift every following prediction onto the wrong hour.
    """
    try:
        return prepare_frame(snapshots, model, problem)
    except MissingFeatureError as error:
        raise _missing_features_error(error) from None


def _tree_history_excluded(problem) -> set[str]:
    return {problem.target_column, "date_time", "target_observed"}


def _tree_lag_frame(dataset: Dataset) -> pd.DataFrame:
    """Prepared hours joined with their audit flags: the lag model's whole history."""
    hourly_df, audit_df = _hourly_context(dataset)
    return hourly_df.merge(
        audit_df[["date_time", "target_observed"]],
        on="date_time",
        how="left",
        validate="one_to_one",
    )


def _predict_tree_lag_many(
    model,
    merged: pd.DataFrame,
    target_times: list[pd.Timestamp],
    problem=None,
) -> dict[pd.Timestamp, tuple[float, list[str]]]:
    """Predict several hours with one history walk (numerically identical to one call per hour).

    For each target the model sees exactly what ``_predict_tree_lag`` used to build per
    call: a ``TrafficHistory`` of every prepared hour strictly before the target (with the
    same causal fill rules) and the target hour's own exogenous features. The history is
    built once and extended in time order instead of being rebuilt from the whole dataset
    for every target, and the merged frame/model are built and loaded once per request.
    """
    positions: dict[pd.Timestamp, int] = {}
    for position, when in enumerate(merged["date_time"]):
        positions.setdefault(when, position)
    for target_time in target_times:
        if target_time not in positions:
            raise ApplicationError(
                "production_features_not_found",
                "No production feature row exists for the selected forecast time.",
                404,
            )

    problem = problem or problem_profiles.DEFAULT_PROFILE
    excluded = _tree_history_excluded(problem)
    ordered = merged.sort_values("date_time")
    # (time, target, observed) tuples: the target column name differs per problem.
    rows = ordered[["date_time", problem.target_column, "target_observed"]].itertuples(index=False, name=None)
    pending = next(rows, None)
    history = TargetHistory(problem)
    expected = model.feature_names_in_
    times, feature_rows = [], []
    for target_time in sorted(set(target_times)):
        while pending is not None and pending[0] < target_time:
            history.append(*pending)
            pending = next(rows, None)
        target_row = merged.iloc[positions[target_time]].to_dict()
        exogenous = {key: value for key, value in target_row.items() if key not in excluded}
        feature_rows.append(build_next_hour_feature_row(target_time, exogenous, history, expected_feature_columns=expected))
        times.append(target_time)

    if not feature_rows:
        return {}
    first_dtypes = feature_rows[0].dtypes
    if all(row.dtypes.equals(first_dtypes) for row in feature_rows[1:]):
        # Tree ensembles score every row independently: one call gives the same values.
        values = np.asarray(model.predict(pd.concat(feature_rows, ignore_index=True))).reshape(-1)
    else:
        values = [model.predict(row)[0] for row in feature_rows]
    return {
        when: (problem.bound_target(value), list(row.columns))
        for when, value, row in zip(times, values, feature_rows)
    }


def _predict_tree_lag(
    model_version: ModelVersion,
    dataset: Dataset,
    target_time: pd.Timestamp,
    problem=None,
) -> tuple[float, dict]:
    model = _load_model(model_version)
    target_time = pd.Timestamp(target_time)
    prediction_value, columns = _predict_tree_lag_many(model, _tree_lag_frame(dataset), [target_time],
                                                       problem)[target_time]
    return prediction_value, {
        "feature_source": f"lag_history_dataset:{dataset.id}",
        "model_features": columns,
    }


def _forward(model):
    """The network as the one graph built when it was loaded; called directly if it has none."""
    graph = getattr(model, "__dict__", {}).get("_serving_graph")
    return graph if graph is not None else lambda batch: model(batch, training=False)


def _neural_forward(model, sequences):
    """Small serving batches avoid Model.predict's dataset/callback machinery."""
    values = np.asarray(sequences, dtype=np.float32)
    forward = _forward(model)
    # Bound intermediate tensors for model-quality replay as well as dashboard
    # forecasting. training=False keeps dropout disabled on every serving call.
    return np.concatenate([
        np.asarray(forward(values[start:start + 256])).reshape(-1, 1)
        for start in range(0, len(values), 256)
    ])


def _neural_preprocessor_path(training_run: TrainingRun) -> str:
    preprocessor_file = (training_run.configuration_json or {}).get("preprocessor_file")
    if not preprocessor_file:
        raise ApplicationError(
            "neural_preprocessor_not_found",
            "Active neural model preprocessor path is missing.",
            500,
        )
    return _resolve_model_path(preprocessor_file)


def _predict_neural_sequence(
    model_version: ModelVersion,
    training_run: TrainingRun,
    dataset: Dataset,
    target_time: pd.Timestamp,
) -> tuple[float, dict]:
    config = training_run.configuration_json or {}
    preprocessor_path = _neural_preprocessor_path(training_run)

    model = _load_keras_model(model_version)
    sequence_length = int(config.get("recurrent_sequence_length") or 72)
    source_times, transformed, preprocessors = _neural_sequence_context(
        dataset.storage_uri,
        dataset.sha256,
        preprocessor_path,
        dataset_problem(dataset),
        run_problem(training_run, dataset),
    )
    end_index = int(np.searchsorted(source_times, target_time.to_datetime64(), side="left"))
    if end_index < sequence_length:
        raise ApplicationError(
            "prediction_history_insufficient",
            "Not enough history exists for the active sequence model.",
            409,
        )
    sequence = transformed[end_index - sequence_length:end_index].reshape(
        1,
        sequence_length,
        transformed.shape[1],
    )
    scaled_prediction = _neural_forward(model, sequence)
    prediction = preprocessors["target_scaler"].inverse_transform(
        np.asarray(scaled_prediction).reshape(-1, 1)
    )[0, 0]
    return run_problem(training_run, dataset).bound_target(prediction), {
        "feature_source": f"sequence_history_dataset:{dataset.id}",
        "model_features": preprocessors.get("sequence_feature_names", []),
        "sequence_length": sequence_length,
    }


def _predict_neural_sequence_batch(
    model_version: ModelVersion,
    training_run: TrainingRun,
    dataset: Dataset,
    snapshots: list[dict],
) -> dict[datetime, float]:
    config = training_run.configuration_json or {}
    preprocessor_path = _neural_preprocessor_path(training_run)
    model = _load_keras_model(model_version)
    sequence_length = int(config.get("recurrent_sequence_length") or 72)
    source_times, transformed, preprocessors = _neural_sequence_context(
        dataset.storage_uri,
        dataset.sha256,
        preprocessor_path,
        dataset_problem(dataset),
        run_problem(training_run, dataset),
    )

    sequences = []
    output_times = []
    for snapshot in snapshots:
        target_time = pd.Timestamp(snapshot["date_time"]).tz_localize(None)
        end_index = int(np.searchsorted(source_times, target_time.to_datetime64(), side="left"))
        if end_index < sequence_length:
            continue
        sequences.append(transformed[end_index - sequence_length:end_index])
        output_times.append(target_time.to_pydatetime())

    if not sequences:
        raise ApplicationError(
            "prediction_history_insufficient",
            "Not enough history exists for the active sequence model.",
            409,
        )
    scaled_predictions = _neural_forward(model, sequences)
    predictions = preprocessors["target_scaler"].inverse_transform(
        np.asarray(scaled_predictions).reshape(-1, 1)
    ).reshape(-1)
    problem = run_problem(training_run, dataset)
    return {
        when: problem.bound_target(prediction)
        for when, prediction in zip(output_times, predictions)
    }


def _predict_value(
    model_version: ModelVersion,
    training_run: TrainingRun,
    dataset: Dataset,
    feature_snapshot: dict,
) -> tuple[float, dict]:
    model_family = _family(training_run)
    if model_family == "neural_sequence":
        target_time = pd.Timestamp(feature_snapshot["date_time"]).tz_localize(None)
        return _predict_neural_sequence(
            model_version,
            training_run,
            dataset,
            target_time,
        )
    problem = run_problem(training_run, dataset)
    if model_family == "tree_autoregressive":
        target_time = pd.Timestamp(feature_snapshot["date_time"]).tz_localize(None)
        return _predict_tree_lag(model_version, dataset, target_time, problem)

    model = _load_model(model_version)
    try:
        features = prepare_input(feature_snapshot, model, problem)
    except MissingFeatureError as error:
        raise _missing_features_error(error) from None
    prediction_value = problem.bound_target(model.predict(features)[0])
    return prediction_value, {"model_features": list(features.columns)}


class DashboardCache:
    """Short-lived cache of forecast dashboard responses (process level, all code paths).

    The key holds everything the response depends on: the region and its time zone, the
    active model (id + artifact), the dataset content, the training configuration and the
    current UTC hour. A promotion, dataset change or time zone edit therefore never
    serves a stale response, and an entry lives at most ``ttl`` seconds.
    """

    def __init__(self, ttl: float = 30, max_entries: int = 16):
        self.ttl = ttl
        self.max_entries = max_entries
        self.entries: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()
        self.lock = threading.Lock()

    @staticmethod
    def key(region, model_version, training_run, dataset) -> tuple:
        return (
            str(region.id), str(model_version.id), model_version.artifact_uri, dataset.sha256,
            region.timezone, json.dumps(training_run.configuration_json or {}, sort_keys=True, default=str),
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H"),
        )

    def get(self, key: tuple) -> dict | None:
        if self.ttl <= 0:
            return None
        with self.lock:
            cached = self.entries.get(key)
            if cached is None or time.monotonic() - cached[0] >= self.ttl:
                return None
            self.entries.move_to_end(key)
            return copy.deepcopy(cached[1])

    def put(self, key: tuple, value: dict) -> None:
        if self.ttl <= 0:
            return
        with self.lock:
            # One entry per region: older hours/models of the region are dropped.
            for old in [old for old in self.entries if old[0] == key[0]]:
                del self.entries[old]
            self.entries[key] = (time.monotonic(), copy.deepcopy(value))
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)

    def evict_region(self, region_id) -> None:
        with self.lock:
            for old in [old for old in self.entries if old[0] == str(region_id)]:
                del self.entries[old]

    def clear(self) -> None:
        with self.lock:
            self.entries.clear()


dashboard_cache = DashboardCache(ttl=get_settings().forecast_dashboard_cache_seconds)


def get_forecast_dashboard(
    db: Session,
    region_id: uuid.UUID,
) -> dict:
    with model_cache.inference_gate.shared():
        region, model_version, training_run, dataset = _active_models(db, region_id)
        key = DashboardCache.key(region, model_version, training_run, dataset)
        cached = dashboard_cache.get(key)
        if cached is not None:
            return cached
        result = _compute_forecast_dashboard(region, model_version, training_run, dataset)
        dashboard_cache.put(key, result)
        return result


def _predict_dataset_hours(
    model_version: ModelVersion,
    training_run: TrainingRun,
    dataset: Dataset,
    production: pd.DataFrame,
    targets: list[datetime],
    problem,
) -> dict[datetime, float]:
    """Forecasts of the families that read the dataset row of the hour they forecast, or the hours before it."""
    snapshots = _build_snapshots_for_targets(production, targets, problem)
    if not snapshots:
        raise ApplicationError(
            "forecast_rows_not_found",
            "No production rows were found for dashboard forecasting.",
            404,
        )

    model_family = _family(training_run)
    if model_family == "neural_sequence":
        return _predict_neural_sequence_batch(
            model_version,
            training_run,
            dataset,
            snapshots,
        )
    if model_family == "tree_autoregressive":
        # Model, merged frame and history are built once for all dashboard hours.
        times = [pd.Timestamp(snapshot["date_time"]).tz_localize(None) for snapshot in snapshots]
        predicted = _predict_tree_lag_many(_load_model(model_version), _tree_lag_frame(dataset), times, problem)
        return {when.to_pydatetime(): predicted[when][0] for when in times}

    model = _load_model(model_version)
    features = _prepare_batch_input(snapshots, model, problem)
    predictions = model.predict(features)
    return {
        pd.Timestamp(snapshot["date_time"]).to_pydatetime(): problem.bound_target(prediction)
        for snapshot, prediction in zip(snapshots, predictions)
    }


def _compute_forecast_dashboard(
    region: Region,
    model_version: ModelVersion,
    training_run: TrainingRun,
    dataset: Dataset,
) -> dict:
    production = _production_frame(training_run, dataset)

    production_start = production["date_time"].min().to_pydatetime()
    production_end = production["date_time"].max().to_pydatetime()
    now = _region_hour(region).to_pydatetime()
    start = now if production_start <= now <= production_end else production_start
    day_ahead = _family(training_run) in DAY_AHEAD_FAMILIES
    if day_ahead:
        start = start.replace(minute=0, second=0, microsecond=0)   # its forecasts are for whole hours

    hourly_targets = [start + timedelta(hours=offset) for offset in range(24)]
    daily_targets = []
    for day in range(7):
        day_start = (start + timedelta(days=day)).replace(hour=0)
        daily_targets.extend(day_start + timedelta(hours=hour) for hour in range(24))

    problem = run_problem(training_run, dataset)
    if day_ahead:
        # The hours the Prediction page answers for, with the same forecasts (_day_ahead_origin):
        # a week from 00:00 today, or, when the data has ended, each day from its own 00:00.
        first, last = pd.Timestamp(production_start).floor("h"), pd.Timestamp(production_end)
        origin = pd.Timestamp(start).normalize()
        week = _forecast_day_ahead(model_version, training_run, dataset, problem, origin,
                                   days=min(7, (last.normalize() - origin).days + 1), replay=now > production_end)
        predicted_by_time = {when.to_pydatetime(): float(value) for when, value in week.loc[first:last, "forecast"].items()}
    else:
        predicted_by_time = _predict_dataset_hours(
            model_version, training_run, dataset, production, hourly_targets + daily_targets, problem)

    hourly = [
        {"forecast_for": when, "prediction": value}
        for when, value in predicted_by_time.items()
        if when in {pd.Timestamp(target).to_pydatetime() for target in hourly_targets}
    ][:24]

    daily = []
    for day in range(7):
        day_start = (start + timedelta(days=day)).replace(hour=0)
        day_end = day_start + timedelta(days=1)
        points = [
            {"forecast_for": when, "prediction": value}
            for when, value in predicted_by_time.items()
            if day_start <= when < day_end
        ]
        if not points:
            continue
        values = [point["prediction"] for point in points]
        daily.append(
            {
                "date": day_start,
                "min_prediction": min(values),
                "max_prediction": max(values),
                "avg_prediction": sum(values) / len(values),
                "points": sorted(points, key=lambda point: point["forecast_for"]),
            }
        )

    return {
        "region_id": region.id,
        "active_model_version_id": model_version.id,
        "model_version": model_version.version,
        "model_variant": model_version.variant,
        "generated_at": datetime.now(),
        "hourly_24h": sorted(hourly, key=lambda point: point["forecast_for"]),
        "daily_7d": daily,
        "problem": problem_display(problem),
    }


def _production_target(
    production: pd.DataFrame,
    payload: PredictionCreate,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """The requested hour and the bounds of the production window it must lie in."""
    target = pd.Timestamp(payload.forecast_for).tz_localize(None)
    production_start = production["date_time"].min()
    production_end = production["date_time"].max()
    if target < production_start or target > production_end:
        raise ApplicationError(
            "prediction_outside_production_window",
            (
                "Forecast time must be inside the active model production window "
                f"from {production_start.isoformat()} to {production_end.isoformat()}."
            ),
            400,
        )
    return target, production_start, production_end


def _predict_day_ahead(
    region: Region,
    model_version: ModelVersion,
    training_run: TrainingRun,
    dataset: Dataset,
    payload: PredictionCreate,
) -> tuple[float, dict]:
    """One hour from a day-ahead model, with the inputs it used and when the forecast is made."""
    target, production_start, production_end = _production_target(_production_frame(training_run, dataset), payload)
    target = target.floor("h")
    origin = _day_ahead_origin(target.normalize(), _region_hour(region), production_start)
    days_ahead = (target - origin).days
    if days_ahead > MAX_DAYS_AHEAD:
        raise ApplicationError(
            "prediction_too_far_ahead",
            f"This model forecasts up to {MAX_DAYS_AHEAD} days ahead. "
            f"Select a time before {(origin + pd.Timedelta(days=MAX_DAYS_AHEAD + 1)).date()}.",
            422,
        )
    problem = run_problem(training_run, dataset)
    row = _forecast_day_ahead(model_version, training_run, dataset, problem, origin, days_ahead + 1).loc[target]
    inputs = {name: float(value) for name, value in row.drop("forecast").items()}
    return float(row["forecast"]), {
        "date_time": target.isoformat(),
        "forecast_origin": origin.isoformat(),
        "days_ahead": days_ahead,
        **inputs,
        "feature_source": f"day_ahead_dataset:{dataset.id}",
        "production_window": {"start": production_start.isoformat(), "end": production_end.isoformat()},
        "model_features": list(inputs),
    }


def _build_feature_snapshot_from_production(
    training_run: TrainingRun,
    dataset: Dataset,
    payload: PredictionCreate,
) -> dict:
    production = _production_frame(training_run, dataset)
    target, production_start, production_end = _production_target(production, payload)
    matches = production[production["date_time"] == target]
    if matches.empty:
        raise ApplicationError(
            "production_features_not_found",
            "No production feature row exists for the selected forecast time.",
            404,
        )
    row = matches.iloc[0].to_dict()
    row.pop(run_problem(training_run, dataset).target_column, None)
    row.pop("date_time", None)
    normalized_row = {}
    for key, value in row.items():
        if pd.isna(value):
            normalized_row[key] = None
        elif hasattr(value, "item"):
            normalized_row[key] = value.item()
        else:
            normalized_row[key] = value

    return {
        **normalized_row,
        "date_time": target.isoformat(),
        "feature_source": f"production_dataset:{dataset.id}",
        "production_window": {
            "start": production_start.isoformat(),
            "end": production_end.isoformat(),
        },
    }


def predict_for_region(
    db: Session,
    region_id: uuid.UUID,
    payload: PredictionCreate,
    user: User,
) -> tuple[Prediction, ModelVersion]:
    with model_cache.inference_gate.shared():
        region, model_version, training_run, dataset = _active_models(db, region_id)
        if _family(training_run) in DAY_AHEAD_FAMILIES:
            prediction_value, snapshot = _predict_day_ahead(region, model_version, training_run, dataset, payload)
        else:
            feature_snapshot = _build_feature_snapshot_from_production(
                training_run,
                dataset,
                payload,
            )
            prediction_value, feature_meta = _predict_value(
                model_version,
                training_run,
                dataset,
                feature_snapshot,
            )
            snapshot = {**feature_snapshot, **feature_meta}

    prediction = Prediction(
        user_id=user.id,
        region_id=region.id,
        model_version_id=model_version.id,
        forecast_for=payload.forecast_for,
        forecast_mode=payload.forecast_mode,
        prediction=prediction_value,
        feature_snapshot_json=snapshot,
    )
    db.add(prediction)
    db.commit()
    db.refresh(prediction)
    return prediction, model_version
