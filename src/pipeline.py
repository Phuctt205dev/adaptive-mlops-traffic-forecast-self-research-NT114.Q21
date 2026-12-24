import json
import os
from contextlib import nullcontext
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit

from src.day_ahead_features import DayAheadHistory
from src.preprocess import (
    load_observed_target_data,
    preprocess,
    split_data,
)
from src.mlflow_regions import set_mlflow_experiment
from src.shap_reporting import explain_saved_model, resolve_shap_config
from src.feature_selection import (MODEL_KEYS, validate_selection, reusable_groups, rank_training_features,
                                  columns_for_groups, selection_summary, wrap_tree_model, guard_quality_holdout)
from src.training_progress import report as report_progress, set_fold, start_fit
from src.training_configuration import seed_global_generators
from src.model_variants import DAY_AHEAD_TREES, TREE_LAG_VARIANTS, WEATHER_CALENDAR_TREES
from src.problem_profiles import DEFAULT_PROFILE

# Trees keep all inputs on retrain. E6 (16/12/2026): the reduced trees barely changed
# CV MAE on Glasgow and were refused on I-94 (9/9), while retraining took 2-3x longer.
# SHAP still explains the saved tree; only the extra reduced fits are skipped.
TREE_INPUT_REDUCTION = False


class _NullMLflowData:
    @staticmethod
    def from_pandas(*_args, **_kwargs):
        return None


class _NullMLflowSklearn:
    @staticmethod
    def log_model(*_args, **_kwargs):
        return None


class _NullMLflow:
    data = _NullMLflowData()
    sklearn = _NullMLflowSklearn()

    @staticmethod
    def set_tracking_uri(*_args, **_kwargs):
        return None

    @staticmethod
    def set_experiment(*_args, **_kwargs):
        return None

    @staticmethod
    def start_run(*_args, **_kwargs):
        return nullcontext()

    @staticmethod
    def log_input(*_args, **_kwargs):
        return None

    @staticmethod
    def log_metrics(*_args, **_kwargs):
        return None

    @staticmethod
    def log_params(*_args, **_kwargs):
        return None

    @staticmethod
    def set_tags(*_args, **_kwargs):
        return None

    @staticmethod
    def log_artifact(*_args, **_kwargs):
        return None


try:
    import mlflow
    import mlflow.data
    import mlflow.sklearn
except ModuleNotFoundError:
    mlflow = _NullMLflow()


def train_random_forest(*args, **kwargs):
    from src.train import train_random_forest as trainer

    return trainer(*args, **kwargs)


def train_xgboost(*args, **kwargs):
    from src.train import train_xgboost as trainer

    return trainer(*args, **kwargs)


def train_lightgbm(*args, **kwargs):
    from src.train import train_lightgbm as trainer

    return trainer(*args, **kwargs)


DATA_PATH = "data/TrafficVolumeData.csv"
DEFAULT_RANDOM_STATE = 42
DEFAULT_CV_SPLITS = 3
DEFAULT_MLFLOW_TRACKING_URI = "file:./mlruns"

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


def evaluate(y_true, y_pred):
    """Return the metrics used to compare regression models."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    return mae, rmse, mape


def _get_run_id(run):
    return getattr(getattr(run, "info", None), "run_id", None)


def _append_csv_row(path, row, columns):
    """Append one structured row while remaining compatible with old CSV files."""
    if os.path.exists(path):
        dataframe = pd.read_csv(path)
    else:
        dataframe = pd.DataFrame(columns=columns)

    dataframe = pd.concat(
        [dataframe, pd.DataFrame([row])],
        ignore_index=True,
    )
    dataframe.to_csv(path, index=False)


def _region_base_path(artifact_root, region_id):
    if region_id is None:
        return artifact_root
    return os.path.join(artifact_root, "regions", str(region_id))


def _default_model_path(artifact_root, region_id, filename):
    base_path = _region_base_path(artifact_root, region_id)
    return os.path.join(base_path, "models", filename)


def _default_data_versions_dir(artifact_root, region_id):
    base_path = _region_base_path(artifact_root, region_id)
    return os.path.join(base_path, "data_versions")


def create_data_version(
    df,
    train_start_date,
    train_end_date,
    data_versions_dir="data_versions",
    metadata=None,
):
    os.makedirs(data_versions_dir, exist_ok=True)
    log_path = os.path.join(data_versions_dir, "version_log.csv")

    if os.path.exists(log_path):
        version_number = len(pd.read_csv(log_path)) + 1
    else:
        version_number = 1

    version_name = f"data_v{version_number}"
    version_file = os.path.join(data_versions_dir, f"{version_name}.csv")
    df.to_csv(version_file, index=False)

    row = {
        "version": version_name,
        "train_start": train_start_date,
        "train_end": train_end_date,
        "rows": len(df),
    }
    if metadata:
        row.update(metadata)

    _append_csv_row(
        log_path,
        row,
        list(row.keys()),
    )

    print(f"\nData version created: {version_name}")
    return version_name


def create_model_version(models_dir="models", metadata=None):
    if not models_dir:
        models_dir = "."
    os.makedirs(models_dir, exist_ok=True)
    version_file = os.path.join(models_dir, "model_versions.csv")

    if os.path.exists(version_file):
        version_number = len(pd.read_csv(version_file)) + 1
    else:
        version_number = 1

    model_version = f"model_v{version_number}"
    row = {
        "version": model_version,
        "created_at": datetime.now().isoformat(),
    }
    if metadata:
        row.update(metadata)

    _append_csv_row(
        version_file,
        row,
        list(row.keys()),
    )

    print(f"\nModel version created: {model_version}")
    return model_version


def save_model_info(info, output_path):
    output_directory = os.path.dirname(output_path)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    temporary_path = f"{output_path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(info, file, indent=4, ensure_ascii=False)
    os.replace(temporary_path, output_path)


def _validate_training_data(df):
    if df.empty:
        raise ValueError("No training data exists in the requested date range.")

    # Each split must contain data before model training can start.
    if len(df) < 7:
        raise ValueError("Training data is too small for train/validation/test split.")


def _tree_table(raw_df, model_family, problem):
    """The training rows of a model family: time, target and the inputs its models are served with."""
    if model_family == DAY_AHEAD_TREES:
        return DayAheadHistory.from_rows(raw_df, problem).training_rows()
    if model_family == WEATHER_CALENDAR_TREES:
        return preprocess(raw_df, profile=problem)
    raise ValueError(f"run_pipeline does not train the model family {model_family!r}.")


def _cv_folds(times, cv_splits, day_ahead):
    """Expanding folds as (training rows, validation rows) positions.

    A day-ahead model forecasts a whole day at its 00:00, so the earlier hours of the first
    validation day are not known yet and are left out of that fold's training rows.
    """
    times = pd.Series(times).reset_index(drop=True)
    folds = []
    for train, validation in TimeSeriesSplit(n_splits=cv_splits).split(times):
        if day_ahead:
            train = train[(times[train] < times[validation[0]].normalize()).to_numpy()]
        folds.append((train, validation))
    return folds


def run_pipeline(
    train_start_date,
    train_end_date,
    output_model_path=None,
    output_info_path=None,
    model_role="champion",
    random_state=DEFAULT_RANDOM_STATE,
    cv_splits=DEFAULT_CV_SPLITS,
    data_path=DATA_PATH,
    data_audit_path=None,
    region_id=None,
    dataset_id=None,
    artifact_root=".",
    mlflow_tracking_uri=None,
    experiment_name=None,
    shap_config=None,
    selected_models=None,
    feature_selection=None,
    training_run_id=None,
    explain_all_models=False,
    final_test_ratio=0.15,
    problem_profile=None,
    model_family=DAY_AHEAD_TREES,
):
    """
    Train all supported models and save the best validation-MAE model.

    ``problem_profile`` names the columns (src/problem_profiles.py; default traffic).

    ``model_family`` decides what the trees see and how the backend serves them. The default
    forecasts a whole day from what is known at its 00:00 (src/day_ahead_features.py), and is
    scored the same way: no model is fitted on hours of the day it is scored from. The older
    WEATHER_CALENDAR_TREES stay available to the Docker Compose worker (retrain_job.py) and to
    the experiments made before E10.

    Retraining workers should use model_role="candidate" and candidate output
    paths. Only the promotion step is allowed to replace the champion model.
    """
    seed_global_generators(random_state)
    shap_config = resolve_shap_config(shap_config)
    selection_config = validate_selection(feature_selection)
    selecting = selection_config.get("enabled", False)
    reducing = selecting and TREE_INPUT_REDUCTION
    print(f"\nTraining {model_role} model...")
    print(f"Random state: {random_state}")
    print(f"Data path: {data_path}")
    if region_id is not None:
        print(f"Region ID: {region_id}")
    if dataset_id is not None:
        print(f"Dataset ID: {dataset_id}")

    models_dir = os.path.dirname(
        output_model_path
        or _default_model_path(artifact_root, region_id, "best_model.pkl")
    )
    data_versions_dir = _default_data_versions_dir(artifact_root, region_id)
    if output_model_path is None:
        output_model_path = os.path.join(models_dir, "best_model.pkl")
    if output_info_path is None:
        output_info_path = os.path.join(models_dir, "best_model_info.json")

    mlflow.set_tracking_uri(
        mlflow_tracking_uri
        or os.getenv("MLFLOW_TRACKING_URI")
        or DEFAULT_MLFLOW_TRACKING_URI
    )
    set_mlflow_experiment(
        mlflow,
        experiment_name
        or (
            f"Traffic Forecast - Region {region_id}"
            if region_id is not None
            else "Traffic Forecast"
        )
    )

    raw_df = (
        load_observed_target_data(data_path)
        if data_audit_path is None
        else load_observed_target_data(data_path, audit_path=data_audit_path)
    )
    raw_timestamps = pd.to_datetime(raw_df["date_time"], errors="raise")
    production_after_training = raw_df[raw_timestamps >= pd.Timestamp(train_end_date)]
    problem = DEFAULT_PROFILE if problem_profile is None else problem_profile
    target_column = problem.target_column
    day_ahead = model_family == DAY_AHEAD_TREES
    df = _tree_table(raw_df, model_family, problem)
    df = df[
        (df["date_time"] >= train_start_date)
        & (df["date_time"] < train_end_date)
    ].copy()
    _validate_training_data(df)

    data_version = create_data_version(
        df,
        train_start_date,
        train_end_date,
        data_versions_dir=data_versions_dir,
        metadata={
            "region_id": region_id,
            "dataset_id": dataset_id,
            "source_path": data_path,
        },
    )
    train_part, val_part, test_part = split_data(df, final_test_ratio=final_test_ratio)
    selection_config = guard_quality_holdout(selection_config, test_part["date_time"].min())
    development_part = pd.concat(
        [train_part, val_part],
        ignore_index=True,
    ).sort_values("date_time")
    window_part = pd.concat([development_part, test_part])
    if day_ahead:
        # The first test day is forecast at its 00:00, when its earlier hours are not known yet.
        first_test_day = test_part["date_time"].min().normalize()
        development_part = development_part[development_part["date_time"] < first_test_day]

    print(f"\nTrain size: {len(train_part)}")
    print(f"Validation size: {len(val_part)}")
    print(f"Test size: {len(test_part)}")

    production_start_at = (
        pd.to_datetime(production_after_training["date_time"]).min()
        if not production_after_training.empty
        else None
    )
    production_end_at = (
        pd.to_datetime(production_after_training["date_time"]).max()
        if not production_after_training.empty
        else None
    )

    feature_columns = [target_column, "date_time"]
    X_development = development_part.drop(feature_columns, axis=1)
    y_development = development_part[target_column]
    X_test = test_part.drop(feature_columns, axis=1)
    y_test = test_part[target_column]

    mlflow_dataset = mlflow.data.from_pandas(
        df,
        source=data_path,
        name=(
            f"region_{region_id}_dataset_{dataset_id}"
            if region_id is not None and dataset_id is not None
            else "TrafficVolumeData"
        ),
    )

    trainers = [
        ("RandomForest", train_random_forest),
        ("XGBoost", train_xgboost),
        ("LightGBM", train_lightgbm),
    ]
    if selected_models is not None:
        # "random_forest_lag"/"xgboost_lag"/"lightgbm_lag" are the product ids of
        # the tree branch (UI, API, Airflow, Kaggle); ``model_family`` names the inputs.
        # The one-hour-ahead lag trees of src.region_training_variants (model_family
        # "tree_autoregressive") are a third kind and are not wired into the website.
        requested = {TREE_LAG_VARIANTS[name] for name in selected_models if name in TREE_LAG_VARIANTS}
        trainers = [(name, trainer) for name, trainer in trainers if name in requested]
        if not trainers:
            raise ValueError("The tree branch has no selected tree models.")
    results = []
    splits = _cv_folds(development_part["date_time"], cv_splits, day_ahead)
    if not all(len(train) for train, _validation in splits):
        raise ValueError("The training window is too short for this many cross-validation folds.")

    for model_name, trainer in trainers:
        set_fold()
        report_progress(model_name, "model_started")
        with mlflow.start_run(run_name=f"{model_role}_{model_name}"):
            mlflow.log_input(mlflow_dataset, context="training")
            fold_metrics = []
            selection_folds = []
            cached_groups = (reusable_groups(selection_config, model_name, list(X_development.columns),
                             development_part.iloc[splits[0][0][-1]]["date_time"]) if reducing else None)

            # TimeSeriesSplit always trains on the past and validates on the
            # following period. This is more stable than one validation slice.
            for fold_number, (train_indices, val_indices) in enumerate(
                splits,
                start=1,
            ):
                set_fold(fold_number, cv_splits)
                report_progress(model_name, "fold_started")
                fold_X = X_development.iloc[train_indices]
                fold_validation = X_development.iloc[val_indices]
                fold_columns = (columns_for_groups(list(fold_X.columns), cached_groups)
                                if cached_groups else list(fold_X.columns))
                import time
                fold_started = time.perf_counter()
                start_fit(model_name, "cv_reused" if cached_groups else "cv_full")
                fold_model = trainer(
                    fold_X[fold_columns],
                    y_development.iloc[train_indices],
                    random_state,
                )
                report_progress(model_name, "fit_completed")
                report_progress(model_name, "evaluating")
                predictions = fold_model.predict(
                    fold_validation[fold_columns]
                )
                fold_mae, fold_rmse, fold_mape = evaluate(
                    y_development.iloc[val_indices],
                    predictions,
                )
                fold_metrics.append(
                    (fold_mae, fold_rmse, fold_mape)
                )
                if selecting:
                    row = {"train_end": str(development_part.iloc[train_indices[-1]]["date_time"]),
                           "validation_start": str(development_part.iloc[val_indices[0]]["date_time"]),
                           "full_metrics": None if cached_groups else [fold_mae, fold_rmse, fold_mape],
                           "reduced_metrics": [fold_mae, fold_rmse, fold_mape] if cached_groups else None,
                           "selected_groups": cached_groups, "status": "reused" if cached_groups else "full"}
                    if not reducing:
                        row["reason"] = "tree_reduction_off"
                    elif not cached_groups:
                        try:
                            report_progress(model_name, "explaining")
                            groups = rank_training_features(fold_model, fold_X, list(fold_X.columns),
                                shap_config=shap_config, retain_share=selection_config.get("retain_share", .95))
                            columns = columns_for_groups(list(fold_X.columns), groups)
                            row["selected_groups"] = groups
                            if len(columns) < len(fold_X.columns):
                                del fold_model
                                fold_model = None
                                import gc
                                gc.collect()
                                start_fit(model_name, "cv_reduced")
                                reduced_model = trainer(fold_X[columns], y_development.iloc[train_indices], random_state)
                                report_progress(model_name, "fit_completed")
                                report_progress(model_name, "evaluating")
                                row["reduced_metrics"] = list(evaluate(y_development.iloc[val_indices],
                                                                      reduced_model.predict(fold_validation[columns])))
                                del reduced_model
                                row["status"] = "compared"
                        except (ValueError, RuntimeError, MemoryError, TimeoutError, ImportError) as error:
                            row["status"] = "full_fallback"
                            row["reason"] = type(error).__name__
                    row["total_seconds"] = round(time.perf_counter() - fold_started, 4)
                    selection_folds.append(row)
                del fold_model
                report_progress(model_name, "fold_completed")
                mlflow.log_metrics(
                    {
                        f"fold_{fold_number}_MAE": fold_mae,
                        f"fold_{fold_number}_RMSE": fold_rmse,
                        f"fold_{fold_number}_MAPE": fold_mape,
                    }
                )

            model_selection = None
            if selecting:
                model_selection = selection_summary(model_name, selection_config, selection_folds,
                    list(X_development.columns), selection_train_end=selection_folds[-1]["train_end"],
                    reused=bool(cached_groups))
                if cached_groups:
                    model_selection["selection_train_end"] = selection_config["profiles"][MODEL_KEYS[model_name]]["selection_train_end"]
                if model_selection["mode"] == "reduced":
                    fold_metrics = [row["reduced_metrics"] for row in selection_folds]
            mae = float(np.mean([item[0] for item in fold_metrics]))
            rmse = float(np.mean([item[1] for item in fold_metrics]))
            mape = float(np.mean([item[2] for item in fold_metrics]))

            print(
                f"\n{model_name}: "
                f"CV MAE={mae:.2f}, CV RMSE={rmse:.2f}, "
                f"CV MAPE={mape:.2f}%"
            )

            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "model_role": model_role,
                    "data_version": data_version,
                    "region_id": str(region_id) if region_id is not None else "",
                    "dataset_id": str(dataset_id) if dataset_id is not None else "",
                }
            )
            mlflow.log_params(
                {
                    "train_start_date": train_start_date,
                    "train_end_date": train_end_date,
                    "random_state": random_state,
                    "cv_splits": cv_splits,
                    "final_test_ratio": final_test_ratio,
                    "data_path": data_path,
                    "model_family": model_family,
                }
            )
            mlflow.log_metrics(
                {
                    "cv_MAE": mae,
                    "cv_RMSE": rmse,
                    "cv_MAPE": mape,
                }
            )

            # MAE is also the production drift metric, so selection uses MAE.
            results.append(
                {
                    "name": model_name,
                    "trainer": trainer,
                    "feature_selection": model_selection,
                    "validation_mae": mae,
                    "validation_rmse": rmse,
                    "validation_mape": mape,
                    "validation_mae_std": float(
                        np.std([item[0] for item in fold_metrics])
                    ),
                }
            )
            set_fold()
            report_progress(model_name, "model_cv_completed")

    best = min(results, key=lambda result: result["validation_mae"])
    model_version = create_model_version(
        models_dir=models_dir,
        metadata={
            "region_id": region_id,
            "dataset_id": dataset_id,
            "model_role": model_role,
        },
    )

    # Retrain the selected algorithm on all development data before the final
    # untouched test evaluation.
    set_fold()
    report_progress(best["name"], "final_fit_started")
    selected_columns = ((best.get("feature_selection") or {}).get("selected_features")
                        or list(X_development.columns))
    start_fit(best["name"], "final")
    best_model = best["trainer"](
        X_development[selected_columns],
        y_development,
        random_state,
    )
    report_progress(best["name"], "fit_completed")
    report_progress(best["name"], "evaluating")
    if selected_columns != list(X_development.columns):
        best_model = wrap_tree_model(best_model, list(X_development.columns), selected_columns)
    test_predictions = best_model.predict(X_test)
    test_mae, test_rmse, test_mape = evaluate(y_test, test_predictions)

    print(f"\nBest validation-MAE model: {best['name']}")
    print(
        f"Test metrics: "
        f"MAE={test_mae:.2f}, RMSE={test_rmse:.2f}, MAPE={test_mape:.2f}%"
    )

    # The test score above is final. The model that serves learns the whole window,
    # including the latest hours the test held out (experiment E9: 100% beat 85% in
    # every scenario). Release the scored model first: two forests may not fit in memory.
    del best_model
    X_window = window_part.drop(feature_columns, axis=1)
    start_fit(best["name"], "final")
    best_model = best["trainer"](
        X_window[selected_columns],
        window_part[target_column],
        random_state,
    )
    report_progress(best["name"], "fit_completed")
    if selected_columns != list(X_development.columns):
        best_model = wrap_tree_model(best_model, list(X_development.columns), selected_columns)

    os.makedirs(models_dir, exist_ok=True)
    versioned_model_path = os.path.join(models_dir, f"{model_version}.pkl")
    joblib.dump(best_model, output_model_path)
    joblib.dump(best_model, versioned_model_path)
    compatibility_file = None
    from src.training_progress import enabled as progress_enabled
    if progress_enabled():
        compatibility_file = os.path.join(models_dir, f"{model_version}_compatibility.npz")
        np.savez_compressed(compatibility_file, X=X_test.iloc[:4].to_numpy(dtype=np.float64),
                            columns=np.asarray(X_test.columns, dtype=str),
                            expected=np.asarray(best_model.predict(X_test.iloc[:4])))

    report_progress(best["name"], "explaining")
    shap_report = explain_saved_model(
        best_model, X_development,
        model_name=best["name"], model_path=versioned_model_path,
        output_path=os.path.join(models_dir, f"{model_version}_shap.json"),
        timestamps=development_part["date_time"], config=shap_config, output_units=target_column,
        context={"region_id": str(region_id) if region_id is not None else None,
                 "dataset_id": str(dataset_id) if dataset_id is not None else None,
                 "train_start_date": str(train_start_date), "train_end_date": str(train_end_date),
                 "model_version": model_version, "model_family": model_family,
                 "training_run_id": str(training_run_id) if training_run_id is not None else None},
    )

    model_info = {
        "best_model_name": best["name"],
        "model_family": model_family,
        "model_version": model_version,
        "model_role": model_role,
        "region_id": str(region_id) if region_id is not None else None,
        "dataset_id": str(dataset_id) if dataset_id is not None else None,
        "data_path": data_path,
        "data_version": data_version,
        "train_start_date": train_start_date,
        "train_end_date": train_end_date,
        "production_start_at": (
            production_start_at.isoformat()
            if production_start_at is not None
            else None
        ),
        "production_end_at": (
            production_end_at.isoformat()
            if production_end_at is not None
            else None
        ),
        "selection_cv_mae": float(best["validation_mae"]),
        "validation_MAE": round(float(best["validation_mae"]), 4),
        "validation_MAE_std": round(float(best["validation_mae_std"]), 4),
        "validation_RMSE": round(float(best["validation_rmse"]), 4),
        "validation_MAPE": round(float(best["validation_mape"]), 4),
        "cv_splits": int(cv_splits),
        "final_test_ratio": float(final_test_ratio),
        # test_* comes from the model fitted on development; model_file learnt the whole window.
        "final_fit": {"window": "development_and_test", "rows": int(len(X_window)),
                      "development_rows": int(len(X_development))},
        "split_policy": {
            "mode": "dynamic_training_window",
            "cv_method": "expanding_window",
            "cv_splits": int(cv_splits),
            "shuffle": False,
            "train_start_date": str(train_start_date),
            "train_end_date": str(train_end_date),
            "development_start": development_part["date_time"].min().isoformat(),
            "development_end": development_part["date_time"].max().isoformat(),
            "final_test_start": test_part["date_time"].min().isoformat(),
            "final_test_end": test_part["date_time"].max().isoformat(),
            "final_test_ratio": float(final_test_ratio),
        },
        "test_MAE": round(float(test_mae), 4),
        "test_RMSE": round(float(test_rmse), 4),
        "test_MAPE": round(float(test_mape), 4),
        "random_state": int(random_state),
        "saved_at": datetime.now().isoformat(),
        "model_file": output_model_path,
        "versioned_model_file": versioned_model_path,
        **({"compatibility_file": compatibility_file} if compatibility_file else {}),
        "shap_report": shap_report,
        "model_input_features": list(selected_columns),
        "shap_reports": {best["name"]: {**shap_report, "input_features": list(selected_columns)}},
        **({"feature_selection_result": best["feature_selection"],
            "feature_profiles": {MODEL_KEYS[result["name"]]: result["feature_selection"] for result in results}}
           if selecting else {}),
        "model_comparison": [
            {
                "model_name": result["name"],
                "best_model_name": result["name"],
                "model_family": model_family,
                "validation_MAE": round(float(result["validation_mae"]), 4),
                "validation_MAE_std": round(float(result["validation_mae_std"]), 4),
                "validation_RMSE": round(float(result["validation_rmse"]), 4),
                "validation_MAPE": round(float(result["validation_mape"]), 4),
                "test_MAE": (
                    round(float(test_mae), 4)
                    if result["name"] == best["name"]
                    else None
                ),
                "test_RMSE": (
                    round(float(test_rmse), 4)
                    if result["name"] == best["name"]
                    else None
                ),
                "test_MAPE": (
                    round(float(test_mape), 4)
                    if result["name"] == best["name"]
                    else None
                ),
                "benchmark_only": False,
                "inference_supported": True,
                "selected": result["name"] == best["name"],
            }
            for result in results
        ],
    }
    selected_mlflow_run_id = None
    selected_mlflow_model_uri = None
    with mlflow.start_run(run_name=f"{model_role}_selected_model") as selected_run:
        selected_mlflow_run_id = _get_run_id(selected_run)
        if selected_mlflow_run_id:
            selected_mlflow_model_uri = (
                f"runs:/{selected_mlflow_run_id}/{os.path.basename(output_model_path)}"
            )
        model_info.update(
            {
                "mlflow_run_id": selected_mlflow_run_id,
                "mlflow_model_uri": selected_mlflow_model_uri,
            }
        )
        save_model_info(model_info, output_info_path)
        mlflow.log_input(mlflow_dataset, context="training")
        mlflow.set_tags(
            {
                "model_name": best["name"],
                "model_role": model_role,
                "data_version": data_version,
                "model_version": model_version,
                "region_id": str(region_id) if region_id is not None else "",
                "dataset_id": str(dataset_id) if dataset_id is not None else "",
            }
        )
        mlflow.log_metrics(
            {
                "test_MAE": test_mae,
                "test_RMSE": test_rmse,
                "test_MAPE": test_mape,
            }
        )
        mlflow.log_artifact(output_model_path)
        mlflow.log_artifact(output_info_path)
        if shap_report.get("source_report"):
            mlflow.log_artifact(shap_report["source_report"])
        try:
            mlflow.sklearn.log_model(
                best_model,
                artifact_path=best["name"],
            )
            if selected_mlflow_run_id:
                selected_mlflow_model_uri = (
                    f"runs:/{selected_mlflow_run_id}/{best['name']}"
                )
                model_info["mlflow_model_uri"] = selected_mlflow_model_uri
                save_model_info(model_info, output_info_path)
        except Exception as exc:
            print(f"MLflow sklearn model logging skipped: {exc}")

    report_progress(best["name"], "model_evaluated")
    if explain_all_models and shap_config.enabled:
        # Fit/explain other selected algorithms on the same Development window.
        # Only the winning weights are retained/registered. Release it first so
        # this loop never holds two full-data trees in memory at the same time.
        import gc
        import tempfile
        del best_model
        gc.collect()
        for result in results:
            if result["name"] == best["name"]:
                continue
            name = result["name"]
            columns = ((result.get("feature_selection") or {}).get("selected_features")
                       or list(X_development.columns))
            set_fold()
            report_progress(name, "final_fit_started")
            start_fit(name, "final")
            explained_model = result["trainer"](X_development[columns], y_development, random_state)
            report_progress(name, "fit_completed")
            if columns != list(X_development.columns):
                explained_model = wrap_tree_model(explained_model, list(X_development.columns), columns)
            try:
                with tempfile.TemporaryDirectory(prefix="shap-final-", dir=models_dir) as temporary:
                    path = os.path.join(temporary, "explained_model.pkl")
                    joblib.dump(explained_model, path)
                    report_progress(name, "explaining")
                    metadata = explain_saved_model(explained_model, X_development,
                        model_name=name, model_path=path,
                        output_path=os.path.join(models_dir, f"{model_version}_{name}_shap.json"),
                        timestamps=development_part["date_time"], config=shap_config,
                        output_units=target_column,
                        context={"region_id": str(region_id) if region_id is not None else None,
                                 "dataset_id": str(dataset_id) if dataset_id is not None else None,
                                 "training_run_id": str(training_run_id) if training_run_id is not None else None,
                                 "model_version": model_version, "model_family": model_family})
                    model_info["shap_reports"][name] = {**metadata, "input_features": list(columns)}
            finally:
                del explained_model
                gc.collect()
            report_progress(name, "model_evaluated")
        save_model_info(model_info, output_info_path)
        if selected_mlflow_run_id:
            with mlflow.start_run(run_id=selected_mlflow_run_id):
                mlflow.log_artifact(output_info_path)
                for metadata in model_info["shap_reports"].values():
                    if metadata.get("source_report"):
                        mlflow.log_artifact(metadata["source_report"])
    print(f"Model saved: {output_model_path}")
    return model_info
