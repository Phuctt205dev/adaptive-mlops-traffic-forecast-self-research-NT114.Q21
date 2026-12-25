"""Train, score and save an LSTM or GRU that forecasts a whole day (experiment E11).

The trees in src/pipeline.py and the networks here answer the same question and are scored on
the same hours: the same recorded hours of the window, the same cross-validation folds, the same
final test (src/training_splits.py). A network that is scored on a day learned nothing from
00:00 of that day on. A saved LSTM then learns the whole window, like the trees (E9); a saved
GRU is the one that was scored (see SERVED_NETWORK_LEARNS_THE_WHOLE_WINDOW).
"""
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

from src.day_ahead_features import HOURS, DayAheadHistory, input_columns
from src.day_ahead_networks import DayAheadNetwork, day_values, forecasts, learn_scales, level_column, ordinary_days, scaled_steps
from src.feature_selection import (MODEL_KEYS, columns_for_groups, guard_quality_holdout, rank_training_features,
                                   reusable_groups, selection_summary)
from src.model_variants import DAY_AHEAD_NETWORKS
from src.preprocess import load_observed_target_data
from src.problem_profiles import DEFAULT_PROFILE, TIME_COLUMN
from src.regression_metrics import calculate_regression_metrics
from src.shap_config import resolve_shap_config
from src.shap_reporting import explain_saved_model, file_sha256
from src.time_series_cross_validation import _metric_summary, _save_joblib, _save_predictions, save_report
from src.time_series_splits import summarize_time_range
from src.training_configuration import NEURAL_BATCH_DAYS, NEURAL_EPOCHS, seed_global_generators
from src.training_progress import enabled as progress_enabled, epoch_callbacks, report as report_progress, set_fold, start_fit
from src.training_splits import cv_folds, split_window

# E11 step 6, on eight retraining days: an LSTM that also learned the last 15% of the window, the test
# hours, forecast the next four weeks better on 7 of them. A GRU did on 5, and the rule asked for 6.
SERVED_NETWORK_LEARNS_THE_WHOLE_WINDOW = {"LSTM": True, "GRU": False}


def fit_network(model_name, rows, target, inputs, *, level, random_state=42, epochs=NEURAL_EPOCHS, batch_days=NEURAL_BATCH_DAYS,
                purpose="final"):
    """A network that learned these whole days. ``target`` is NaN for the hours that were not recorded."""
    from tensorflow import keras

    from src.models.recurrent import build_day_network
    from src.neural_utils import configure_reproducibility

    keras.backend.clear_session()
    configure_reproducibility(random_state)
    target = np.asarray(target, dtype=float).reshape(-1, HOURS)
    taught = ~np.isnan(target).all(axis=1)            # a day without one recorded hour teaches nothing
    rows, target = rows[taught.repeat(HOURS)], target[taught]
    taught = ordinary_days(rows, target, level)
    rows, target = rows[taught.repeat(HOURS)], target[taught]
    values, names = day_values(rows, inputs)
    scales = learn_scales(values, names, target, inputs, level)
    steps, size = scaled_steps(values, scales)
    answers = (target / size[..., 0] - scales["target_mean"]) / scales["target_spread"]
    recorded = ~np.isnan(answers)
    model = build_day_network(model_name, len(names), updates=epochs * int(np.ceil(len(steps) / batch_days)))
    start_fit(model_name, purpose)
    model.fit(steps.astype(np.float32), np.where(recorded, answers, 0)[..., None].astype(np.float32),
              sample_weight=recorded.astype(np.float32), epochs=epochs, batch_size=batch_days, verbose=0,
              callbacks=epoch_callbacks(model_name, epochs))
    return DayAheadNetwork(model, scales)


def explained_model(network):
    """The whole forecast as one Keras model, from the inputs to one hour in the units of the target.

    The last number of each step marks the hour that is asked for. SHAP explains one answer at a
    time, and this way the hour is one of the inputs it can credit, as it is for a tree.
    """
    from tensorflow import keras

    asked_steps = keras.Input((HOURS, len(network.scales["names"]) + 1), name="day_and_asked_hour")
    steps, level = scaled_steps(asked_steps[..., :-1], network.scales, keras.ops)
    day = forecasts(network.model(steps), level, network.scales)
    asked = keras.ops.sum(day * asked_steps[..., -1:], axis=1, keepdims=True)
    # SHAP takes the output of the last layer for the output of the model, so the model ends in one.
    return keras.Model(asked_steps, keras.layers.Flatten()(asked), name="one_hour_forecast")


class AskedHours:
    """What ``explained_model`` reads for each of these hours, built only for the hours SHAP picks."""

    def __init__(self, days, hours, inputs):
        self.days, self.hours, self.inputs = days, pd.DatetimeIndex(hours), list(inputs)

    def __len__(self):
        return len(self.hours)

    def __getitem__(self, positions):
        hours = self.hours[positions]
        rows = pd.concat([self.days.loc[day:day + pd.Timedelta(hours=HOURS - 1)] for day in hours.normalize()])
        asked = (np.arange(HOURS) == hours.hour.to_numpy()[:, None]).astype(float)
        return np.concatenate([day_values(rows, self.inputs)[0], asked[..., None]], axis=-1).astype(np.float32)


class _Window:
    """The days and hours of one training window, and what a network may learn from them."""

    def __init__(self, data_path, start, end, final_test_ratio, profile):
        days = DayAheadHistory.from_rows(load_observed_target_data(data_path), profile).training_days()
        days = days.set_index(TIME_COLUMN, drop=False)
        self.target, self.inputs, self.bound = profile.target_column, input_columns(profile), profile.bound_target
        recorded = days[days[self.target].notna()]
        self.later = recorded[recorded.index >= end]
        self.hours = recorded[(recorded.index >= start) & (recorded.index < end)].reset_index(drop=True)
        if len(self.hours) < 7:
            raise ValueError("No training data exists in the requested date range.")
        self.development, self.test, _whole = split_window(self.hours, final_test_ratio, day_ahead=True)
        # Whole days for the networks; hours outside the window keep no target, so nothing is learned from them.
        self.days = days[(days.index >= start.normalize()) & (days.index < end.ceil("D"))].copy()
        self.days.loc[(self.days.index < start) | (self.days.index >= end), self.target] = np.nan

    def before(self, moment):
        """Everything a network that forecasts the day of ``moment`` may learn."""
        return self.days[self.days.index < pd.Timestamp(moment).normalize()]

    def forecast(self, network, hours):
        """The forecasts of these recorded hours, each day as a whole at its own 00:00, bounded like the served ones."""
        whole = self.days[self.days.index.normalize().isin(hours[TIME_COLUMN].dt.normalize())]
        values = pd.Series(network.predict(whole), index=whole.index)[hours[TIME_COLUMN]]
        return values.map(self.bound).to_numpy()


def _three(metrics):
    return [metrics[name] for name in ("MAE", "RMSE", "MAPE")]


def _ranked_groups(network, days, hours, inputs, level, shap_config, retain_share):
    """The inputs that carry most of the forecast of these training hours, always with the level it is scaled by."""
    groups = rank_training_features(explained_model(network), AskedHours(days, hours, inputs),
                                    [*network.scales["names"], "hour"], sequence=True, by_input=True,
                                    shap_config=resolve_shap_config(shap_config), retain_share=retain_share)
    return groups if level in groups else [*groups, level]


def train_day_ahead_network(model_name, data_path, *, train_start_date, train_end_date, output_directory, result_directory,
                            cv_splits=3, epochs=NEURAL_EPOCHS, batch_days=NEURAL_BATCH_DAYS, random_state=42, final_test_ratio=0.15,
                            problem_profile=None, shap_config=None, shap_context=None, feature_selection=None,
                            mlflow_tracking_uri=None, experiment_name=None, mlflow_dataset_name=None,
                            mlflow_dataset_source=None):
    """Cross-validate, test and save one network; the report has the layout of the older LSTM and GRU training."""
    seed_global_generators(random_state)
    profile = problem_profile or DEFAULT_PROFILE
    window = _Window(data_path, pd.Timestamp(train_start_date), pd.Timestamp(train_end_date), final_test_ratio, profile)
    target, level, every_input = window.target, level_column(profile), window.inputs
    selection = guard_quality_holdout(feature_selection, window.test[TIME_COLUMN].min())
    selecting, cached, compared, folds = selection.get("enabled", False), None, [], []

    def learn(rows, inputs, purpose):
        began = time.perf_counter()
        network = fit_network(model_name, rows, rows[target], inputs, level=level, random_state=random_state,
                              epochs=epochs, batch_days=batch_days, purpose=purpose)
        return network, time.perf_counter() - began

    def score(network, hours):
        report_progress(model_name, "evaluating")
        return calculate_regression_metrics(hours[target], window.forecast(network, hours))

    for number, (train, validation) in enumerate(cv_folds(window.development[TIME_COLUMN], cv_splits, day_ahead=True), start=1):
        set_fold(number, cv_splits)
        report_progress(model_name, "fold_started")
        began = time.perf_counter()
        learned, scored = window.development.iloc[train], window.development.iloc[validation]
        rows = window.before(scored[TIME_COLUMN].iloc[0])
        if selecting and number == 1:
            cached = reusable_groups(selection, model_name, every_input, learned[TIME_COLUMN].iloc[-1])
        network, seconds = learn(rows, columns_for_groups(every_input, cached) if cached else every_input,
                                 "cv_reused" if cached else "cv_full")
        metrics = score(network, scored)
        if selecting:
            row = {"train_end": str(learned[TIME_COLUMN].iloc[-1]), "validation_start": str(scored[TIME_COLUMN].iloc[0]),
                   "selected_groups": cached, "status": "reused" if cached else "full",
                   "full_metrics": None if cached else _three(metrics), "reduced_metrics": _three(metrics) if cached else None,
                   "reduced_validation_metrics": metrics if cached else None}
            if not cached:
                try:
                    report_progress(model_name, "explaining")
                    row["selected_groups"] = _ranked_groups(network, rows, learned[TIME_COLUMN], every_input, level,
                                                            shap_config, selection.get("retain_share", .95))
                    fewer = columns_for_groups(every_input, row["selected_groups"])
                    if len(fewer) < len(every_input):
                        reduced, more_seconds = learn(rows, fewer, "cv_reduced")
                        row["reduced_validation_metrics"] = score(reduced, scored)
                        row["reduced_metrics"], row["status"] = _three(row["reduced_validation_metrics"]), "compared"
                        seconds += more_seconds
                except (ValueError, RuntimeError, MemoryError, TimeoutError, ImportError) as error:
                    row["status"], row["reason"] = "full_fallback", type(error).__name__
            row["total_seconds"] = round(time.perf_counter() - began, 4)
            compared.append(row)
        folds.append({"fold": number, "train": summarize_time_range(learned), "validation": summarize_time_range(scored),
                      "validation_metrics": metrics, "epochs_trained": int(epochs), "training_seconds": round(seconds, 4)})
        report_progress(model_name, "fold_completed")

    inputs, chosen = every_input, None
    if selecting:
        chosen = selection_summary(model_name, selection, compared, every_input,
                                   selection_train_end=compared[-1]["train_end"], reused=bool(cached))
        if cached:
            chosen["selection_train_end"] = selection["profiles"][MODEL_KEYS[model_name]]["selection_train_end"]
        inputs = chosen["selected_features"]
        if chosen["mode"] == "reduced":
            for fold, row in zip(folds, compared):
                fold["validation_metrics"] = row["reduced_validation_metrics"]
    set_fold()
    report_progress(model_name, "model_cv_completed")
    report_progress(model_name, "final_fit_started")

    # The test score comes from a network that never saw the test days.
    network, seconds = learn(window.before(window.test[TIME_COLUMN].min()), inputs, "final")
    test_forecasts = window.forecast(network, window.test)
    report_progress(model_name, "evaluating")
    test_metrics = calculate_regression_metrics(window.test[target], test_forecasts)
    whole_window = SERVED_NETWORK_LEARNS_THE_WHOLE_WINDOW[model_name]
    if whole_window:
        network, more_seconds = learn(window.days, inputs, "final")
        seconds += more_seconds

    variant = model_name.lower()
    paths = {"model_path": os.path.join(output_directory, f"{variant}_final.keras"),
             "preprocessor_path": os.path.join(output_directory, f"{variant}_preprocessors.pkl"),
             "report_path": os.path.join(result_directory, f"{variant}_report.json"),
             "folds_path": os.path.join(result_directory, f"{variant}_folds.csv"),
             "predictions_path": os.path.join(result_directory, f"{variant}_final_test_predictions.csv")}
    os.makedirs(output_directory, exist_ok=True)
    unfinished = paths["model_path"].replace(".keras", ".tmp.keras")
    network.model.save(unfinished)
    os.replace(unfinished, paths["model_path"])
    _save_joblib(network.scales, paths["preprocessor_path"])
    _save_predictions(window.test[TIME_COLUMN], window.test[target], test_forecasts, paths["predictions_path"])
    if progress_enabled():
        # One day for the worker to check that it reads the saved files the same way.
        paths["compatibility_file"] = paths["model_path"] + ".compatibility.npz"
        sample = window.days[inputs].iloc[-HOURS:]
        np.savez_compressed(paths["compatibility_file"], X=sample.to_numpy(dtype=np.float64),
                            columns=np.asarray(inputs, dtype=str), expected=network.predict(sample))

    report_progress(model_name, "explaining")
    shap_report = explain_saved_model(
        explained_model(network), AskedHours(window.days, window.development[TIME_COLUMN], inputs),
        model_name=model_name, model_path=paths["model_path"], output_path=f"{paths['model_path']}.shap.json",
        sequence=True, value_inputs=[*network.scales["names"], "hour"], config=resolve_shap_config(shap_config),
        context={**(shap_context or {}), "train_start_date": str(train_start_date), "train_end_date": str(train_end_date),
                 "model_family": DAY_AHEAD_NETWORKS, "preprocessor_sha256": file_sha256(paths["preprocessor_path"])},
        timestamps=window.development[TIME_COLUMN], output_units=target)

    development, test = summarize_time_range(window.development), summarize_time_range(window.test)
    later = summarize_time_range(window.later)
    report = {
        "created_at": datetime.now().isoformat(), "model": model_name, "variant": variant, "family": DAY_AHEAD_NETWORKS,
        "selection_metric": "cross_validation_mean_MAE",
        "split_policy": {
            "cv_method": "expanding_window", "cv_splits": int(cv_splits), "shuffle": False, "mode": "dynamic_training_window",
            "train_start_date": pd.Timestamp(train_start_date).isoformat(), "train_end_date": pd.Timestamp(train_end_date).isoformat(),
            "development_start": development["start"], "development_end": development["end"],
            "final_test_start": test["start"], "final_test_end": test["end"],
            "production_start": later["start"], "production_end": later["end"], "final_test_ratio": float(final_test_ratio)},
        "production_used_for_training": False, "random_state": int(random_state),
        "training_configuration": {"cv_splits": int(cv_splits), "random_state": int(random_state),
                                   "sequence_length_hours": HOURS, "epochs": int(epochs), "batch_days": int(batch_days)},
        "development": development, "final_test": test, "production_reserved": later,
        "folds": folds, "cv_metrics": _metric_summary(folds), "final_test_metrics": test_metrics,
        "final_training_seconds": round(seconds, 4),
        "final_fit": {"window": "development_and_test" if whole_window else "development",
                      "rows": len(window.hours if whole_window else window.development), "development_rows": len(window.development)},
        **paths, "model_size_bytes": os.path.getsize(paths["model_path"]),
        "shap_report": shap_report, "model_input_features": list(inputs),
        **({"feature_selection_result": chosen} if chosen else {}),
        "artifact_paths": [paths["model_path"], paths["preprocessor_path"],
                           *([shap_report["source_report"]] if shap_report.get("source_report") else [])],
    }
    params = {**report["training_configuration"], "train_start_date": str(train_start_date),
              "train_end_date": str(train_end_date), "final_test_ratio": float(final_test_ratio)}
    return save_report(report, params, window.hours, dataset_name=mlflow_dataset_name, dataset_source=mlflow_dataset_source,
                       tracking_uri=mlflow_tracking_uri, experiment_name=experiment_name)
