"""A second forecasting problem goes the whole way without changing the core (framework, 21/12/2026).

"Toy rentals" exists only in this test: other column names, a target that is not traffic,
two text inputs of its own and generated data. It is registered like a real profile and
then sent through every step a real dataset takes: dataset check -> prepared hours ->
features -> tree CV, LSTM CV and both kinds of website trees -> forecasts -> drift ->
Model Quality -> feature importance labels. If any step still assumed traffic column
names, it would fail here with a missing column.
"""
from contextlib import ExitStack
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src import problem_profiles
from src.day_ahead_features import DayAheadHistory, input_columns, source_column
from src.model_variants import DAY_AHEAD_TREES, WEATHER_CALENDAR_TREES
from src.problem_profiles import NumericColumn, ProblemProfile

TOY = ProblemProfile(
    key="toy_rentals",
    contract_version="toy-rentals-csv/v1",
    target=NumericColumn("rentals", minimum=0),
    numeric_features=(
        NumericColumn("temp", minimum=-30, maximum=50, decimals=1, integer=False),
        NumericColumn("hum", minimum=0, maximum=100),
        NumericColumn("windspeed", minimum=0, maximum=80, decimals=1, integer=False),
    ),
    categorical_features=("weather_kind", "season"),
    encoded_categorical="weather_kind",
    title="Toy bike rentals",
    target_label="Rentals",
    unit="rentals/hour",
    unit_short="rentals",
    history_prefix="rentals",
    feature_labels={"temp": "Temperature", "hum": "Humidity", "weather_kind": "Weather kind"},
)
TRAFFIC_ONLY = {"traffic_volume", "weather_type", "weather_description", "air_pollution_index",
                "rain_p_h", "snow_p_h", "clouds_all", "visibility_in_miles", "dew_point"}


def toy_frame(days=28, seed=5):
    """Hourly rentals with a daily cycle, a 6-hour gap and two repeated hours."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-03-02", periods=days * 24, freq="h")
    hour = times.hour.to_numpy()
    kind = np.where(rng.random(len(times)) < 0.2, "Rainy", "Fair")
    rentals = np.round(120 + 90 * np.sin((hour - 6) * np.pi / 12).clip(0) - 40 * (kind == "Rainy")
                       + rng.normal(0, 5, len(times))).clip(0)
    frame = pd.DataFrame({
        "date_time": times.strftime("%Y-%m-%d %H:%M:%S"),
        "is_holiday": np.where(times.normalize() == pd.Timestamp("2026-03-17"), "St Patrick", "None"),
        "temp": np.round(8 + 6 * np.sin((hour - 9) * np.pi / 12) + rng.normal(0, 1, len(times)), 1),
        "hum": rng.integers(40, 95, len(times)),
        "windspeed": np.round(rng.uniform(0, 30, len(times)), 1),
        "weather_kind": kind,
        "season": np.where(times.day < 20, "Winter", "Spring"),
        "rentals": rentals.astype(int),
    })
    frame = frame.drop(index=range(300, 306))
    return pd.concat([frame, frame.iloc[[100, 200]]]).reset_index(drop=True)


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")


class ToyProblemEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        problem_profiles.register(TOY)
        cls.addClassCleanup(problem_profiles.unregister, TOY.key)
        from src.time_series_features import create_time_series_features
        from src.time_series_preprocess import prepare_hourly_time_series

        cls.raw = toy_frame()
        cls.hourly, cls.audit, cls.report = prepare_hourly_time_series(cls.raw, profile=TOY)
        cls.features, cls.feature_report = create_time_series_features(cls.hourly, cls.audit, profile=TOY)

    # ----- the profile itself --------------------------------------------------------
    def test_profile_round_trips_through_a_training_run_configuration(self):
        stored = json.loads(json.dumps({problem_profiles.CONFIGURATION_KEY: TOY.to_dict()}))
        self.assertEqual(problem_profiles.from_configuration(stored), TOY)
        self.assertEqual(problem_profiles.resolve(stored, "traffic-training-csv/v1"), TOY)
        self.assertEqual(problem_profiles.for_contract(TOY.contract_version), TOY)

    # ----- dataset check --------------------------------------------------------------
    def test_dataset_check_recognises_the_problem_and_keeps_regions_to_one_problem(self):
        from backend.app.services.datasets import scan_training_csv
        raw = toy_frame(days=92)  # The upload rule asks for 90 days.
        problems, report, validation = scan_training_csv(csv_bytes(raw))
        self.assertEqual(problems, [])
        self.assertEqual(validation.contract_version, TOY.contract_version)
        self.assertEqual(report["contract_version"], TOY.contract_version)
        problems, _report, validation = scan_training_csv(csv_bytes(raw), problem_profiles.TRAFFIC)
        self.assertIsNone(validation)
        self.assertIn("dataset_problem_mismatch", {problem["code"] for problem in problems})

        broken = raw.copy()
        broken.loc[5, "hum"] = 140
        problems, _report, validation = scan_training_csv(csv_bytes(broken))
        self.assertIsNone(validation)
        self.assertTrue(any("hum" in json.dumps(problem) for problem in problems))

    # ----- prepared hours and features ---------------------------------------------------
    def test_prepared_hours_fill_gaps_with_the_problem_columns(self):
        self.assertEqual(list(self.hourly.columns), TOY.required_columns)
        self.assertEqual(len(self.hourly), 28 * 24)
        self.assertFalse(self.hourly[TOY.required_columns].isna().any().any())
        filled = self.audit[~self.audit["target_observed"]]
        self.assertEqual(len(filled), 6)
        # A filled hour copies one observed (weather_kind, season) pair, never a mix.
        observed_pairs = set(map(tuple, self.raw[["weather_kind", "season"]].to_numpy()))
        filled_rows = self.hourly[self.hourly.date_time.isin(filled.date_time)]
        self.assertTrue(set(map(tuple, filled_rows[["weather_kind", "season"]].to_numpy())) <= observed_pairs)
        self.assertTrue((filled_rows["hum"] == filled_rows["hum"].round()).all())

    def test_features_are_named_after_the_target(self):
        columns = set(self.features.columns)
        self.assertIn("rentals_lag_1h", columns)
        self.assertIn("rentals_lag_168h", columns)
        self.assertFalse(columns & TRAFFIC_ONLY)
        self.assertFalse(any(column.startswith("traffic") for column in columns))

    # ----- training -----------------------------------------------------------------
    def run_cv(self, model_name, directory, **extra):
        from src import time_series_cross_validation as cv
        with patch.object(cv, "_load_mlflow", return_value=None):
            return cv.run_model_time_series_cross_validation(
                model_name, self.features, self.hourly, self.audit, n_splits=2,
                output_directory=str(Path(directory) / "models"), result_directory=str(Path(directory) / "results"),
                train_start_date="2026-03-02", train_end_date="2026-03-30", verbose=0,
                shap_config={"enabled": False}, problem_profile=TOY, **extra)

    def test_tree_cross_validation_trains_on_the_problem(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.run_cv("RandomForest", directory)
        self.assertTrue(math.isfinite(report["final_test_metrics"]["MAE"]))
        self.assertFalse(set(report.get("feature_columns", [])) & TRAFFIC_ONLY)

    def test_lstm_cross_validation_trains_on_the_problem(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.run_cv("LSTM", directory, sequence_length=24, max_epochs=1, batch_size=64)
            preprocessors = joblib.load(report["preprocessor_path"])
        self.assertTrue(math.isfinite(report["final_test_metrics"]["MAE"]))
        self.assertEqual(preprocessors["categorical_column"], "weather_kind")
        self.assertIn("rentals_history_value", preprocessors["numeric_feature_names"])

    def trained_tree(self, directory, train_start, model_family):
        from src import pipeline
        data_path = Path(directory) / "toy.csv"
        self.raw.to_csv(data_path, index=False)
        with ExitStack() as stack:
            stack.enter_context(patch.object(pipeline, "mlflow", pipeline._NullMLflow()))
            stack.enter_context(patch.object(pipeline, "explain_saved_model", return_value={"status": "disabled"}))
            info = pipeline.run_pipeline(train_start, "2026-03-30", data_path=str(data_path), data_audit_path="",
                                         artifact_root=directory, cv_splits=2, selected_models=["random_forest_lag"],
                                         problem_profile=TOY, model_family=model_family)
        return info, joblib.load(info["model_file"])

    # ----- forecasts, Model Quality and labels -----------------------------------------
    def test_weather_calendar_trees_train_forecast_and_replay(self):
        from backend.app.services import model_quality, predictions
        from src.inference import prepare_frame

        with tempfile.TemporaryDirectory() as directory:
            info, model = self.trained_tree(directory, "2026-03-02", WEATHER_CALENDAR_TREES)
        self.assertTrue(math.isfinite(info["test_MAE"]))
        names = list(model.feature_names_in_)
        self.assertIn("weather_kind_Rainy", names)
        self.assertFalse(any(name.startswith("season") for name in names))

        rows = self.hourly.tail(48).copy()
        frame = prepare_frame(rows.drop(columns="rentals").to_dict("records"), model, profile=TOY)
        self.assertEqual(list(frame.columns), names)
        self.assertEqual(len(model.predict(frame)), 48)

        training = SimpleNamespace(configuration_json={"model_family": "legacy_sklearn",
                                                       problem_profiles.CONFIGURATION_KEY: TOY.to_dict()})
        dataset = SimpleNamespace(contract_version=TOY.contract_version)
        with patch.object(predictions, "_load_model", return_value=model):
            points = model_quality._predict_points(SimpleNamespace(), training, dataset, rows)
        self.assertEqual(len(points), 48)
        self.assertEqual(predictions.problem_display(predictions.run_problem(training, dataset))["unit"],
                         "rentals/hour")

    def test_day_ahead_trees_train_forecast_and_replay(self):
        from backend.app.services import model_quality, predictions

        with tempfile.TemporaryDirectory() as directory:
            info, model = self.trained_tree(directory, "2026-03-16", DAY_AHEAD_TREES)
        self.assertTrue(math.isfinite(info["test_MAE"]))
        names = list(model.feature_names_in_)
        self.assertEqual(names, input_columns(TOY))
        self.assertIn("rentals_lag_24h", names)
        self.assertFalse([name for name in names if name.startswith("traffic")])
        self.assertFalse(set(map(lambda name: source_column(name, TOY), names)) & TRAFFIC_ONLY)

        history = DayAheadHistory.from_rows(self.raw, TOY)
        training = SimpleNamespace(configuration_json={"model_family": DAY_AHEAD_TREES,
                                                       problem_profiles.CONFIGURATION_KEY: TOY.to_dict()})
        dataset = SimpleNamespace(contract_version=TOY.contract_version)
        with patch.object(predictions, "_load_model", return_value=model), \
                patch.object(predictions, "day_ahead_history", return_value=history):
            points = model_quality._predict_points(SimpleNamespace(), training, dataset, self.hourly.tail(48))
        self.assertEqual(len(points), 48)
        self.assertTrue(all(value >= 0 for value in points.values()))

    def test_next_hour_rows_and_feature_labels_follow_the_profile(self):
        from backend.app.services.feature_importance import grouped_features, raw_feature_is_used
        from src.time_series_inference import TargetHistory, build_next_hour_feature_row

        history = TargetHistory.from_dataframe(self.hourly.merge(self.audit[["date_time", "target_observed"]]), TOY)
        last = self.hourly.iloc[-1]
        exogenous = {column: last[column] for column in TOY.exogenous_columns}
        row = build_next_hour_feature_row(pd.Timestamp(last.date_time) + pd.Timedelta(hours=1), exogenous, history)
        self.assertEqual(row["rentals_lag_1h"].iloc[0], last["rentals"])

        groups = grouped_features([
            {"feature": "temp", "mean_abs_shap": 3.0}, {"feature": "weather_kind_Rainy", "mean_abs_shap": 2.0},
            {"feature": "rentals_history_value", "mean_abs_shap": 1.0},
        ], TOY)
        self.assertEqual({group["label"] for group in groups}, {"Temperature", "Weather kind", "Past rentals"})
        self.assertTrue(raw_feature_is_used("weather_kind", ["weather_kind_Fair"]))
        self.assertTrue(raw_feature_is_used("season", ["season_Winter"], TOY))

    # ----- drift and the prepared-hours cache ------------------------------------------
    def test_drift_reads_the_target_and_the_problem_inputs(self):
        from src.feature_drift import calculate_feature_drift, calculate_traffic_drift
        reference, current = self.hourly.iloc[:336], self.hourly.iloc[336:].copy()
        current["rentals"] = current["rentals"] * 0.3
        target = calculate_traffic_drift(reference, current, column="rentals")
        self.assertEqual(target["column"], "rentals")
        self.assertTrue(target["drift"])
        features = calculate_feature_drift(reference, current, excluded_columns={"date_time", "rentals"})
        self.assertEqual(set(features["features"]), set(TOY.exogenous_columns))

    def test_prepared_hours_are_cached_per_problem(self):
        from backend.app.services import prepared_data
        self.assertEqual(prepared_data.fingerprint(problem_profiles.TRAFFIC), prepared_data.FINGERPRINT)
        self.assertNotEqual(prepared_data.fingerprint(TOY), prepared_data.FINGERPRINT)


if __name__ == "__main__":
    unittest.main()
