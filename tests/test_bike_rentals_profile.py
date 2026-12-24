"""The second forecasting problem, bike rentals, on its real data (work 2, 21/12/2026).

``BIKE_RENTALS`` is a registered profile and its dataset is the real UCI Bike Sharing
file converted by ``data/real/build_bike_dataset.py``. The file goes through every step a
traffic dataset takes: dataset check -> prepared hours -> features -> tree CV, LSTM CV and
both kinds of website trees -> forecasts -> Model Quality -> drift -> feature labels.
It is also the first profile with a single text input, so that path is covered here.
Traffic uploads must still be recognised as traffic next to it.
"""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import pandas as pd

from src import problem_profiles
from src.day_ahead_features import DayAheadHistory, input_columns
from src.model_variants import DAY_AHEAD_TREES, WEATHER_CALENDAR_TREES
from src.problem_profiles import BIKE_RENTALS, TRAFFIC

ROOT = Path(__file__).resolve().parents[1]
BIKE_CSV = ROOT / "data" / "real" / "bike-sharing-dc" / "BikeRentals_Washington_DC_2011_2012.csv"
GLASGOW_CSV = ROOT / "data" / "real" / "glasgow" / "TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv"
TRAFFIC_ONLY = {"traffic_volume", "weather_type", "weather_description", "air_pollution_index",
                "rain_p_h", "snow_p_h", "clouds_all", "visibility_in_miles", "dew_point"}
# Training window used by the CV tests: long enough for the week-long lags, short enough to be quick.
TRAIN_START, TRAIN_END = "2011-01-01", "2011-05-01"


class BikeRentalsProfileTests(unittest.TestCase):
    def test_profile_is_registered_and_travels_with_a_training_run(self):
        self.assertIn(BIKE_RENTALS, problem_profiles.registered())
        self.assertIs(problem_profiles.for_contract("bike-rentals-csv/v1"), BIKE_RENTALS)
        stored = json.loads(json.dumps({problem_profiles.CONFIGURATION_KEY: BIKE_RENTALS.to_dict()}))
        self.assertEqual(problem_profiles.resolve(stored, TRAFFIC.contract_version), BIKE_RENTALS)
        self.assertEqual(BIKE_RENTALS.categorical_features, ("weather_situation",))
        self.assertEqual(BIKE_RENTALS.label("rentals_history_value"), "Past bike rentals")

    def test_uploads_are_told_apart_by_their_columns(self):
        bike_header = pd.read_csv(BIKE_CSV, nrows=0).columns
        traffic_header = pd.read_csv(GLASGOW_CSV, nrows=0).columns
        self.assertIs(problem_profiles.match_columns(bike_header), BIKE_RENTALS)
        self.assertIs(problem_profiles.match_columns(traffic_header), TRAFFIC)
        # A traffic file missing columns is still explained as a traffic file, even though it
        # shares temperature, humidity and wind_speed with the bike profile.
        broken = [column for column in traffic_header if column not in {"traffic_volume", "weather_type"}]
        self.assertIsNone(problem_profiles.match_columns(broken))
        self.assertIs(problem_profiles.closest(broken), TRAFFIC)


class BikeRentalsBuilderTests(unittest.TestCase):
    def test_committed_csv_is_rebuilt_byte_for_byte_from_the_source_archive(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_bike_dataset", ROOT / "data/real/build_bike_dataset.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        source = builder.read_source()
        rebuilt = builder.convert(source).to_csv(index=False, lineterminator="\n").encode("utf-8")
        self.assertEqual(rebuilt, BIKE_CSV.read_bytes())
        self.assertEqual(len(source), 17379)
        self.assertNotIn("casual", rebuilt.decode("utf-8").splitlines()[0])


class BikeRentalsEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.time_series_features import create_time_series_features
        from src.time_series_preprocess import prepare_hourly_time_series

        cls.raw = pd.read_csv(BIKE_CSV, keep_default_na=False)
        cls.hourly, cls.audit, cls.report = prepare_hourly_time_series(cls.raw, profile=BIKE_RENTALS)
        cls.features, cls.feature_report = create_time_series_features(cls.hourly, cls.audit, profile=BIKE_RENTALS)

    # ----- dataset check --------------------------------------------------------------
    def test_dataset_check_accepts_the_real_file_and_keeps_regions_to_one_problem(self):
        from backend.app.services.datasets import scan_training_csv
        content = BIKE_CSV.read_bytes()
        problems, report, validation = scan_training_csv(content)
        self.assertEqual(problems, [])
        self.assertEqual(validation.contract_version, BIKE_RENTALS.contract_version)
        self.assertEqual(validation.row_count, 17379)
        problems, _report, validation = scan_training_csv(content, TRAFFIC)
        self.assertIsNone(validation)
        self.assertIn("dataset_problem_mismatch", {problem["code"] for problem in problems})
        problems, _report, validation = scan_training_csv(GLASGOW_CSV.read_bytes(), BIKE_RENTALS)
        self.assertIsNone(validation)
        self.assertIn("dataset_problem_mismatch", {problem["code"] for problem in problems})

        broken = self.raw.copy()
        broken.loc[7, "humidity"] = 140
        problems, _report, validation = scan_training_csv(broken.to_csv(index=False).encode("utf-8"))
        self.assertIsNone(validation)
        self.assertTrue(any("humidity" in json.dumps(problem) for problem in problems))

    # ----- prepared hours (single text input) ------------------------------------------
    def test_missing_hours_are_filled_with_one_observed_weather_situation(self):
        self.assertEqual(list(self.hourly.columns), BIKE_RENTALS.required_columns)
        expected_hours = len(pd.date_range("2011-01-01 00:00", "2012-12-31 23:00", freq="h"))
        self.assertEqual(len(self.hourly), expected_hours)
        self.assertFalse(self.hourly[BIKE_RENTALS.required_columns].isna().any().any())
        filled = self.audit[~self.audit["target_observed"]]
        self.assertEqual(len(filled), expected_hours - 17379)
        filled_rows = self.hourly[self.hourly.date_time.isin(filled.date_time)]
        self.assertTrue(set(filled_rows["weather_situation"]) <= set(self.raw["weather_situation"]))
        self.assertTrue((filled_rows["humidity"] == filled_rows["humidity"].round()).all())
        # Observed hours keep the source values.
        raw = self.raw.assign(date_time=pd.to_datetime(self.raw["date_time"]))
        observed = self.hourly.merge(raw, on="date_time", suffixes=("", "_raw"))
        self.assertEqual(len(observed), 17379)
        self.assertTrue((observed["rentals"] == observed["rentals_raw"]).all())

    def test_features_are_named_after_rentals(self):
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
                train_start_date=TRAIN_START, train_end_date=TRAIN_END, verbose=0,
                shap_config={"enabled": False}, problem_profile=BIKE_RENTALS, **extra)

    def test_tree_cross_validation_trains_on_rentals(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.run_cv("RandomForest", directory)
        self.assertTrue(math.isfinite(report["final_test_metrics"]["MAE"]))
        self.assertFalse(set(report.get("feature_columns", [])) & TRAFFIC_ONLY)

    def test_lstm_cross_validation_trains_on_rentals(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.run_cv("LSTM", directory, sequence_length=24, max_epochs=1, batch_size=256)
            preprocessors = joblib.load(report["preprocessor_path"])
        self.assertTrue(math.isfinite(report["final_test_metrics"]["MAE"]))
        self.assertEqual(preprocessors["categorical_column"], "weather_situation")
        self.assertIn("rentals_history_value", preprocessors["numeric_feature_names"])

    # ----- forecasts, Model Quality and labels -----------------------------------------
    def trained_tree(self, model_family):
        from src import pipeline
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(patch.object(pipeline, "mlflow", pipeline._NullMLflow()))
            stack.enter_context(patch.object(pipeline, "explain_saved_model", return_value={"status": "disabled"}))
            info = pipeline.run_pipeline(TRAIN_START, TRAIN_END, data_path=str(BIKE_CSV), data_audit_path="",
                                         artifact_root=directory, cv_splits=2,
                                         selected_models=["random_forest_lag"], problem_profile=BIKE_RENTALS,
                                         model_family=model_family)
            return info, joblib.load(info["model_file"])

    def replayed(self, model, model_family, rows):
        """The points Model Quality scores, and the words it shows, for a run of this problem."""
        from backend.app.services import model_quality, predictions
        training = SimpleNamespace(configuration_json={"model_family": model_family,
                                                       problem_profiles.CONFIGURATION_KEY: BIKE_RENTALS.to_dict()})
        dataset = SimpleNamespace(contract_version=BIKE_RENTALS.contract_version)
        with patch.object(predictions, "_load_model", return_value=model), \
                patch.object(predictions, "day_ahead_history",
                             side_effect=lambda *_args: DayAheadHistory.from_rows(self.raw, BIKE_RENTALS)):
            points = model_quality._predict_points(SimpleNamespace(), training, dataset, rows)
        return points, predictions.problem_display(predictions.run_problem(training, dataset))

    def test_weather_calendar_trees_train_forecast_and_replay(self):
        from src.inference import prepare_frame

        info, model = self.trained_tree(WEATHER_CALENDAR_TREES)
        self.assertTrue(math.isfinite(info["test_MAE"]))
        names = list(model.feature_names_in_)
        # One-hot keeps every situation but the first ("Clear", the reference), as for traffic.
        self.assertIn("weather_situation_Mist", names)
        self.assertFalse(set(names) & TRAFFIC_ONLY)

        rows = self.hourly[self.hourly.date_time >= "2011-06-01"].head(48).copy()
        frame = prepare_frame(rows.drop(columns="rentals").to_dict("records"), model, profile=BIKE_RENTALS)
        self.assertEqual(list(frame.columns), names)
        self.assertEqual(len(model.predict(frame)), 48)

        points, display = self.replayed(model, WEATHER_CALENDAR_TREES, rows)
        self.assertEqual(len(points), 48)
        self.assertEqual(display["unit"], "rentals/hour")

    def test_day_ahead_trees_train_forecast_and_replay(self):
        info, model = self.trained_tree(DAY_AHEAD_TREES)
        # The window starts with the file, so the first 14 days only serve as history.
        self.assertEqual(info["model_family"], "tree_day_ahead")
        self.assertEqual(list(model.feature_names_in_), input_columns(BIKE_RENTALS))
        self.assertIn("feels_like_temperature_last_before_day", model.feature_names_in_)

        rows = self.hourly[(self.hourly.date_time >= "2011-05-02") & (self.hourly.date_time < "2011-05-16")]
        points, display = self.replayed(model, DAY_AHEAD_TREES, rows)
        self.assertEqual(len(points), 14 * 24)
        self.assertEqual(display["unit"], "rentals/hour")
        # Two weeks the model never saw: better than repeating the same hour of the week before.
        actual = self.hourly.set_index("date_time")["rentals"].astype(float)
        errors = pd.DataFrame({"model": pd.Series(points), "actual": actual, "week": actual.shift(168)}).dropna()
        self.assertEqual(len(errors), 14 * 24)
        self.assertLess((errors["model"] - errors["actual"]).abs().mean(),
                        (errors["week"] - errors["actual"]).abs().mean())

    def test_next_hour_rows_and_feature_labels_follow_the_profile(self):
        from backend.app.services.feature_importance import grouped_features, raw_feature_is_used
        from src.time_series_inference import TargetHistory, build_next_hour_feature_row

        history = TargetHistory.from_dataframe(self.hourly.merge(self.audit[["date_time", "target_observed"]]),
                                               BIKE_RENTALS)
        last = self.hourly.iloc[-1]
        exogenous = {column: last[column] for column in BIKE_RENTALS.exogenous_columns}
        row = build_next_hour_feature_row(pd.Timestamp(last.date_time) + pd.Timedelta(hours=1), exogenous, history)
        self.assertEqual(row["rentals_lag_1h"].iloc[0], last["rentals"])

        groups = grouped_features([
            {"feature": "feels_like_temperature", "mean_abs_shap": 3.0},
            {"feature": "weather_situation_Mist", "mean_abs_shap": 2.0},
            {"feature": "rentals_history_value", "mean_abs_shap": 1.0},
        ], BIKE_RENTALS)
        self.assertEqual({group["label"] for group in groups},
                         {"Feels-like temperature", "Weather conditions", "Past bike rentals"})
        self.assertTrue(raw_feature_is_used("weather_situation", ["weather_situation_Clear"], BIKE_RENTALS))

    # ----- drift and the prepared-hours cache ------------------------------------------
    def test_drift_reads_rentals_and_the_bike_inputs(self):
        from src.feature_drift import calculate_feature_drift, calculate_traffic_drift
        reference = self.hourly[(self.hourly.date_time >= "2012-06-01") & (self.hourly.date_time < "2012-06-08")]
        current = self.hourly[(self.hourly.date_time >= "2012-06-08") & (self.hourly.date_time < "2012-06-15")].copy()
        stable = calculate_traffic_drift(reference, current, column="rentals")
        self.assertEqual(stable["column"], "rentals")
        current["rentals"] = (current["rentals"] * 0.3).round()
        self.assertTrue(calculate_traffic_drift(reference, current, column="rentals")["drift"])
        features = calculate_feature_drift(reference, current, excluded_columns={"date_time", "rentals"})
        self.assertEqual(set(features["features"]), set(BIKE_RENTALS.exogenous_columns))

    def test_prepared_hours_are_cached_apart_from_traffic(self):
        from backend.app.services import prepared_data
        self.assertNotEqual(prepared_data.fingerprint(BIKE_RENTALS), prepared_data.FINGERPRINT)
        self.assertNotEqual(prepared_data.fingerprint(BIKE_RENTALS), prepared_data.fingerprint(TRAFFIC))

    def test_dashboard_levels_are_display_only(self):
        """Profiles copied into runs before the levels existed are still the same problem."""
        from backend.app.services import prepared_data
        stored = json.loads(json.dumps(TRAFFIC.to_dict()))
        del stored["levels"]
        older = problem_profiles.ProblemProfile.from_dict(stored)
        self.assertEqual(older.levels, ())
        self.assertEqual(older, TRAFFIC)
        self.assertEqual(hash(older), hash(TRAFFIC))
        self.assertEqual(prepared_data.fingerprint(older), prepared_data.FINGERPRINT)
        self.assertEqual(TRAFFIC.display()["levels"], [1800, 3600, 5200])
        self.assertEqual(BIKE_RENTALS.display(), {
            "key": "bike_rentals", "title": "Bike rentals", "contract_version": "bike-rentals-csv/v1",
            "target_column": "rentals", "target_label": "Bike rentals", "unit": "rentals/hour",
            "unit_short": "rentals", "levels": [50, 150, 320]})
        # The levels were chosen to split the real DC hours like traffic on I-94 (29/23/28/20%).
        rentals = pd.read_csv(BIKE_CSV, usecols=["rentals"])["rentals"]
        low, middle, high = BIKE_RENTALS.levels
        shares = [(rentals < low).mean(), ((rentals >= low) & (rentals < middle)).mean(),
                  ((rentals >= middle) & (rentals < high)).mean(), (rentals >= high).mean()]
        for share, expected in zip(shares, (0.293, 0.227, 0.280, 0.200)):
            self.assertAlmostEqual(share, expected, delta=0.02)
        for levels in ((100, 50, 320), (50, 150), (50, 50, 320)):
            with self.assertRaises(ValueError):
                problem_profiles.ProblemProfile.from_dict({**BIKE_RENTALS.to_dict(), "levels": levels})

    def test_dataset_check_report_carries_the_problem_words(self):
        from backend.app.services.datasets import scan_training_csv
        problems, report, _ = scan_training_csv(BIKE_CSV.read_bytes())
        self.assertEqual(problems, [])
        self.assertEqual(report["problem_display"], BIKE_RENTALS.display())


if __name__ == "__main__":
    unittest.main()
