"""run_pipeline with the trees the website trains: a day forecast from its 00:00 (E10, 24/12/2026).

Scores must be honest for that promise: a model scored on a day was fitted on nothing
recorded from 00:00 of that day on, in cross-validation and in the final test. The saved
model then learns the whole window, as before (E9).
"""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from scripts.cloud_training.verify_execution import verify
from src import pipeline
from src.day_ahead_features import DayAheadHistory, input_columns
from src.model_variants import DAY_AHEAD_TREES, WEATHER_CALENDAR_TREES
from src.training_progress import reporting
from src.training_splits import cv_folds
from tests.test_day_ahead_features import dataset

TREES = ("train_random_forest", "train_xgboost", "train_lightgbm")


class DayAheadPipelineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.fitted = []

    def train(self, X, y, seed):
        self.fitted.append((X.copy(), y.copy()))
        return RandomForestRegressor(n_estimators=8, max_depth=8, random_state=seed, n_jobs=1).fit(X, y)

    def run_pipeline(self, frame, start, end, **options):
        path = self.root / "dataset.csv"
        frame.to_csv(path, index=False)
        with ExitStack() as stack:
            stack.enter_context(patch.object(pipeline, "mlflow", pipeline._NullMLflow()))
            for name in TREES:
                stack.enter_context(patch.object(pipeline, name, side_effect=self.train))
            stack.enter_context(patch.object(pipeline, "explain_saved_model", return_value={"status": "disabled"}))
            return pipeline.run_pipeline(start, end, data_path=str(path), data_audit_path="",
                                         artifact_root=str(self.root), **{"cv_splits": 3, "random_state": 5, **options})

    def test_no_scored_model_learns_from_the_day_it_is_scored_on(self):
        frame = dataset(days=50)
        rows = DayAheadHistory.from_rows(frame).training_rows().set_index("date_time")
        start, end = pd.Timestamp("2026-01-15"), pd.Timestamp("2026-02-15")
        window = rows[(rows.index >= start) & (rows.index < end)]
        # Every row is recognised by its target and inputs, so the fits can be placed in time.
        info = self.run_pipeline(frame, "2026-01-15", "2026-02-15", selected_models=["random_forest_lag"])
        self.assertEqual(len(self.fitted), 5)   # three folds, the scored fit, the served fit
        last_hours = []
        for X, y in self.fitted:
            self.assertEqual(list(X.columns), input_columns())
            expected = window.iloc[:len(X)]
            np.testing.assert_array_equal(X.to_numpy(), expected[input_columns()].to_numpy())
            np.testing.assert_array_equal(y.to_numpy(), expected["traffic_volume"].to_numpy())
            last_hours.append(expected.index[-1])
        test_start = pd.Timestamp(info["split_policy"]["final_test_start"])
        self.assertEqual(test_start, pd.Timestamp("2026-02-10 08:00"))   # 112 of 744 hours
        self.assertEqual(last_hours[3], pd.Timestamp("2026-02-09 23:00"))
        self.assertEqual(last_hours[4], pd.Timestamp("2026-02-14 23:00"))   # all of it, after scoring
        self.assertTrue(all(when.hour == 23 for when in last_hours))
        self.assertEqual(info["final_fit"], {"window": "development_and_test", "rows": 744, "development_rows": 624})
        # The reported test error is the one of the forecasts made at 00:00 of each test day.
        scored = RandomForestRegressor(n_estimators=8, max_depth=8, random_state=5, n_jobs=1).fit(
            window.iloc[:624][input_columns()], window.iloc[:624]["traffic_volume"])
        test = window[window.index >= test_start]
        errors = np.abs(scored.predict(test[input_columns()]) - test["traffic_volume"])
        self.assertAlmostEqual(info["test_MAE"], errors.mean(), places=3)

    def test_folds_stop_at_midnight_only_for_the_day_ahead_models(self):
        times = pd.Series(pd.date_range("2026-01-01 03:00", periods=200, freq="h"))
        for (train, validation), (whole, same) in zip(cv_folds(times, 3, True), cv_folds(times, 3, False)):
            np.testing.assert_array_equal(validation, same)
            midnight = times[validation[0]].normalize()
            self.assertEqual(times[train[-1]], midnight - pd.Timedelta(hours=1))
            self.assertEqual(times[whole[-1]], times[validation[0]] - pd.Timedelta(hours=1))
            np.testing.assert_array_equal(train, whole[:len(train)])

    def test_the_saved_model_says_its_family_and_passes_the_worker_check(self):
        with reporting(lambda _event: None):   # as on Kaggle: also saves samples to check the model on the worker
            info = self.run_pipeline(dataset(days=45), "2026-01-15", "2026-02-15", cv_splits=2)
        self.assertEqual(info["model_family"], DAY_AHEAD_TREES)
        self.assertEqual({row["model_family"] for row in info["model_comparison"]}, {DAY_AHEAD_TREES})
        self.assertEqual({row["model_name"] for row in info["model_comparison"]}, {"RandomForest", "XGBoost", "LightGBM"})
        model = joblib.load(info["model_file"])
        self.assertEqual(list(model.feature_names_in_), input_columns())
        item = {key: info[key] for key in ("model_file", "compatibility_file", "model_family")}
        verify([item, {**item, "model_family": WEATHER_CALENDAR_TREES}])   # older models are checked the same way
        with self.assertRaisesRegex(ValueError, "Unsupported model family"):
            verify([{**item, "model_family": "tree_of_another_release"}])
        joblib.dump(RandomForestRegressor(n_estimators=2, random_state=0).fit(
            np.zeros((4, len(input_columns()))) + np.arange(4)[:, None], np.arange(4)), info["model_file"])
        with self.assertRaises(AssertionError):
            verify([item])

    def test_the_automatic_retrain_keeps_every_input(self):
        info = self.run_pipeline(dataset(days=45), "2026-01-15", "2026-02-15", cv_splits=2,
                                 selected_models=["random_forest_lag"],
                                 feature_selection={"enabled": True, "mode": "refresh", "profiles": {}})
        self.assertEqual(info["feature_profiles"]["random_forest_lag"]["mode"], "full")
        self.assertEqual(info["model_input_features"], input_columns())
        self.assertEqual(list(joblib.load(info["model_file"]).feature_names_in_), input_columns())
        self.assertEqual(len(self.fitted), 4)   # two folds, the scored fit, the served fit

    def test_a_window_that_starts_with_the_data_uses_its_first_days_as_history(self):
        info = self.run_pipeline(dataset(days=40), "2026-01-01", "2026-02-10", cv_splits=2,
                                 selected_models=["xgboost_lag"])
        self.assertEqual(info["final_fit"]["rows"], 26 * 24)   # 40 days, the first 14 are only read

    def test_hours_after_the_window_change_nothing(self):
        frame = dataset(days=45)
        later = frame.copy()
        later.loc[pd.to_datetime(later["date_time"]) >= "2026-02-05", "traffic_volume"] = 1.0
        scores = [self.run_pipeline(data, "2026-01-15", "2026-02-05", cv_splits=2,
                                    selected_models=["random_forest_lag"])["test_MAE"] for data in (frame, later)]
        self.assertEqual(scores[0], scores[1])

    def test_too_little_data_and_unknown_families_are_explained(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            self.run_pipeline(dataset(days=17), "2026-01-15", "2026-01-18", cv_splits=5)
        with self.assertRaisesRegex(ValueError, "No training data"):
            self.run_pipeline(dataset(days=14), "2026-01-01", "2026-01-15")
        with self.assertRaisesRegex(ValueError, "neural_sequence"):
            self.run_pipeline(dataset(days=40), "2026-01-15", "2026-02-10", model_family="neural_sequence")


if __name__ == "__main__":
    unittest.main()
