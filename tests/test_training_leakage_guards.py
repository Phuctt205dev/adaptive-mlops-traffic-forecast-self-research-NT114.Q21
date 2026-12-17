"""Outer validation folds only score models; they never steer a fit.

Neural CV early-stops on an inner tail of each fold's training sequences, the
final refit length comes from those inner tails, and tree models never receive
an eval_set or validation data. The neural tests use stand-in Keras modules, so
no TensorFlow fit runs here.
"""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import time_series_cross_validation as cv
from src.region_training_variants import _prepare_region_time_series_inputs
from tests.test_region_pipeline import make_raw_training_csv
from tests.test_time_series_training import make_feature_data


class SpyRecurrentModel:
    """Records every fit and predict; val_loss is lowest at a fixed epoch."""

    def __init__(self, log, best_epoch=2, epochs=4):
        self.log = log
        self.best_epoch = best_epoch
        self.epochs = epochs

    def fit(self, X, y, **kwargs):
        self.log.append({"call": "fit", "X": X, "y": y, "kwargs": kwargs})
        losses = [1.0 + abs(epoch - self.best_epoch) for epoch in range(1, self.epochs + 1)]
        return SimpleNamespace(history={"val_loss": losses}, epoch=list(range(self.epochs)))

    def predict(self, X, **kwargs):
        self.log.append({"call": "predict", "X": X})
        return np.zeros((len(X), 1))


def fake_keras_modules(log, best_epoch=2):
    keras = SimpleNamespace(backend=SimpleNamespace(clear_session=lambda: None))
    return {
        "tensorflow": SimpleNamespace(keras=keras),
        "src.models.recurrent": SimpleNamespace(
            build_recurrent_model=lambda *args, **kwargs: SpyRecurrentModel(log, best_epoch),
            build_training_callbacks=lambda: [],
        ),
        "src.neural_utils": SimpleNamespace(
            configure_reproducibility=lambda *args: None,
            inverse_scale_predictions=lambda values, scaler: np.asarray(values).reshape(-1),
        ),
    }


def fold_datasets(train_count=20, validation_count=5):
    train_X = np.arange(train_count * 3 * 2, dtype=np.float32).reshape(train_count, 3, 2)
    return {
        "train": {"X": train_X, "y": np.arange(train_count, dtype=np.float32).reshape(-1, 1),
                  "raw_y": np.arange(train_count, dtype=np.float32)},
        "validation": {"X": np.full((validation_count, 3, 2), -999.0, dtype=np.float32),
                       "y": np.full((validation_count, 1), -999.0, dtype=np.float32),
                       "raw_y": np.full(validation_count, 5.0, dtype=np.float32)},
    }


class InnerEarlyStoppingSplitTests(unittest.TestCase):
    def test_split_keeps_order_and_holds_out_the_latest_tenth(self):
        X = np.arange(20).reshape(10, 2)
        y = np.arange(10)
        fit_X, fit_y, (stop_X, stop_y) = cv.inner_early_stopping_split(X, y)
        np.testing.assert_array_equal(fit_y, np.arange(9))
        np.testing.assert_array_equal(stop_y, [9])
        np.testing.assert_array_equal(np.concatenate([fit_X, stop_X]), X)

    def test_split_needs_two_sequences_and_matching_lengths(self):
        with self.assertRaises(ValueError):
            cv.inner_early_stopping_split(np.ones((1, 2)), np.ones(1))
        with self.assertRaises(ValueError):
            cv.inner_early_stopping_split(np.ones((3, 2)), np.ones(2))
        fit_X, _fit_y, (stop_X, _stop_y) = cv.inner_early_stopping_split(np.ones((2, 2)), np.ones(2))
        self.assertEqual((len(fit_X), len(stop_X)), (1, 1))


class NeuralFoldEarlyStoppingTests(unittest.TestCase):
    def run_fold(self, **kwargs):
        log = []
        datasets = fold_datasets()
        with patch.dict(sys.modules, fake_keras_modules(log)), \
                patch.object(cv, "epoch_callbacks", return_value=[]):
            result = cv._train_neural_fold("LSTM", datasets, None, 4, 8, 42, 0, **kwargs)
        return log, datasets, result

    def test_default_fold_never_passes_the_outer_validation_fold_to_fit(self):
        for name in ("LSTM", "GRU"):
            with self.subTest(model=name):
                log, datasets, (metrics, best_epoch, trained, _seconds) = self.run_fold()
                fits = [entry for entry in log if entry["call"] == "fit"]
                self.assertEqual(len(fits), 1)
                stop_X, stop_y = fits[0]["kwargs"]["validation_data"]
                train_X = datasets["train"]["X"]
                outer_X = datasets["validation"]["X"]
                # Early stopping watches the latest 10% of the training sequences.
                np.testing.assert_array_equal(stop_X, train_X[18:])
                np.testing.assert_array_equal(stop_y, datasets["train"]["y"][18:])
                np.testing.assert_array_equal(fits[0]["X"], train_X[:18])
                self.assertTrue(np.shares_memory(stop_X, train_X))
                self.assertFalse(np.shares_memory(stop_X, outer_X))
                self.assertFalse(np.any(stop_X == -999.0))
                self.assertFalse(np.any(fits[0]["X"] == -999.0))
                # The outer fold is used once, to score the stopped model.
                predictions = [entry for entry in log if entry["call"] == "predict"]
                self.assertEqual(len(predictions), 1)
                self.assertIs(predictions[0]["X"], outer_X)
                self.assertEqual(metrics["MAE"], 5.0)
                self.assertEqual((best_epoch, trained), (2, 4))

    def test_feature_selection_fits_also_stop_on_the_inner_tail(self):
        row = {}
        with patch.object(cv, "rank_training_features", return_value=["temperature"]):
            log, datasets, _ = self.run_fold(
                selection_config={"enabled": True}, selection_row=row,
                feature_names=["temperature", "humidity"])
        fits = [entry for entry in log if entry["call"] == "fit"]
        self.assertEqual(len(fits), 2)
        for fit in fits:
            stop_X, _stop_y = fit["kwargs"]["validation_data"]
            self.assertEqual(len(stop_X), 2)
            self.assertFalse(np.any(stop_X == -999.0))
            self.assertFalse(np.any(fit["X"] == -999.0))
        self.assertEqual(row["early_stopping_source"], cv.EARLY_STOPPING_SOURCE)
        self.assertEqual(row["status"], "compared")


class NeuralCrossValidationEarlyStoppingTests(unittest.TestCase):
    def test_every_cv_fit_stops_inside_its_training_period_and_sets_final_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.csv"
            make_raw_training_csv(path, rows=24 * 30)
            prepared = _prepare_region_time_series_inputs(path, tmp, "synthetic", "probe", "lstm")
            built = []
            original_build = cv._build_neural_fold_datasets

            def build(*args, **kwargs):
                datasets, preprocessors = original_build(*args, **kwargs)
                built.append(datasets)
                return datasets, preprocessors

            log = []
            final_result = {"metrics": {"MAE": 1., "RMSE": 1., "MAPE": 1.}, "training_seconds": .01,
                            "model_size_bytes": 1, "preprocessor_path": "pre.pkl",
                            "preprocessor_size_bytes": 1, "shap_report": {"status": "disabled"},
                            "selected_feature_names": []}
            with patch.dict(sys.modules, fake_keras_modules(log, best_epoch=3)), \
                    patch.object(cv, "epoch_callbacks", return_value=[]), \
                    patch.object(cv, "_build_neural_fold_datasets", side_effect=build), \
                    patch.object(cv, "_train_final_neural_model", return_value=final_result) as final:
                report = cv._run_neural_cross_validation(
                    "GRU", prepared["feature_df"], prepared["hourly_df"], prepared["audit_df"],
                    3, 72, 4, 8, 42, str(Path(tmp) / "m.keras"), str(Path(tmp) / "pre.pkl"),
                    str(Path(tmp) / "pred.csv"), 0,
                    train_start_date="2025-01-12", train_end_date="2025-01-30")

            fits = [entry for entry in log if entry["call"] == "fit"]
            self.assertEqual(len(fits), 3)
            self.assertEqual(len(built), 3)
            for fit, datasets in zip(fits, built):
                stop_X, _stop_y = fit["kwargs"]["validation_data"]
                self.assertTrue(np.shares_memory(stop_X, datasets["train"]["X"]))
                self.assertFalse(np.shares_memory(stop_X, datasets["validation"]["X"]))
                self.assertEqual(len(fit["X"]) + len(stop_X), len(datasets["train"]["X"]))
            # Final refit length is the median best epoch of the inner tails.
            self.assertEqual(final.call_args.args[5], 3)
            self.assertEqual(report["final_epochs"], 3)
            self.assertEqual(report["early_stopping_source"], "inner_training_tail")


class TreeFitsGetNoValidationDataTests(unittest.TestCase):
    def test_tree_cv_fits_receive_only_earlier_training_rows(self):
        calls = []

        class SpyPipeline:
            def fit(self, X, y, **kwargs):
                calls.append(("fit", X.index, kwargs))
                return self

            def predict(self, X):
                calls.append(("predict", X.index, {}))
                return np.zeros(len(X))

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(cv, "build_training_pipeline", lambda *a, **k: SpyPipeline()), \
                patch.object(cv, "_save_joblib", return_value=1), \
                patch.object(cv, "explain_saved_model", return_value={"status": "disabled"}):
            cv._run_tree_cross_validation(
                "XGBoost", make_feature_data(), 2, 42, str(Path(tmp) / "m.pkl"), str(Path(tmp) / "p.csv"),
                train_start_date="2024-01-01", train_end_date="2024-01-05")
        fits = [call for call in calls if call[0] == "fit"]
        predictions = [call for call in calls if call[0] == "predict"]
        self.assertEqual(len(fits), 3)  # two folds and the final Development fit
        for (_, fit_index, kwargs), (_, scored_index, _) in zip(fits, predictions):
            self.assertEqual(kwargs, {})
            self.assertLess(fit_index.max(), scored_index.min())
            self.assertFalse(set(fit_index) & set(scored_index))

    def test_boosted_tree_fits_are_called_without_eval_set_or_early_stopping(self):
        from lightgbm import LGBMRegressor
        from xgboost import XGBRegressor
        from src.models import build_autoregressive_model, build_original_model

        seen = []

        def spy(cls):
            original = cls.fit

            def fit(self, X, y, *args, **kwargs):
                seen.append((cls.__name__, args, kwargs))
                return original(self, X, y, *args, **kwargs)
            return fit

        X = pd.DataFrame({"a": np.arange(40, dtype=float), "b": np.arange(40, dtype=float) % 5})
        y = X["a"] * 2 + X["b"]
        with patch.object(XGBRegressor, "fit", spy(XGBRegressor)), \
                patch.object(LGBMRegressor, "fit", spy(LGBMRegressor)), \
                patch.dict("os.environ", {"TRAFFIC_LOCAL_CPU_THREADS": "1"}):
            for builder in (build_original_model, build_autoregressive_model):
                for name in ("XGBoost", "LightGBM"):
                    model = builder(name, 42)
                    model.set_params(n_estimators=3)
                    if name == "LightGBM":
                        model.set_params(min_child_samples=2, verbosity=-1)
                    model.fit(X, y)
                    self.assertIsNone(getattr(model, "early_stopping_rounds", None))
        self.assertEqual(len(seen), 4)
        for name, args, kwargs in seen:
            self.assertEqual((args, kwargs), ((), {}), name)


class GapFillingDoesNotReachModelInputsTests(unittest.TestCase):
    """Gap filling may look up to 35 days ahead (and at other years), but the
    traffic it fills never becomes a label, a lag/rolling input or a sequence
    input. Changing all traffic after a cut-off must leave every model input
    and label before the cut-off unchanged."""

    def test_future_traffic_does_not_change_earlier_features_or_sequences(self):
        from src.sequence_serving import SEQUENCE_CATEGORICAL_COLUMN, SEQUENCE_NUMERIC_COLUMNS, prepare_sequence_source
        from src.time_series_features import create_time_series_features
        from src.time_series_preprocess import prepare_hourly_time_series
        from tests.test_imputation_speedup import gapped_frame

        cutoff_hour = 60 * 24
        # A day-long gap 4 days before the cut-off and short gaps around it.
        frame = gapped_frame(120, ((300, 3), (cutoff_hour - 96, 24), (cutoff_hour - 5, 2), (cutoff_hour + 30, 48)))
        cutoff = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=cutoff_hour)
        changed = frame.copy()
        later = changed["date_time"] >= cutoff
        changed.loc[later, "traffic_volume"] = changed.loc[later, "traffic_volume"] * 3 + 500

        prepared = [prepare_hourly_time_series(data, include_quality_report=False) for data in (frame, changed)]
        hourly = [item[0] for item in prepared]
        gap = (hourly[0]["date_time"] >= cutoff - pd.Timedelta(hours=96)) & (hourly[0]["date_time"] < cutoff)
        # The filled traffic of the earlier gap did look ahead ...
        self.assertFalse(hourly[0].loc[gap, "traffic_volume"].equals(hourly[1].loc[gap, "traffic_volume"]))

        # ... but no tree feature row or label before the cut-off changed.
        features = [create_time_series_features(h, a)[0] for h, a, _report in prepared]
        before = [table[pd.to_datetime(table["date_time"]) < cutoff].reset_index(drop=True) for table in features]
        self.assertGreater(len(before[0]), 1000)
        pd.testing.assert_frame_equal(before[0], before[1], check_exact=True)

        # ... and no sequence input before the cut-off changed.
        columns = [*SEQUENCE_NUMERIC_COLUMNS, SEQUENCE_CATEGORICAL_COLUMN]
        sources = [prepare_sequence_source(h, a) for h, a, _report in prepared]
        earlier = [source.loc[source["date_time"] < cutoff, columns].reset_index(drop=True) for source in sources]
        pd.testing.assert_frame_equal(earlier[0], earlier[1], check_exact=True)


if __name__ == "__main__":
    unittest.main()
