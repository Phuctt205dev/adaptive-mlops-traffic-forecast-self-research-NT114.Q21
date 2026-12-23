import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.schemas.model_version import TrainingRunCreate
from backend.app.services.drift_monitoring import _training_configuration
from src import time_series_cross_validation as cv
from src.time_series_training import build_preprocessor
from src.training_progress import reporting
from tests.test_time_series_training import make_feature_data


class ShapPipelineTests(unittest.TestCase):
    def test_cv_report_transports_shap_and_excludes_final_test_samples(self):
        def tiny_pipeline(model_name, feature_columns, random_state, problem=None):
            return Pipeline([("preprocessor", build_preprocessor(feature_columns)),
                             ("model", RandomForestRegressor(n_estimators=3, random_state=random_state))])
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(cv, "build_training_pipeline", tiny_pipeline), patch.object(cv, "_load_mlflow", return_value=None):
                report = cv.run_model_time_series_cross_validation(
                    "RandomForest", make_feature_data(), n_splits=2,
                    output_directory=str(Path(directory) / "models"),
                    result_directory=str(Path(directory) / "results"),
                    train_start_date="2024-01-01", train_end_date="2024-01-05",
                    shap_config={"max_samples": 3},
                    shap_context={"region_id": "test-region", "dataset_id": "test-dataset"},
                )
            self.assertEqual(report["shap_report"]["status"], "completed")
            path = report["shap_report"]["source_report"]
            self.assertIn(path, report["artifact_paths"])
            explanation = json.loads(Path(path).read_text(encoding="utf-8"))
            self.assertEqual(explanation["context"]["dataset_id"], "test-dataset")
            self.assertLess(max(pd.to_datetime(explanation["sample_target_timestamps"])),
                            pd.Timestamp(report["final_test"]["start"]))

    def test_final_neural_fit_scores_on_development_then_saves_the_whole_window_model(self):
        # No TensorFlow, fitting, dataset download or external services in this test.
        test_X = np.full((2, 3, 2), 999.0)
        test_times = pd.date_range("2025-01-02", periods=2, freq="h")

        def build(source, train_times, validation_times, *args, **kwargs):
            rows = len(train_times)
            scaler = StandardScaler().fit(np.array([[100.0], [200.0 if rows == 6 else 300.0]]))
            X = np.full((rows, 3, 2), float(rows), dtype=np.float32)   # shows which fit it belongs to
            return ({"train": {"X": X, "y": np.ones((rows, 1)), "timestamps": pd.to_datetime(train_times).to_numpy()},
                     "validation": {"X": test_X, "y": np.ones((2, 1)), "raw_y": np.array([100.0, 200.0]),
                                    "timestamps": test_times.to_numpy()}},
                    {"sequence_feature_names": ["hour", "temperature"], "target_scaler": scaler})

        def new_model(name, input_shape):
            model = Mock()
            model.predict.side_effect = lambda X, **kwargs: np.zeros((len(X), 1))
            model.save.side_effect = lambda path: Path(path).write_bytes(b"test model")
            models.append(model)
            return model

        development = pd.DataFrame({"date_time": pd.date_range("2025-01-01", periods=6, freq="h")})
        final_test = pd.DataFrame({"date_time": test_times})
        fake_modules = {
            "tensorflow": SimpleNamespace(keras=SimpleNamespace(backend=SimpleNamespace(clear_session=Mock()))),
            "src.models.recurrent": SimpleNamespace(build_recurrent_model=new_model),
            "src.neural_utils": SimpleNamespace(configure_reproducibility=Mock(),
                inverse_scale_predictions=lambda values, target: target.inverse_transform(values).reshape(-1)),
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, fake_modules):
            for name in ("LSTM", "GRU"):
                models, events = [], []
                with self.subTest(model=name), patch.object(cv, "_build_neural_fold_datasets", side_effect=build), \
                        patch.object(cv, "epoch_callbacks", return_value=[]), reporting(events.append), \
                        patch.object(cv, "explain_saved_model", return_value={"status": "completed"}) as explain:
                    preprocessor_path = str(Path(directory) / f"{name}_preprocessor.pkl")
                    result = cv._train_final_neural_model(
                        name, None, development, final_test, 3, 1, 2, 42, str(Path(directory) / f"{name}.keras"),
                        preprocessor_path, str(Path(directory) / f"{name}_predictions.csv"), 0)
                    scored, served = models
                    # The scored model never saw the test hours; its scaler predicts 150 for them.
                    self.assertEqual(len(scored.fit.call_args.args[0]), 6)
                    self.assertEqual(result["metrics"]["MAE"], 50.0)
                    scored.save.assert_not_called()
                    # The served model learnt all 8 hours, and its own scaler and expected values are saved.
                    self.assertEqual(len(served.fit.call_args.args[0]), 8)
                    self.assertEqual(served.fit.call_args.kwargs["epochs"], scored.fit.call_args.kwargs["epochs"])
                    served.save.assert_called_once()
                    self.assertEqual(joblib.load(preprocessor_path)["target_scaler"].mean_[0], 200.0)
                    with np.load(result["compatibility_file"]) as saved:
                        self.assertEqual(saved["raw_expected"].tolist(), [200.0, 200.0])
                    self.assertEqual(result["final_fit"],
                                     {"window": "development_and_test", "rows": 8, "development_rows": 6})
                    # SHAP explains the served model with development samples only.
                    self.assertIs(explain.call_args.args[0], served)
                    np.testing.assert_array_equal(explain.call_args.args[1], np.full((6, 3, 2), 8.0))
                    self.assertLess(explain.call_args.kwargs["timestamps"].max(), test_times[0].to_datetime64())
                    self.assertEqual(explain.call_args.kwargs["feature_names"], ["hour", "temperature"])
                    self.assertEqual(explain.call_args.kwargs["target_scale"], 100.0)
                    self.assertTrue(explain.call_args.kwargs["sequence"])
                    self.assertIn("preprocessor_sha256", explain.call_args.kwargs["context"])
                    self.assertEqual([event["fit_purpose"] for event in events if event["stage"] == "fit_started"],
                                     ["final", "final"])

    def test_training_request_can_disable_shap_and_reject_excessive_work(self):
        request = TrainingRunCreate(train_start_date="2025-01-01", train_end_date="2025-02-01",
                                    shap={"enabled": False})
        self.assertFalse(request.model_dump()["shap"]["enabled"])
        with self.assertRaises(ValueError):
            TrainingRunCreate(train_start_date="2025-01-01", train_end_date="2025-02-01",
                              shap={"max_samples": 10000})

    def test_drift_retraining_preserves_shap_options(self):
        previous = {"shap": {"enabled": False}, "selected_models": ["lstm"]}
        result = _training_configuration(SimpleNamespace(configuration_json=previous), pd.Timestamp("2025-02-01"))
        self.assertEqual(result["shap"], {"enabled": False})


if __name__ == "__main__":
    unittest.main()
