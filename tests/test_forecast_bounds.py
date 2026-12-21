"""Forecasts stay inside the target's declared range (21/12/2026).

The first bike rentals model (GRU, Washington DC) forecast -10 rentals at night: models
extrapolate, and no serving path kept the value at the profile's minimum of 0. Every
serving path now passes its value through ``ProblemProfile.bound_target``. Values inside
the range are returned unchanged, so traffic forecasts that were never negative are
identical (tests/test_dashboard_tree_lag.py still compares them number for number).
"""
import dataclasses
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backend.app.services import model_quality, predictions
from src import problem_profiles
from src.problem_profiles import BIKE_RENTALS, TRAFFIC, NumericColumn
from tests.tree_lag_fixture import fit_lag_model, merged_frame, prepared_frames


class _Identity:
    def inverse_transform(self, values):
        return np.asarray(values, dtype=float)


class _Shifted:
    """A fitted tree lag model whose output is moved down, to force negative forecasts."""

    def __init__(self, model, shift):
        self.model, self.shift = model, shift
        self.feature_names_in_ = model.feature_names_in_

    def predict(self, rows):
        return np.asarray(self.model.predict(rows)) - self.shift


class _Fixed:
    def __init__(self, values):
        self.values = values

    def predict(self, rows):
        return np.asarray(self.values[:len(rows)], dtype=float)


BIKE_RUN = SimpleNamespace(configuration_json={
    problem_profiles.CONFIGURATION_KEY: BIKE_RENTALS.to_dict(), "preprocessor_file": "p.joblib",
    "recurrent_sequence_length": 2, "model_family": "neural_sequence"})
BIKE_DATASET = SimpleNamespace(id="bikes", storage_uri="s3://b/k.csv", sha256="a" * 64,
                               contract_version=BIKE_RENTALS.contract_version)


class BoundTargetTests(unittest.TestCase):
    def test_values_below_the_minimum_become_the_minimum(self):
        self.assertEqual(BIKE_RENTALS.bound_target(-10.4), 0.0)
        self.assertEqual(TRAFFIC.bound_target(np.float32(-0.5)), 0.0)

    def test_values_inside_the_range_are_unchanged(self):
        for value in (0.0, 0.25, 123.456789, 7280.0):
            self.assertEqual(TRAFFIC.bound_target(value), value)
        self.assertIsInstance(TRAFFIC.bound_target(np.float64(5.5)), float)

    def test_a_declared_maximum_is_kept_too(self):
        capped = dataclasses.replace(BIKE_RENTALS, target=NumericColumn("rentals", minimum=0, maximum=100))
        self.assertEqual(capped.bound_target(140), 100.0)
        self.assertEqual(capped.bound_target(99.5), 99.5)


class ServingPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hourly, cls.audit = prepared_frames(days=30)
        cls.model = fit_lag_model(cls.hourly, cls.audit)

    def test_tree_lag_forecasts_never_go_below_zero(self):
        targets = list(self.hourly["date_time"].iloc[24 * 20:24 * 20 + 24])
        raw = predictions._predict_tree_lag_many(self.model, merged_frame(self.hourly, self.audit), targets)
        shift = max(value for value, _columns in raw.values()) + 1
        bounded = predictions._predict_tree_lag_many(_Shifted(self.model, shift), merged_frame(self.hourly, self.audit),
                                                     targets)
        self.assertEqual({value for value, _columns in bounded.values()}, {0.0})

    def test_neural_forecasts_never_go_below_zero(self):
        times = pd.date_range("2012-12-01", periods=6, freq="h")
        context = (times.to_numpy(), np.zeros((6, 3)), {"target_scaler": _Identity()})
        snapshots = [{"date_time": times[4].isoformat()}, {"date_time": times[5].isoformat()}]
        with patch.object(predictions, "_load_keras_model"), \
                patch.object(predictions, "_resolve_model_path", return_value="p.joblib"), \
                patch.object(predictions, "_neural_sequence_context", return_value=context), \
                patch.object(predictions, "_neural_forward", return_value=np.array([[-5.0], [7.25]])):
            batch = predictions._predict_neural_sequence_batch(SimpleNamespace(), BIKE_RUN, BIKE_DATASET, snapshots)
            self.assertEqual(sorted(batch.values()), [0.0, 7.25])
        with patch.object(predictions, "_load_keras_model"), \
                patch.object(predictions, "_resolve_model_path", return_value="p.joblib"), \
                patch.object(predictions, "_neural_sequence_context", return_value=context), \
                patch.object(predictions, "_neural_forward", return_value=np.array([[-3.0]])):
            value, _meta = predictions._predict_neural_sequence(SimpleNamespace(), BIKE_RUN, BIKE_DATASET, times[5])
        self.assertEqual(value, 0.0)

    def test_weather_calendar_tree_forecasts_never_go_below_zero(self):
        run = SimpleNamespace(configuration_json={problem_profiles.CONFIGURATION_KEY: BIKE_RENTALS.to_dict(),
                                                  "model_family": "legacy_sklearn"})
        with patch.object(predictions, "_load_model", return_value=_Fixed([-2.0])), \
                patch.object(predictions, "prepare_input", return_value=pd.DataFrame({"x": [1.0]})):
            value, _meta = predictions._predict_value(SimpleNamespace(), run, BIKE_DATASET,
                                                      {"date_time": "2012-12-01T03:00:00"})
        self.assertEqual(value, 0.0)

    def test_model_quality_replay_scores_bounded_forecasts(self):
        run = SimpleNamespace(configuration_json={problem_profiles.CONFIGURATION_KEY: BIKE_RENTALS.to_dict(),
                                                  "model_family": "legacy_sklearn"})
        rows = pd.DataFrame({column: [0, 0] for column in BIKE_RENTALS.required_columns})
        rows["date_time"] = pd.to_datetime(["2012-12-01 03:00", "2012-12-01 04:00"])
        with patch.object(model_quality.predictions, "_load_model", return_value=_Fixed([-4.0, 12.5])), \
                patch.object(model_quality.predictions, "prepare_input",
                             side_effect=lambda *_args, **_kwargs: pd.DataFrame({"x": [1.0]})):
            values = model_quality._predict_points(SimpleNamespace(), run, BIKE_DATASET, rows, BIKE_RENTALS)
        self.assertEqual(list(values.values()), [0.0, 12.5])


if __name__ == "__main__":
    unittest.main()
