"""Everything of tests/test_day_ahead_serving.py again, with the files of an LSTM and a GRU (E11).

The networks were served from another path: one hour at a time, knowing the hour before it.
Now every page forecasts them like the trees, so the same tests must hold.
"""
import tempfile
import unittest

import joblib

from backend.app.core.errors import ApplicationError
from backend.app.services import lifecycle, predictions
from src.day_ahead_features import HOURS, DayAheadHistory, input_columns
from src.day_ahead_networks import DayAheadNetwork, day_values, learn_scales, level_column
from src.model_variants import DAY_AHEAD_NETWORKS
from tests import test_day_ahead_serving as serving


class NetworkFiles:
    """A small network with random weights: what it answers does not matter, only that every page agrees on it."""

    family = DAY_AHEAD_NETWORKS
    variant = "GRU"
    tolerance = 1e-5

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from tensorflow import keras
        from src.models.recurrent import build_day_network

        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        days = DayAheadHistory.from_rows(serving.FRAME).training_days()
        values, names = day_values(days, input_columns())
        scales = learn_scales(values, names, days["traffic_volume"].to_numpy().reshape(-1, HOURS), input_columns(), level_column())
        keras.utils.set_random_seed(4)
        network = build_day_network(cls.variant, len(names), updates=1, recurrent_units=6)
        cls.model_file, cls.preprocessor_file = f"{directory.name}/network.keras", f"{directory.name}/preprocessors.pkl"
        network.save(cls.model_file)
        joblib.dump(scales, cls.preprocessor_file)
        cls.network = DayAheadNetwork(network, scales)

    def save_model(self, directory):
        return self.network, self.model_file, {"preprocessor_file": self.preprocessor_file}


class NetworkDashboardTests(NetworkFiles, serving.DashboardTests):
    pass


class NetworkPredictionPageTests(NetworkFiles, serving.PredictionPageTests):
    def test_a_run_without_its_preprocessor_is_explained(self):
        self.training.configuration_json = {**self.configuration(), "preprocessor_file": None}
        self.db.commit()
        with self.assertRaises(ApplicationError) as caught:
            self.predict(serving.TODAY)
        self.assertEqual(caught.exception.code, "neural_preprocessor_not_found")


class LstmPredictionPageTests(NetworkFiles, serving.PredictionPageTests):
    variant = "LSTM"


class NetworkModelQualityTests(NetworkFiles, serving.ModelQualityTests):
    pass


class NetworkActivationTests(NetworkFiles, serving.ActivationTests):
    def test_the_server_loads_both_files_before_it_takes_requests(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        predictions._load_keras_model_from_path.cache_clear()
        predictions._load_neural_preprocessors.cache_clear()
        app = SimpleNamespace(state=SimpleNamespace(serving_lifecycle=SimpleNamespace(warmed=False)))
        with patch("backend.app.db.session.SessionLocal", return_value=self.db):
            lifecycle.warm_active_models(app)
        self.assertTrue(app.state.serving_lifecycle.warmed)
        self.assertEqual(predictions._load_keras_model_from_path.cache_info().currsize, 1)
        self.assertEqual(predictions._load_neural_preprocessors.cache_info().currsize, 1)


if __name__ == "__main__":
    unittest.main()
