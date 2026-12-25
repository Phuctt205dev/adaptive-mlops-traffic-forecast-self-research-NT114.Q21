"""Everything of tests/test_day_ahead_serving.py again, with the files of an LSTM and a GRU (E12).

The networks were served from another path: one hour at a time, knowing the hour before it.
Now every page forecasts them like the trees, so the same tests must hold.
"""
import tempfile
import unittest

import joblib
import numpy as np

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
    inputs = input_columns()

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from tensorflow import keras
        from src.models.recurrent import build_day_network

        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        days = DayAheadHistory.from_rows(serving.FRAME).training_days()
        values, names = day_values(days, cls.inputs)
        scales = learn_scales(values, names, days["traffic_volume"].to_numpy().reshape(-1, HOURS), cls.inputs, level_column())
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


class LstmDashboardTests(NetworkFiles, serving.DashboardTests):
    variant = "LSTM"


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


class FewerInputsTests(NetworkFiles, serving.ServingCase):
    """The selector left this network 5 of the 16 inputs."""

    inputs = ["hour", "day", "traffic_volume_lag_24h", "traffic_volume_lag_168h", level_column()]

    def test_the_page_lists_the_inputs_that_were_used(self):
        snapshot = self.predict(serving.TODAY).feature_snapshot_json
        self.assertEqual(snapshot["model_features"], self.inputs)
        self.assertEqual([name for name in input_columns() if name in snapshot], self.inputs)


class LstmModelQualityTests(NetworkFiles, serving.ModelQualityTests):
    variant = "LSTM"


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

    def test_a_forecast_uses_the_graph_built_when_the_network_was_loaded(self):
        predictions._load_keras_model_from_path.cache_clear()
        served = predictions.load_day_ahead_model(self.model, self.training)
        graph = served.model.__dict__["_serving_graph"]
        self.assertIs(served.forward, graph)
        history = DayAheadHistory.from_rows(serving.FRAME)
        for days in (1, 7):
            forecasts = history.forecast(served, serving.TODAY, days)["forecast"]
            np.testing.assert_allclose(forecasts, history.forecast(self.network, serving.TODAY, days)["forecast"], rtol=1e-5)
        self.assertEqual(graph.experimental_get_tracing_count(), 1)


class LstmActivationTests(NetworkActivationTests):
    variant = "LSTM"


if __name__ == "__main__":
    unittest.main()
