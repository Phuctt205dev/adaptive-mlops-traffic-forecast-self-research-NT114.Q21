"""Forecast dashboard for lag models: one model load, one history walk, identical numbers.

Before 17/12/2026 the dashboard called _predict_tree_lag for each of up to 192 hours;
every call loaded the model, copied the dataset twice, merged it and rebuilt the whole
TrafficHistory. The values must not change: each hour still sees exactly the prepared
hours before it (with the same causal fill) and its own exogenous features.
"""
from datetime import datetime
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import pandas as pd

from backend.app.core.errors import ApplicationError
from backend.app.services import predictions
from tests.tree_lag_fixture import fit_lag_model, legacy_predict_tree_lag, merged_frame, prepared_frames


class TreeLagEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hourly, cls.audit = prepared_frames(days=30)
        cls.model = fit_lag_model(cls.hourly, cls.audit)

    def targets(self):
        times = self.hourly["date_time"]
        start = times.iloc[24 * 20 + 5]
        hourly = [start + pd.Timedelta(hours=offset) for offset in range(24)]
        daily = [start.normalize() + pd.Timedelta(days=day, hours=hour) for day in range(7) for hour in range(24)]
        wanted = [t for t in hourly + daily if t <= times.iloc[-1]]
        return list(dict.fromkeys(wanted))  # the dashboard de-duplicates hours

    def test_batched_walk_matches_one_call_per_hour_exactly(self):
        targets = self.targets()
        self.assertGreater(len(targets), 150)
        new = predictions._predict_tree_lag_many(self.model, merged_frame(self.hourly, self.audit), targets)
        for target in targets:
            with self.subTest(target=target):
                self.assertEqual(new[target][0], legacy_predict_tree_lag(self.model, self.hourly, self.audit, target))

    def test_targets_in_any_order_give_the_same_values(self):
        targets = self.targets()
        forward = predictions._predict_tree_lag_many(self.model, merged_frame(self.hourly, self.audit), targets)
        backward = predictions._predict_tree_lag_many(self.model, merged_frame(self.hourly, self.audit), targets[::-1])
        self.assertEqual({k: v[0] for k, v in forward.items()}, {k: v[0] for k, v in backward.items()})

    def test_single_prediction_path_matches_the_reference(self):
        target = self.targets()[3]
        dataset = SimpleNamespace(id="synthetic", storage_uri="s3://b/k.csv", sha256="a" * 64)
        with patch.object(predictions, "_load_model", return_value=self.model), \
                patch.object(predictions, "_hourly_context", return_value=(self.hourly.copy(), self.audit.copy())):
            value, meta = predictions._predict_tree_lag(SimpleNamespace(), dataset, target)
        self.assertEqual(value, legacy_predict_tree_lag(self.model, self.hourly, self.audit, target))
        self.assertEqual(meta["feature_source"], "lag_history_dataset:synthetic")
        self.assertEqual(meta["model_features"], list(self.model.feature_names_in_))

    def test_a_missing_hour_is_still_a_404(self):
        merged = merged_frame(self.hourly, self.audit).drop(index=500)
        missing = self.hourly["date_time"].iloc[500]
        with self.assertRaises(ApplicationError) as caught:
            predictions._predict_tree_lag_many(self.model, merged, [missing])
        self.assertEqual(caught.exception.code, "production_features_not_found")
        self.assertEqual(caught.exception.status_code, 404)

    def test_dashboard_loads_the_model_and_prepares_the_frame_once(self):
        region = SimpleNamespace(id=uuid.uuid4(), timezone="UTC")
        version = SimpleNamespace(id=uuid.uuid4(), version="model_v1", variant="RandomForest", artifact_uri="m.pkl")
        training = SimpleNamespace(configuration_json={"model_family": "tree_autoregressive"})
        dataset = SimpleNamespace(id="synthetic", storage_uri="s3://b/k.csv", sha256="a" * 64)
        production = self.hourly[self.hourly["date_time"] >= self.hourly["date_time"].iloc[24 * 20]].copy()
        with patch.object(predictions, "_production_frame", return_value=production), \
                patch.object(predictions, "_load_model", return_value=self.model) as load, \
                patch.object(predictions, "_hourly_context",
                             return_value=(self.hourly.copy(), self.audit.copy())) as context:
            result = predictions._compute_forecast_dashboard(region, version, training, dataset)
        load.assert_called_once()
        context.assert_called_once()
        self.assertEqual(len(result["hourly_24h"]), 24)
        self.assertTrue(result["daily_7d"])
        for point in result["hourly_24h"] + [p for day in result["daily_7d"] for p in day["points"]]:
            target = pd.Timestamp(point["forecast_for"])
            self.assertEqual(point["prediction"], legacy_predict_tree_lag(self.model, self.hourly, self.audit, target))


class DashboardCacheTests(unittest.TestCase):
    def setUp(self):
        predictions.dashboard_cache.clear()
        self.addCleanup(predictions.dashboard_cache.clear)

    def context(self):
        region = SimpleNamespace(id=uuid.uuid4(), timezone="UTC")
        version = SimpleNamespace(id=uuid.uuid4(), artifact_uri="m.pkl")
        training = SimpleNamespace(configuration_json={"model_family": "tree_autoregressive"})
        dataset = SimpleNamespace(sha256="a" * 64)
        return region, version, training, dataset

    def test_the_same_hour_reuses_the_response_and_a_new_model_does_not(self):
        region, version, training, dataset = self.context()
        computed = {"hourly_24h": [{"forecast_for": datetime(2026, 1, 1), "prediction": 1.0}]}
        with patch.object(predictions, "_active_models", return_value=(region, version, training, dataset)), \
                patch.object(predictions, "_compute_forecast_dashboard", return_value=computed) as compute:
            first = predictions.get_forecast_dashboard(None, region.id)
            first["hourly_24h"].clear()   # callers get copies
            second = predictions.get_forecast_dashboard(None, region.id)
            self.assertEqual(compute.call_count, 1)
            self.assertEqual(len(second["hourly_24h"]), 1)
            version.id = uuid.uuid4()     # a promotion
            predictions.get_forecast_dashboard(None, region.id)
            self.assertEqual(compute.call_count, 2)
            predictions.dashboard_cache.evict_region(region.id)
            predictions.get_forecast_dashboard(None, region.id)
            self.assertEqual(compute.call_count, 3)


if __name__ == "__main__":
    unittest.main()
