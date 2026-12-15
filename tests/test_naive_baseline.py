"""Warn when a trained model loses to "same hour last week" (K2 question 1.1, E1 proposal 3).

Before: a Glasgow model was 36% worse than this simple guess on its own test part and the
admin pages did not say so. The guess is now scored on the same test hours at registration.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backend.app.services import naive_baseline


def series(weeks=6, noise=0.0):
    times = pd.date_range("2026-01-05", periods=weeks * 168, freq="h")
    values = 1000 + 300 * np.sin(np.arange(len(times)) * 2 * np.pi / 24) + noise * np.arange(len(times))
    return pd.DataFrame({"date_time": times.strftime("%Y-%m-%d %H:%M:%S"), "traffic_volume": values})


POLICY = {"final_test_start": "2026-02-02T00:00:00", "final_test_end": "2026-02-08T23:00:00"}


class NaiveBaselineTests(unittest.TestCase):
    def test_last_week_error_on_test_hours_only(self):
        frame = series(noise=0.1)   # each week is 16.8 vehicles higher than the one before
        result = naive_baseline.last_week_on_test(frame, POLICY, model_test_mae=10.0)
        self.assertEqual(result["paired_points"], 168)
        self.assertAlmostEqual(result["test_MAE"], 16.8, places=6)
        self.assertAlmostEqual(result["relative_change_percent"], (10 - 16.8) / 16.8 * 100, places=2)
        self.assertFalse(result["model_worse"])

    def test_model_worse_than_last_week_is_flagged(self):
        result = naive_baseline.last_week_on_test(series(noise=0.1), POLICY, model_test_mae=25.0)
        self.assertTrue(result["model_worse"])

    def test_missing_hours_and_week_without_history_are_skipped(self):
        frame = series(noise=0.1).drop(index=range(3 * 168, 3 * 168 + 24))   # one day missing a week before the test
        result = naive_baseline.last_week_on_test(frame, POLICY, model_test_mae=10.0)
        self.assertEqual(result["paired_points"], 144)
        early = {"final_test_start": "2026-01-05T00:00:00", "final_test_end": "2026-01-11T23:00:00"}
        self.assertIsNone(naive_baseline.last_week_on_test(series(), early, model_test_mae=10.0))

    def test_unusable_inputs_give_none_not_an_error(self):
        frame = series()
        for policy, mae in [({}, 10.0), (POLICY, None), ({"final_test_start": "x", "final_test_end": "y"}, 10.0)]:
            self.assertIsNone(naive_baseline.last_week_on_test(frame, policy, model_test_mae=mae))
        self.assertIsNone(naive_baseline.last_week_on_test(pd.DataFrame({"a": [1]}), POLICY, model_test_mae=10.0))

    def test_aware_split_times_use_dataset_wall_time(self):
        policy = {"final_test_start": "2026-02-02T00:00:00+07:00", "final_test_end": "2026-02-08T23:00:00+07:00"}
        self.assertEqual(naive_baseline.last_week_on_test(series(noise=0.1), policy, 10.0)["paired_points"], 168)

    def test_registration_never_fails_because_of_the_baseline(self):
        dataset = SimpleNamespace(storage_uri="s3://x/y.csv", sha256="a" * 64)
        with patch.object(naive_baseline.predictions, "_download_dataset_frame", side_effect=OSError("minio down")):
            self.assertIsNone(naive_baseline.for_registration(dataset, {"split_policy": POLICY, "test_MAE": 1.0}))
        self.assertIsNone(naive_baseline.for_registration(dataset, {"test_MAE": 1.0}))
        with patch.object(naive_baseline.predictions, "_download_dataset_frame", return_value=series(noise=0.1)):
            self.assertEqual(naive_baseline.for_registration(dataset, {"split_policy": POLICY, "test_MAE": 1.0})["paired_points"], 168)


if __name__ == "__main__":
    unittest.main()
