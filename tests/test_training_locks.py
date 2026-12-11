"""Kaggle GPU and Local training are locked for new runs (admin decision 11/12/2026).

Only new requests are refused; runs already admitted keep running. Nothing here
trains, calls Kaggle or touches a real database.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import pandas as pd

from backend.app.core.errors import ApplicationError
from backend.app.schemas.model_version import TrainingRunCreate
from backend.app.services import drift_monitoring, training_policy


def request(**overrides):
    return TrainingRunCreate(**{"train_start_date": "2025-01-01", "train_end_date": "2025-02-01", **overrides})


class LockPolicyTests(unittest.TestCase):
    def test_both_locks_are_on(self):
        self.assertTrue(training_policy.GPU_TRAINING_LOCKED)
        self.assertTrue(training_policy.LOCAL_TRAINING_LOCKED)

    def test_local_and_gpu_requests_are_refused_with_a_readable_reason(self):
        for configuration, code in (({"training_backend": "local"}, "local_training_locked"),
                                    ({"training_backend": "kaggle", "neural_accelerator": "gpu"}, "gpu_training_locked")):
            with self.subTest(code=code), self.assertRaises(ApplicationError) as caught:
                training_policy.require_unlocked(configuration)
            self.assertEqual(caught.exception.code, code)
            self.assertEqual(caught.exception.status_code, 409)
            self.assertIn("temporarily disabled", caught.exception.message)

    def test_kaggle_cpu_is_accepted(self):
        for configuration in ({}, {"training_backend": "kaggle", "neural_accelerator": "cpu"},
                              request().model_dump(mode="json")):
            training_policy.require_unlocked(configuration)

    def test_reopening_a_lock_accepts_the_choice_again(self):
        with patch.object(training_policy, "GPU_TRAINING_LOCKED", False), \
                patch.object(training_policy, "LOCAL_TRAINING_LOCKED", False):
            training_policy.require_unlocked({"training_backend": "local"})
            training_policy.require_unlocked({"neural_accelerator": "gpu"})


class AdmissionTests(unittest.TestCase):
    def test_new_run_is_refused_before_any_database_or_dataset_work(self):
        from backend.app.api.routes.datasets import trigger_dataset_training
        for payload in (request(training_backend="local"), request(neural_accelerator="gpu")):
            database = Mock()
            with self.subTest(payload=payload.training_backend), self.assertRaises(ApplicationError):
                trigger_dataset_training(uuid.uuid4(), payload, db=database, admin=SimpleNamespace(id=uuid.uuid4()))
            database.assert_not_called()
            self.assertEqual(database.method_calls, [])

    def test_retry_of_a_gpu_run_trains_on_cpu(self):
        from backend.app.api.routes import training_monitor
        parent = SimpleNamespace(dataset_id=uuid.uuid4(), configuration_json={
            **request(neural_accelerator="gpu").model_dump(mode="json"), "_execution_protocol": 2})
        database = Mock()
        database.get.return_value = parent
        with patch("backend.app.api.routes.datasets.trigger_dataset_training", return_value="queued") as trigger:
            result = training_monitor.retry(uuid.uuid4(), training_monitor.RetryRequest(training_backend="kaggle"),
                                            request=None, db=database, admin=SimpleNamespace(id=uuid.uuid4()))
        self.assertEqual(result, "queued")
        self.assertEqual(trigger.call_args.args[1].neural_accelerator, "cpu")
        self.assertEqual(parent.configuration_json["neural_accelerator"], "gpu")

    def test_automatic_retrain_always_uses_cpu_while_gpu_is_locked(self):
        settings = SimpleNamespace(drift_retrain_window_months=24)
        for previous in ({}, {"neural_accelerator": "cpu"}, {"neural_accelerator": "gpu"}):
            run = SimpleNamespace(configuration_json={"selected_models": ["lstm", "gru"], **previous})
            with self.subTest(previous=previous), patch.object(drift_monitoring, "get_settings", return_value=settings):
                configuration = drift_monitoring._training_configuration(run, pd.Timestamp("2026-06-01"))
            self.assertEqual(configuration["neural_accelerator"], "cpu")
            training_policy.require_unlocked(configuration)


class CapabilityTests(unittest.TestCase):
    def test_capabilities_report_both_locks_without_asking_the_workers(self):
        from backend.app.api.routes import training_monitor
        settings = SimpleNamespace(training_control_enabled=True, cloud_training_enabled=True)
        with patch.object(training_monitor, "get_settings", return_value=settings), \
                patch.object(training_policy, "local_ready", return_value=True), \
                patch("requests.Session") as session:
            result = training_monitor.capabilities()
        session.assert_not_called()
        self.assertTrue(result["cloud_training"])
        self.assertFalse(result["local_training"])
        self.assertEqual(result["supported_backends"], ["kaggle"])
        self.assertEqual(result["local_unavailable_reason"], training_policy.LOCAL_LOCKED_REASON)
        self.assertFalse(result["gpu_training"])
        self.assertEqual(result["gpu_unavailable_reason"], training_policy.GPU_LOCKED_REASON)


if __name__ == "__main__":
    unittest.main()
