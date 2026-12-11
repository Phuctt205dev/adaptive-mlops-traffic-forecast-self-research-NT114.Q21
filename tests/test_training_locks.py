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


IMAGE = "ghcr.io/example/local@sha256:" + "a" * 64


def capabilities_with(*, ready=True, healthy=True):
    """Call the real capabilities() with Local configured and the two workers answering."""
    from backend.app.api.routes import training_monitor
    settings = SimpleNamespace(training_control_enabled=True, cloud_training_enabled=True, local_training_image=IMAGE)
    response = Mock()
    response.json.return_value = {"local_training": healthy, "image": IMAGE}
    client = Mock()
    client.get.return_value = response
    session = Mock()
    session.return_value.__enter__ = Mock(return_value=client)
    session.return_value.__exit__ = Mock(return_value=False)
    with patch.object(training_monitor, "get_settings", return_value=settings), \
            patch.object(training_policy, "local_ready", return_value=ready), \
            patch("requests.Session", session):
        return training_monitor.capabilities()


class CapabilityTests(unittest.TestCase):
    def test_locked_local_still_reports_verified_readiness_that_cd_checks(self):
        # CD run 135 attempt 2 rolled back: roles_deploy.verify_local requires exactly this
        # after promotion, and PR #39 had folded the admin lock into local_training.
        result = capabilities_with()
        self.assertIs(result["local_training"], True)
        self.assertIn("local", result["supported_backends"])
        self.assertIs(result["local_training_locked"], True)
        self.assertEqual(result["local_unavailable_reason"], training_policy.LOCAL_LOCKED_REASON)

    def test_unready_local_is_reported_as_unready_and_still_locked(self):
        result = capabilities_with(healthy=False)
        self.assertIs(result["local_training"], False)
        self.assertEqual(result["supported_backends"], ["kaggle"])
        self.assertIs(result["local_training_locked"], True)
        self.assertEqual(result["local_unavailable_reason"], training_policy.LOCAL_LOCKED_REASON)

    def test_unlocked_local_has_no_reason_when_ready(self):
        with patch.object(training_policy, "LOCAL_TRAINING_LOCKED", False):
            result = capabilities_with()
        self.assertIs(result["local_training"], True)
        self.assertIs(result["local_training_locked"], False)
        self.assertIsNone(result["local_unavailable_reason"])

    def test_gpu_lock_is_reported(self):
        result = capabilities_with()
        self.assertTrue(result["cloud_training"])
        self.assertFalse(result["gpu_training"])
        self.assertEqual(result["gpu_unavailable_reason"], training_policy.GPU_LOCKED_REASON)


if __name__ == "__main__":
    unittest.main()
