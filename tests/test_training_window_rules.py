"""Training window rules T1-T3 and drift on historical data S2 (approved 13/12/2026).

T1: at least 60 days of real hours inside the window.
T2: at least 30 days of data after the window ends, so the forecast pages that
    CD checks have production rows (predictions._production_frame).
T3: the API refuses a bad window with a readable reason; automatic retraining
    keeps its own window and is not checked here.
S2: a region whose data lies in the past is skipped with a clear status.
Nothing here trains, calls Airflow or reads MinIO.
"""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import pandas as pd

from backend.app.core.config import Settings
from backend.app.core.errors import ApplicationError
from backend.app.db.models import DriftCheckStatus
from backend.app.schemas.model_version import TrainingRunCreate
from backend.app.services import dataset_quality, drift_monitoring as drift


def frame(start="2026-03-01", days=365, drop=None):
    times = pd.date_range(start, periods=days * 24, freq="h")
    if drop is not None:
        times = times[~((times >= pd.Timestamp(drop[0])) & (times < pd.Timestamp(drop[1])))]
    return pd.DataFrame({"date_time": times, "traffic_volume": 1})


def dataset(data):
    return SimpleNamespace(id=uuid.uuid4(), region_id=uuid.uuid4(), start_at=data["date_time"].min().to_pydatetime(),
                           end_at=data["date_time"].max().to_pydatetime(), storage_uri="s3://b/k", sha256="0" * 64)


def problem(data, start, end):
    return dataset_quality.training_window_problem(data["date_time"], start, end)


class WindowRuleTests(unittest.TestCase):
    def test_a_window_with_enough_data_before_and_after_passes(self):
        self.assertIsNone(problem(frame(), "2026-03-01", "2026-06-01"))

    def test_the_hn_case_a_window_outside_the_dataset_is_refused(self):
        # 12/12: 2017-02-01..2020-02-01 against an HN dataset of 2026-2030 gave 0 rows.
        code, message = problem(frame(), "2017-02-01", "2020-02-01")
        self.assertEqual(code, "training_window_outside_dataset")
        self.assertIn("2026-03-01", message)

    def test_a_start_before_the_dataset_is_refused(self):
        code, _message = problem(frame(), "2026-02-01", "2026-06-01")
        self.assertEqual(code, "training_window_outside_dataset")

    def test_fewer_than_thirty_days_after_the_window_is_refused(self):
        data = frame()  # ends 2027-02-28 23:00
        code, message = problem(data, "2026-03-01", "2027-02-01")
        self.assertEqual(code, "training_window_no_production")
        self.assertIn("30 days", message)
        self.assertIsNone(problem(data, "2026-03-01", "2027-01-29"))

    def test_fewer_than_sixty_days_of_real_hours_is_refused_even_on_a_long_calendar(self):
        # 100 calendar days, but 50 of them are a gap in the data.
        data = frame(drop=("2026-04-01", "2026-05-21"))
        code, message = problem(data, "2026-03-01", "2026-06-09")
        self.assertEqual(code, "training_window_too_short")
        self.assertIn("60 days", message)

    def test_exactly_sixty_days_of_hours_passes(self):
        self.assertIsNone(problem(frame(), "2026-03-01", "2026-04-30"))
        code, _message = problem(frame(), "2026-03-01", "2026-04-29")
        self.assertEqual(code, "training_window_too_short")

    def test_require_raises_a_422_with_the_reason(self):
        data = frame()
        with self.assertRaises(ApplicationError) as caught:
            dataset_quality.require_training_window(dataset(data), "2017-02-01", "2020-02-01", load_frame=lambda _d: data)
        self.assertEqual(caught.exception.status_code, 422)
        self.assertEqual(caught.exception.code, "training_window_outside_dataset")


def payload(**overrides):
    return TrainingRunCreate(**{"train_start_date": "2017-02-01", "train_end_date": "2020-02-01", **overrides})


class TriggerTests(unittest.TestCase):
    def run_trigger(self, request, data):
        from backend.app.api.routes import datasets as route
        settings = Settings(training_control_enabled=True, cloud_training_enabled=True)
        database = Mock()
        with ExitStack() as stack:
            stack.enter_context(patch.object(route, "get_settings", return_value=settings))
            stack.enter_context(patch.object(route.dataset_service, "get_dataset_or_404", return_value=dataset(data)))
            stack.enter_context(patch.object(dataset_quality, "_load_dataset_frame", return_value=data))
            create = stack.enter_context(patch.object(route.model_registry, "create_queued_training_run"))
            airflow = stack.enter_context(patch.object(route.airflow_client, "trigger_dag"))
            stack.enter_context(patch("backend.app.services.training_submission.existing_submission", return_value=None))
            stack.enter_context(patch("backend.app.services.training_submission.require_no_running_training"))
            stack.enter_context(patch.object(route, "TrainingRunTriggerResponse", side_effect=lambda **kwargs: kwargs))
            try:
                route.trigger_dataset_training(uuid.uuid4(), request, db=database, admin=SimpleNamespace(id=uuid.uuid4()))
            finally:
                self.created, self.dispatched = create.called, airflow.called

    def test_a_manual_run_with_a_bad_window_is_refused_before_anything_is_queued(self):
        with self.assertRaises(ApplicationError) as caught:
            self.run_trigger(payload(), frame())
        self.assertEqual(caught.exception.code, "training_window_outside_dataset")
        self.assertFalse(self.created)
        self.assertFalse(self.dispatched)

    def test_a_manual_run_with_a_good_window_is_queued(self):
        self.run_trigger(payload(train_start_date="2026-03-01", train_end_date="2026-06-01"), frame())
        self.assertTrue(self.created)
        self.assertTrue(self.dispatched)

    def test_a_drift_retrain_keeps_its_own_window(self):
        with patch.object(dataset_quality, "require_training_window") as rule, \
                patch.object(drift, "_active_context", side_effect=ValueError("stop here")), \
                self.assertRaises(ApplicationError) as caught:
            self.run_trigger(payload(trigger_source="feature_drift", retrain_source_model_id=uuid.uuid4()), frame())
        self.assertEqual(caught.exception.code, "retrain_source_changed")
        rule.assert_not_called()


class HistoricalDriftTests(unittest.TestCase):
    def test_a_region_whose_data_lies_in_the_past_is_skipped_with_a_reason(self):
        # Glasgow 2019-2023 or I-94 2012-2018: "now" is after the last production row.
        data = frame("2019-01-01", 365 * 2)
        source = SimpleNamespace(configuration_json={"train_end_date": "2020-06-01"})
        region = SimpleNamespace(id=uuid.uuid4())
        with ExitStack() as stack:
            stack.enter_context(patch.object(drift, "get_settings", return_value=Settings()))
            stack.enter_context(patch.object(drift, "_active_context",
                                             return_value=(SimpleNamespace(id=uuid.uuid4()), source, SimpleNamespace(id=uuid.uuid4()))))
            stack.enter_context(patch.object(drift, "_download_dataset_frame", return_value=data))
            stack.enter_context(patch.object(drift, "_production_frame",
                                             return_value=data[data.date_time >= pd.Timestamp("2020-06-01")]))
            retrain = stack.enter_context(patch.object(drift, "_trigger_retraining"))
            stack.enter_context(patch.object(drift, "_create_check", side_effect=lambda db, **kwargs: kwargs))
            result = drift._check_region(Mock(), region, auto_retrain=True)
        self.assertEqual(result["status"], DriftCheckStatus.SKIPPED)
        self.assertIn("outside production data", result["error_message"])
        retrain.assert_not_called()


if __name__ == "__main__":
    unittest.main()
