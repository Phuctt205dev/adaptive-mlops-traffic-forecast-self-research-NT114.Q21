"""Compare a model with the serving one before Activate (K2 block 3, question 1.8).

Before: Activate switched models at once, even when the new model was worse on recent data.
Now the page first scores both models on the same hours, after both training windows, and asks
again when the new model is worse or the two cannot be compared.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api.dependencies import get_current_user
from backend.app.api.routes.model_quality import router
from backend.app.core.errors import ApplicationError, register_exception_handlers
from backend.app.db.models import ModelVersion, Region, UserRole
from backend.app.db.session import get_db
from backend.app.schemas.model_quality import ModelActivationCheck
from backend.app.services import model_quality as quality


def frame(start="2026-05-01", end="2026-06-20"):
    times = pd.date_range(start, end, freq="h", inclusive="left")
    return pd.DataFrame({"date_time": times.strftime("%Y-%m-%d %H:%M:%S"), "traffic_volume": 1000,
                         "is_holiday": None, "air_pollution_index": 100, "humidity": 60, "wind_speed": 4,
                         "wind_direction": 180, "visibility_in_miles": 10, "dew_point": 10, "temperature": 20,
                         "rain_p_h": 0, "snow_p_h": 0, "clouds_all": 30, "weather_type": "Clear",
                         "weather_description": "clear"})


class ActivationCheckTests(unittest.TestCase):
    def setUp(self):
        self.region = SimpleNamespace(id=uuid.uuid4(), timezone="Europe/London", is_active=True)
        self.dataset = SimpleNamespace(id=uuid.uuid4(), sha256="a" * 64, original_filename="traffic.csv")
        self.active = self.model("model_v1", "2026-05-20")
        self.candidate = self.model("model_v2", "2026-06-01")
        self.region.active_model_version_id = self.active.id
        self.errors = {self.active.id: 100.0, self.candidate.id: 10.0}
        self.data = frame()

    def model(self, version, train_end, dataset=None):
        training = SimpleNamespace(configuration_json={"train_end_date": train_end, "model_family": "tree_day_ahead"},
                                   dataset=dataset or None)
        return SimpleNamespace(id=uuid.uuid4(), version=version, variant="RandomForest", artifact_uri=f"{version}.pkl",
                               region_id=None, training=training)

    def db(self):
        db = Mock()
        models = {self.active.id: self.active, self.candidate.id: self.candidate}
        db.get.side_effect = lambda cls, identity: self.region if cls is Region else models.get(identity)
        return db

    def run_check(self, model_id=None, runtime=None):
        def context(db, model):
            return model.training, model.training.dataset or self.dataset

        def predict(model, training, dataset, rows, problem=None):
            return {pd.Timestamp(when).to_pydatetime(): 1000 + self.errors[model.id] for when in rows.date_time}

        with patch.object(quality.predictions, "_active_training_context", side_effect=context), \
             patch.object(quality.predictions, "_download_dataset_frame", return_value=self.data), \
             patch.object(quality, "_predict_points", side_effect=predict):
            return quality.compare_with_active(self.db(), model_id or self.candidate.id, serving_runtime=runtime)

    def test_better_candidate_is_scored_on_hours_after_both_training_windows(self):
        result = self.run_check()
        self.assertEqual(result["status"], "compared")
        self.assertEqual(result["verdict"], "better")
        self.assertEqual(result["candidate_mae"], 10.0)
        self.assertEqual(result["active_mae"], 100.0)
        self.assertAlmostEqual(result["change_percent"], -90.0)
        self.assertEqual(result["paired_points"], 168)
        self.assertTrue(result["start_at"].startswith("2026-06-01T00:00:00"))

    def test_worse_candidate_needs_confirmation(self):
        self.errors = {self.active.id: 10.0, self.candidate.id: 30.0}
        result = self.run_check()
        self.assertEqual(result["verdict"], "worse")
        self.assertAlmostEqual(result["change_percent"], 200.0)
        self.assertIn("worse", result["message"])

    def test_tiny_difference_counts_as_same(self):
        self.errors = {self.active.id: 100.0, self.candidate.id: 100.4}
        self.assertEqual(self.run_check()["verdict"], "same")

    def test_errors_of_forecasts_made_at_different_moments_are_pointed_out(self):
        for family in ("neural_day_ahead", "tree_day_ahead"):   # both forecast a whole day at its 00:00
            self.active.training.configuration_json["model_family"] = family
            self.assertIsNone(self.run_check()["note"])
        for family, words in (("neural_sequence", "one hour ahead"), ("legacy_sklearn", "recorded weather"),
                              (None, "recorded weather")):
            with self.subTest(family):
                self.active.training.configuration_json["model_family"] = family
                result = self.run_check()
                self.assertEqual(result["verdict"], "better")   # the measured numbers do not change
                self.assertIn("model_v2 forecasts a whole day at 00:00", result["note"])
                self.assertIn(words, result["note"])
                self.assertIn("note", ModelActivationCheck.model_validate(result).model_dump())

    def test_candidate_trained_to_the_end_cannot_be_compared(self):
        self.candidate.training.configuration_json["train_end_date"] = "2026-06-20"
        result = self.run_check()
        self.assertEqual(result["status"], "no_shared_hours")
        self.assertIsNone(result["verdict"])

    def test_models_trained_on_different_files_are_not_compared(self):
        self.candidate.training.dataset = SimpleNamespace(id=uuid.uuid4(), sha256="b" * 64,
                                                          original_filename="other.csv")
        self.assertEqual(self.run_check()["status"], "different_data")

    def test_serving_model_and_region_without_model(self):
        self.assertEqual(self.run_check(self.active.id)["status"], "already_active")
        self.region.active_model_version_id = None
        self.assertEqual(self.run_check()["status"], "no_active_model")

    def test_busy_prediction_service_is_reported_and_locks_are_released(self):
        runtime = SimpleNamespace(lock=Mock())
        runtime.lock.acquire.return_value = False
        with self.assertRaises(ApplicationError) as error:
            self.run_check(runtime=runtime)
        self.assertEqual(error.exception.code, "quality_busy")
        runtime.lock.release.assert_not_called()
        self.assertFalse(quality._evaluation_lock.locked())

    def test_unknown_model_is_404(self):
        with self.assertRaises(ApplicationError) as error:
            self.run_check(uuid.uuid4())
        self.assertEqual(error.exception.status_code, 404)

    def test_route_is_admin_only_and_returns_the_check(self):
        app = FastAPI()
        register_exception_handlers(app)
        app.include_router(router, prefix="/api/v1/admin")
        app.dependency_overrides[get_db] = lambda: None
        app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(role=UserRole.ADMIN)
        expected = {"status": "compared", "message": "ok", "candidate_model_version_id": str(self.candidate.id),
                    "candidate_version": "model_v2", "active_model_version_id": str(self.active.id),
                    "active_version": "model_v1", "start_at": "2026-06-01T00:00:00+01:00",
                    "end_at": "2026-06-07T23:00:00+01:00", "paired_points": 168, "candidate_mae": 10.0,
                    "active_mae": 100.0, "change_percent": -90.0, "verdict": "better",
                    "candidate_vs_last_week_percent": None}
        with patch("backend.app.api.routes.model_quality.compare_with_active", return_value=expected) as check:
            response = TestClient(app).get(f"/api/v1/admin/model-versions/{self.candidate.id}/comparison")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["verdict"], "better")
        self.assertEqual(check.call_args.args[1], self.candidate.id)
        app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(role=UserRole.USER)
        self.assertEqual(TestClient(app).get(f"/api/v1/admin/model-versions/{self.candidate.id}/comparison").status_code, 403)


if __name__ == "__main__":
    unittest.main()
