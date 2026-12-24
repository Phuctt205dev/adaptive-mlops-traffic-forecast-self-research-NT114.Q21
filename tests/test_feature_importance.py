import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api.dependencies import get_current_user
from backend.app.api.routes.feature_importance import router
from backend.app.core.errors import ApplicationError, register_exception_handlers
from backend.app.db.models import Dataset, ModelVersion, Region, TrainingRun, UserRole
from backend.app.db.session import get_db
from backend.app.services import feature_importance as service
from backend.app.schemas.feature_importance import FeatureImportanceReport
from src.day_ahead_features import input_columns
from src.model_variants import DAY_AHEAD_NETWORKS, DAY_AHEAD_TREES
from src.problem_profiles import BIKE_RENTALS, TRAFFIC


class FeatureImportanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.addCleanup(patch.stopall)
        patch.object(service, "MODEL_ROOT", self.root).start()
        self.region = SimpleNamespace(id=uuid.uuid4(), active_model_version_id=uuid.uuid4())
        self.dataset = SimpleNamespace(id=uuid.uuid4(), region_id=self.region.id, original_filename="traffic.csv")
        self.run = SimpleNamespace(id=uuid.uuid4(), region_id=self.region.id, dataset_id=self.dataset.id, configuration_json={})
        self.model = SimpleNamespace(id=self.region.active_model_version_id, region_id=self.region.id,
                                     training_run_id=self.run.id, version="model_v1", variant="RandomForest")
        self.db = Mock()
        self.db.execute.return_value = []
        self.db.get.side_effect = lambda cls, key: {Region:self.region, ModelVersion:self.model, TrainingRun:self.run, Dataset:self.dataset}[cls]
        self.report = {"schema_version":1, "status":"completed", "explainer":"TreeExplainer",
                       "context":{"region_id":str(self.region.id),"dataset_id":str(self.dataset.id)},
                       "model_name":"RandomForest", "model_sha256":"a"*64, "final_test_used":False,
                       "sample_count":8, "created_at":"2026-10-27T03:00:00+00:00",
                       "importance":[{"feature":"hour","mean_abs_shap":20},
                                     {"feature":"hour_sin","mean_abs_shap":10},
                                     {"feature":"weather_type_Rain","mean_abs_shap":30},
                                     {"feature":"weather_type_Clear","mean_abs_shap":10},
                                     {"feature":"temperature","mean_abs_shap":30}]}

    def save_report(self):
        path = self.root / "model_shap.json"
        raw = json.dumps(self.report).encode()
        path.write_bytes(raw)
        self.run.configuration_json["shap_report"] = {
            "status":"completed", "source_report":str(path), "model_sha256":"a"*64,
            "report_sha256":hashlib.sha256(raw).hexdigest()}
        return path

    def read(self):
        return service.get_active_feature_importance(self.db, self.region.id, self.model.id)

    def test_groups_encoded_features_and_recomputes_shares(self):
        self.save_report()
        result = self.read()
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["features"][0]["label"], "Weather conditions")
        self.assertEqual(result["features"][0]["share_percent"], 40)
        self.assertAlmostEqual(sum(row["share_percent"] for row in result["features"]), 100)
        self.assertEqual(result["transformed_feature_count"], 5)
        FeatureImportanceReport.model_validate(result)
        self.db.commit.assert_not_called()

    def test_model_without_report_is_pending_and_does_not_fetch_objects(self):
        with patch.object(service, "report_bytes") as read:
            self.assertEqual(self.read()["status"], "pending")
        read.assert_not_called()

    def neural_report(self, name="LSTM"):
        self.model.variant = name
        self.run.configuration_json.update(preprocessor_file="models/preprocessor.pkl", recurrent_sequence_length=72)
        self.report.update(model_name=name, explainer="GradientExplainer", approximate=True,
                           aggregation="mean_samples_sum_timesteps_abs_shap", sequence_length=72,
                           output_units="traffic_volume")
        self.report["context"].update(training_run_id=str(self.run.id), preprocessor_sha256="b" * 64)
        self.save_report()
        self.run.configuration_json["shap_report"]["preprocessor_sha256"] = "b" * 64

    def test_neural_reports_are_read_without_loading_model_or_tensorflow(self):
        for name in ("LSTM", "GRU"):
            with self.subTest(name=name):
                self.neural_report(name)
                result = self.read()
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["sequence_length"], 72)
                self.assertEqual(result["explanation_method"], "GradientExplainer")
                FeatureImportanceReport.model_validate(result)
                self.db.commit.assert_not_called()

    def test_neural_reports_reject_wrong_run_preprocessor_sequence_or_method(self):
        for field, value in (("sequence_length", 24), ("sequence_length", True),
                             ("aggregation", "mean_samples_abs_shap"), ("explainer", "TreeExplainer"),
                             ("approximate", False), ("output_units", "scaled_target")):
            with self.subTest(field=field, value=value):
                self.neural_report()
                self.report[field] = value
                self.save_report()
                self.run.configuration_json["shap_report"]["preprocessor_sha256"] = "b" * 64
                with self.assertRaises(ApplicationError): self.read()
        for field in ("training_run_id", "preprocessor_sha256"):
            with self.subTest(context=field):
                self.neural_report()
                self.report["context"][field] = "wrong"
                self.save_report()
                self.run.configuration_json["shap_report"]["preprocessor_sha256"] = "b" * 64
                with self.assertRaises(ApplicationError): self.read()

    def day_ahead_report(self, name="GRU"):
        self.neural_report(name)
        self.report.update(sequence_length=24, aggregation="mean_samples_abs_input_shap",
                           importance=[{"feature": f"traffic_volume_lag_{hours}h", "mean_abs_shap": 30} for hours in (24, 168)]
                           + [{"feature": "hour", "mean_abs_shap": 40}])
        self.report["context"]["model_family"] = DAY_AHEAD_NETWORKS

    def save_neural_report(self):
        self.save_report()
        self.run.configuration_json["shap_report"]["preprocessor_sha256"] = "b" * 64

    def test_reports_of_the_day_ahead_networks_explain_inputs_not_time_steps(self):
        for name in ("LSTM", "GRU"):
            with self.subTest(name):
                self.day_ahead_report(name)   # the run still names the 72 hours the older networks read
                self.save_neural_report()
                result = self.read()
                self.assertEqual(result["sequence_length"], 24)
                self.assertEqual({row["label"]: row["share_percent"] for row in result["features"]},
                                 {"Past traffic volume": 60, "Time of day": 40})
                FeatureImportanceReport.model_validate(result)

    def test_a_network_report_of_the_other_kind_is_rejected(self):
        for field, value in (("sequence_length", 72), ("aggregation", "mean_samples_sum_timesteps_abs_shap")):
            with self.subTest(field):
                self.day_ahead_report()
                self.report[field] = value
                self.save_neural_report()
                with self.assertRaises(ApplicationError):
                    self.read()
        self.neural_report()
        self.report["aggregation"] = "mean_samples_abs_input_shap"
        self.save_neural_report()
        with self.assertRaises(ApplicationError):
            self.read()

    def test_neural_calendar_columns_are_grouped_and_past_traffic_is_named(self):
        rows = service.grouped_features([{"feature": name, "mean_abs_shap": 1} for name in (
            "day_of_week_sin", "day_of_week_cos", "traffic_history_value", "month_sin", "month_cos")])
        self.assertEqual(len(rows), 3)
        self.assertEqual({row["label"]: row["share_percent"] for row in rows},
                         {"Day of week": 40, "Month": 40, "Past traffic volume": 20})

    def test_inputs_of_the_day_ahead_trees_are_shown_as_calendar_and_past_target(self):
        for problem, past in ((TRAFFIC, "Past traffic volume"), (BIKE_RENTALS, "Past bike rentals")):
            with self.subTest(problem.key):
                inputs = input_columns(problem)
                groups = {row["label"]: row["features"] for row in service.grouped_features(
                    [{"feature": name, "mean_abs_shap": 1} for name in inputs], problem, DAY_AHEAD_TREES)}
                self.assertEqual(sum(map(len, groups.values())), len(inputs))
                self.assertEqual(len(groups[past]), 11)
                self.assertTrue(all(name.startswith(problem.target_column + "_") for name in groups[past]))
                self.assertEqual(groups["Day of week"], ["day", "is_weekend"])
                self.assertEqual(len(groups), 5)   # hour, day of week, month, holiday, past values
                # The Drift page lists raw columns and says which ones the active model reads.
                self.assertTrue(service.raw_feature_is_used("is_holiday", inputs, problem))
                self.assertFalse(service.raw_feature_is_used("temperature", inputs, problem))

    def test_the_report_says_whether_past_values_are_one_group(self):
        self.report["importance"] = [{"feature": f"traffic_volume_lag_{hours}h", "mean_abs_shap": score}
                                     for hours, score in ((24, 30), (168, 10))]
        for family, labels in ((DAY_AHEAD_TREES, ["Past traffic volume"]),
                               ("tree_autoregressive", ["Traffic volume lag 24h", "Traffic volume lag 168h"]),
                               (None, ["Traffic volume lag 24h", "Traffic volume lag 168h"])):
            with self.subTest(family):
                self.report["context"]["model_family"] = family
                self.save_report()
                self.assertEqual([row["label"] for row in self.read()["features"]], labels)

    def test_unknown_model_is_explicitly_unsupported(self):
        self.model.variant = "Unknown"
        self.assertEqual(self.read()["status"], "unsupported")

    def test_zero_contribution_does_not_become_accuracy_or_nan(self):
        for row in self.report["importance"]: row["mean_abs_shap"] = 0
        self.save_report()
        self.assertEqual(sum(row["share_percent"] for row in self.read()["features"]), 0)

    def test_active_model_changed_is_rejected(self):
        with self.assertRaises(ApplicationError) as error:
            service.get_feature_importance(self.db, self.region.id, uuid.uuid4())
        self.assertEqual(error.exception.code, "active_model_changed")

    def test_cross_region_model_is_rejected(self):
        self.model.region_id = uuid.uuid4()
        with self.assertRaises(ApplicationError): self.read()

    def test_report_dataset_and_digest_must_match(self):
        for wrong in ("dataset", "region", "digest", "model", "nan"):
            with self.subTest(wrong=wrong):
                report = copy.deepcopy(self.report)
                if wrong == "dataset": self.report["context"]["dataset_id"] = str(uuid.uuid4())
                if wrong == "region": self.report["context"]["region_id"] = str(uuid.uuid4())
                if wrong == "model": self.report["model_name"] = "LightGBM"
                if wrong == "nan": self.report["importance"][0]["mean_abs_shap"] = float('nan')
                path = self.save_report()
                if wrong == "digest": path.write_text('{}')
                with self.assertRaises(ApplicationError) as error: self.read()
                self.assertEqual(error.exception.code, "shap_report_invalid")
                self.report = report

    def test_rejects_path_outside_models_and_oversized_report(self):
        with self.assertRaises(ValueError): service.report_bytes(str(self.root.parent / "private.json"))
        path = self.root / "large.json"
        path.write_bytes(b'x'*(service.MAX_REPORT_BYTES+1))
        with self.assertRaises(ValueError): service.report_bytes(str(path))

    def test_reads_saved_summary_from_minio_without_local_writes(self):
        path = self.root / "nested/report.json"
        raw = b'{"probe":true}'
        client = Mock()
        client.get_object.return_value = {"ContentLength":len(raw),"Body":io.BytesIO(raw)}
        with patch.dict(os.environ,{"TRAFFIC_API_RUNTIME_BUCKET":"test-runtime"}), patch.object(service.storage,"get_s3_client",return_value=client):
            self.assertEqual(service.report_bytes(str(path)), raw)
        client.get_object.assert_called_once_with(Bucket="test-runtime",Key="models/nested/report.json")
        self.assertFalse(path.exists())

    def test_endpoint_is_admin_only_and_returns_current_model(self):
        self.save_report()
        app = FastAPI()
        register_exception_handlers(app)
        app.include_router(router,prefix="/api/v1/admin")
        app.dependency_overrides[get_db] = lambda:self.db
        client = TestClient(app)
        path = f"/api/v1/admin/regions/{self.region.id}/feature-importance"
        self.assertEqual(client.get(path).status_code,401)
        app.dependency_overrides[get_current_user] = lambda:SimpleNamespace(role=UserRole.USER)
        self.assertEqual(client.get(path).status_code,403)
        app.dependency_overrides[get_current_user] = lambda:SimpleNamespace(role=UserRole.ADMIN)
        response=client.get(path)
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["features"][0]["label"],"Weather conditions")


if __name__ == '__main__': unittest.main()
