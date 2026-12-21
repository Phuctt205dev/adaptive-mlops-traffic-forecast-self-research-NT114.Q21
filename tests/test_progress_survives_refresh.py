"""Work that an admin starts survives a page refresh (13/12/2026).

Reported on production: saving I-94 in Minneapolis stayed at 100% for about two
minutes, and after F5 the page showed nothing until the dataset appeared about three
minutes later. The server prepared the hourly data (102.4 s, rule S1) before it created
the dataset row. Now:

- saving creates the dataset row within seconds and prepares the hours in the
  background, one dataset at a time per API pod;
- the dataset list says, from storage, whether the hours are ready, being prepared,
  or could not be prepared, so a refreshed page shows the same state;
- a second manual run in a region that is already training is refused (409), because
  after F5 the Train button came back and Airflow would only queue the second run;
- the time zone lookup uses timeapi.io's current address.

Nothing here touches MinIO, Airflow or the network.
"""
from contextlib import ExitStack
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from botocore.exceptions import ClientError
import httpx

from backend.app.core.errors import ApplicationError
from backend.app.services import prepared_data
from tests.test_prepared_data import gapped_csv

URI = "s3://traffic-datasets/regions/r/datasets/abc/glasgow.csv"
PREFIX = ("traffic-datasets", "regions/r/datasets/abc/prepared")


def missing(key):
    return ClientError({"Error": {"Code": "NoSuchKey", "Message": key}}, "GetObject")


class FakeStore:
    """MinIO as a dict; a missing key raises like boto3 does."""

    def __init__(self):
        self.objects = {}

    def put(self, bucket, key, body, content_type):
        self.objects[(bucket, key)] = body
        return f"s3://{bucket}/{key}"

    def get(self, bucket, key):
        if (bucket, key) not in self.objects:
            raise missing(key)
        return self.objects[(bucket, key)]

    def delete(self, bucket, key):
        self.objects.pop((bucket, key), None)

    def has(self, name):
        return (PREFIX[0], f"{PREFIX[1]}/{name}") in self.objects

    def json(self, name):
        return json.loads(self.objects[(PREFIX[0], f"{PREFIX[1]}/{name}")])

    def put_json(self, name, value):
        self.objects[(PREFIX[0], f"{PREFIX[1]}/{name}")] = json.dumps(value).encode()


class StoreTestCase(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        self.store.put("traffic-datasets", "regions/r/datasets/abc/glasgow.csv", gapped_csv(), "text/csv")
        for name, target in (("put_object", self.store.put), ("_get_bytes", self.store.get),
                             ("_delete", self.store.delete)):
            patcher = patch.object(prepared_data, name, side_effect=target)
            patcher.start()
            self.addCleanup(patcher.stop)
        prepared_data._known.clear()
        prepared_data._recent.clear()
        self.addCleanup(prepared_data._known.clear)
        self.addCleanup(prepared_data._recent.clear)


class PreparedStatusTests(StoreTestCase):
    def test_nothing_stored_is_missing(self):
        self.assertEqual(prepared_data.status(URI, "sha"), "missing")

    def test_a_matching_manifest_is_ready(self):
        prepared_data.store(URI, "sha", gapped_csv())
        self.assertEqual(prepared_data.status(URI, "sha"), "ready")

    def test_a_manifest_for_other_code_or_another_file_is_missing(self):
        prepared_data.store(URI, "sha", gapped_csv())
        self.assertEqual(prepared_data.status(URI, "other-sha"), "missing")
        manifest = self.store.json("manifest.json")
        self.store.put_json("manifest.json", {**manifest, "fingerprint": "old"})
        prepared_data._known.clear()
        prepared_data._recent.clear()
        self.assertEqual(prepared_data.status(URI, "sha"), "missing")

    def test_a_fresh_start_marker_from_any_pod_is_preparing(self):
        self.store.put_json("started.json", {"fingerprint": prepared_data.FINGERPRINT, "dataset_sha256": "sha",
                                             "started_at": prepared_data._now()})
        self.assertEqual(prepared_data.status(URI, "sha"), "preparing")

    def test_a_stale_start_marker_left_by_a_restarted_pod_is_missing_again(self):
        self.store.put_json("started.json", {"fingerprint": prepared_data.FINGERPRINT, "dataset_sha256": "sha",
                                             "started_at": prepared_data._now() - prepared_data.STALE_AFTER_SECONDS - 1})
        self.assertEqual(prepared_data.status(URI, "sha"), "missing")

    def test_a_failure_with_this_code_is_failed_and_with_older_code_is_tried_again(self):
        self.store.put_json("failed.json", {"fingerprint": prepared_data.FINGERPRINT, "dataset_sha256": "sha",
                                            "reason": "ValueError: x"})
        self.assertEqual(prepared_data.status(URI, "sha"), "failed")
        self.store.put_json("failed.json", {"fingerprint": "old", "dataset_sha256": "sha", "reason": "x"})
        prepared_data._known.clear()
        prepared_data._recent.clear()
        self.assertEqual(prepared_data.status(URI, "sha"), "missing")

    def test_storage_that_does_not_answer_is_unknown_and_nothing_is_started(self):
        with patch.object(prepared_data, "_get_bytes", side_effect=ConnectionError("down")), \
                patch.object(prepared_data, "submit") as submit:
            self.assertEqual(prepared_data.ensure(URI, "sha"), "unknown")
        submit.assert_not_called()

    def test_ensure_starts_a_missing_dataset_once_and_leaves_a_ready_one(self):
        with patch.object(prepared_data, "submit", return_value=True) as submit:
            self.assertEqual(prepared_data.ensure(URI, "sha"), "preparing")
        submit.assert_called_once_with(URI, "sha", profile=None)
        prepared_data.store(URI, "sha", gapped_csv())
        with patch.object(prepared_data, "submit") as submit:
            self.assertEqual(prepared_data.ensure(URI, "sha"), "ready")
        submit.assert_not_called()


class BackgroundPreparationTests(StoreTestCase):
    def test_preparing_writes_the_manifest_and_removes_the_start_marker(self):
        prepared_data._prepare(URI, "sha", gapped_csv())
        self.assertTrue(self.store.has("manifest.json"))
        self.assertFalse(self.store.has("started.json"))
        self.assertEqual(prepared_data.status(URI, "sha"), "ready")
        self.assertIsNotNone(prepared_data.load(URI, "sha"))

    def test_a_dataset_found_without_prepared_data_is_read_from_storage(self):
        prepared_data._prepare(URI, "sha", None)
        self.assertEqual(prepared_data.status(URI, "sha"), "ready")

    def test_a_failure_is_recorded_so_it_is_not_retried_in_a_loop(self):
        with patch.object(prepared_data.time_series_preprocess, "prepare_hourly_time_series",
                          side_effect=ValueError("bad")):
            prepared_data._prepare(URI, "sha", gapped_csv())
        self.assertEqual(self.store.json("failed.json")["dataset_sha256"], "sha")
        self.assertFalse(self.store.has("manifest.json"))
        self.assertFalse(self.store.has("started.json"))
        self.assertEqual(prepared_data.status(URI, "sha"), "failed")

    def test_a_dataset_deleted_while_preparing_leaves_no_files_behind(self):
        real_store = prepared_data.store

        def delete_region_meanwhile(*args, **kwargs):
            self.store.delete("traffic-datasets", "regions/r/datasets/abc/glasgow.csv")
            return real_store(*args, **kwargs)

        with patch.object(prepared_data, "store", side_effect=delete_region_meanwhile):
            prepared_data._prepare(URI, "sha", gapped_csv())
        self.assertEqual([key for key in self.store.objects if key[1].startswith(PREFIX[1])], [])

    def test_the_worker_prepares_each_dataset_once_even_when_asked_twice(self):
        # The mocked preparation waits until both requests were made; otherwise it could
        # finish first, and a request after completion rightly prepares again.
        release = threading.Event()
        self.addCleanup(release.set)
        with patch.object(prepared_data, "_prepare", side_effect=lambda *a: release.wait(5)) as prepare:
            self.assertTrue(prepared_data.submit(URI, "sha", b"csv"))
            self.assertFalse(prepared_data.submit(URI, "sha", b"csv"))
            release.set()
            self.assertTrue(prepared_data.wait_idle(5))
        prepare.assert_called_once_with(URI, "sha", b"csv", None)

    def test_a_request_after_completion_is_prepared_again(self):
        with patch.object(prepared_data, "_prepare") as prepare:
            self.assertTrue(prepared_data.submit(URI, "sha", b"csv"))
            self.assertTrue(prepared_data.wait_idle(5))
            self.assertTrue(prepared_data.submit(URI, "sha", b"csv"))
            self.assertTrue(prepared_data.wait_idle(5))
        self.assertEqual(prepare.call_count, 2)

    def test_while_queued_on_this_pod_the_status_is_preparing(self):
        with patch.object(prepared_data, "_prepare", side_effect=lambda *a: self.assertEqual(
                prepared_data.status(URI, "sha"), "preparing")) as prepare:
            prepared_data.submit(URI, "sha", b"csv")
            self.assertTrue(prepared_data.wait_idle(5))
        prepare.assert_called_once()


class SaveReturnsQuicklyTests(unittest.TestCase):
    def test_saving_creates_the_dataset_first_and_prepares_afterwards(self):
        from backend.app.services import datasets as dataset_service
        db = Mock()
        db.get.return_value = SimpleNamespace(id=uuid.uuid4())
        db.scalar.return_value = None
        order = []
        db.commit.side_effect = lambda: order.append("commit")
        with patch.object(dataset_service.storage, "put_object", side_effect=lambda b, k, c, t: f"s3://{b}/{k}"), \
                patch.object(prepared_data, "store") as inline, \
                patch.object(prepared_data, "submit", side_effect=lambda *a, **_: order.append("submit")) as submit:
            dataset, report = dataset_service.upload_region_dataset(
                db, uuid.uuid4(), SimpleNamespace(id=uuid.uuid4()), "g.csv", gapped_csv(), "text/csv")
        inline.assert_not_called()
        self.assertEqual(order, ["commit", "submit"])
        self.assertEqual(submit.call_args.args[:2], (dataset.storage_uri, dataset.sha256))
        self.assertEqual(submit.call_args.args[2], gapped_csv())
        self.assertEqual(report["prepared"]["status"], "background")

    def test_the_dataset_list_says_whether_each_dataset_is_ready_for_forecasts(self):
        from backend.app.api.routes import datasets as route
        now = __import__("datetime").datetime(2026, 12, 13)
        rows = [SimpleNamespace(id=uuid.uuid4(), region_id=uuid.uuid4(), contract_version="traffic-training-csv/v1", original_filename=name,
                                storage_uri=f"s3://b/{name}", sha256=name, dvc_rev=None, row_count=1, start_at=now,
                                end_at=now, status="valid", quality_report_uri=None, validation_error=None,
                                uploaded_by=uuid.uuid4(), created_at=now, updated_at=now)
                for name in ("a.csv", "b.csv")]
        states = {"a.csv": "ready", "b.csv": "preparing"}
        with patch.object(route.dataset_service, "list_region_datasets", return_value=(rows, 2)), \
                patch.object(prepared_data, "status", side_effect=lambda uri, sha, **_: states[sha]), \
                patch.object(prepared_data, "submit") as submit, \
                patch.object(prepared_data, "ensure") as ensure:
            result = route.list_region_datasets(uuid.uuid4(), page=1, page_size=20, db=Mock())
        self.assertEqual([item.prepared_status for item in result.items], ["ready", "preparing"])
        # Listing is read-only: it never queues work (17/12/2026).
        submit.assert_not_called()
        ensure.assert_not_called()


class OneRunPerRegionTests(unittest.TestCase):
    def trigger(self, running, existing=None, **payload):
        from backend.app.api.routes import datasets as route
        from backend.app.core.config import Settings
        from backend.app.schemas.model_version import TrainingRunCreate
        database = Mock()
        database.scalar.return_value = uuid.uuid4() if running else None
        request = TrainingRunCreate(train_start_date="2026-03-01", train_end_date="2026-06-01", **payload)
        with ExitStack() as stack:
            stack.enter_context(patch.object(route, "get_settings", return_value=Settings(
                training_control_enabled=True, cloud_training_enabled=True)))
            stack.enter_context(patch.object(route.dataset_service, "get_dataset_or_404", return_value=SimpleNamespace(
                id=uuid.uuid4(), region_id=uuid.uuid4())))
            stack.enter_context(patch("backend.app.services.training_submission.existing_submission",
                                      return_value=existing))
            stack.enter_context(patch.object(route.dataset_quality, "require_training_window"))
            self.create = stack.enter_context(patch.object(route.model_registry, "create_queued_training_run"))
            self.dispatch = stack.enter_context(patch.object(route.airflow_client, "trigger_dag", return_value={}))
            stack.enter_context(patch.object(route, "TrainingRunTriggerResponse", side_effect=lambda **kwargs: kwargs))
            return route.trigger_dataset_training(uuid.uuid4(), request, db=database,
                                                  admin=SimpleNamespace(id=uuid.uuid4()))

    def test_a_second_run_in_a_region_that_is_training_is_refused(self):
        with self.assertRaises(ApplicationError) as caught:
            self.trigger(running=True)
        self.assertEqual(caught.exception.code, "training_already_running")
        self.assertEqual(caught.exception.status_code, 409)
        self.assertIn("Training Monitor", caught.exception.message)
        self.create.assert_not_called()
        self.dispatch.assert_not_called()

    def test_a_region_with_no_running_run_starts_training(self):
        self.trigger(running=False)
        self.create.assert_called_once()
        self.dispatch.assert_called_once()

    def test_a_retried_request_still_gets_its_own_run_back_while_it_is_running(self):
        existing = SimpleNamespace(id=uuid.uuid4(), airflow_dag_run_id="training-x")
        result = self.trigger(running=True, existing=existing)
        self.assertIs(result["training_run"], existing)
        self.create.assert_not_called()

    def test_the_check_looks_only_at_unfinished_runs_of_the_same_region(self):
        from backend.app.db.models import TrainingRunStatus
        from backend.app.services import training_submission
        self.assertEqual(set(training_submission.UNFINISHED_STATUSES), {
            TrainingRunStatus.QUEUED, TrainingRunStatus.VALIDATING, TrainingRunStatus.PREPROCESSING,
            TrainingRunStatus.TRAINING, TrainingRunStatus.EVALUATING})


class TimeZoneAddressTests(unittest.TestCase):
    def test_the_lookup_uses_timeapi_current_address(self):
        from backend.app.services import regions as region_service
        from tests.test_region_lookup import GLASGOW
        paths = []

        def handle(request):
            paths.append((request.url.host, request.url.path))
            body = GLASGOW if request.url.host == "nominatim.openstreetmap.org" else {"timezone": "Europe/London"}
            return httpx.Response(200, json=body, request=request)

        with patch.object(region_service, "_lookup_transport", return_value=httpx.MockTransport(handle)):
            result = region_service.lookup_region("Glasgow")
        self.assertIn(("timeapi.io", "/api/v1/timezone/coordinate"), paths)
        self.assertEqual(result["timezone"], "Europe/London")


if __name__ == "__main__":
    unittest.main()
