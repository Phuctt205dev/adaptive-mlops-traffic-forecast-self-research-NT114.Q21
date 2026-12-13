"""Rule S1 fallback (13/12/2026): store the prepared hourly data when a dataset is saved.

Measured on the api-preview pod (1 CPU, pandas 2.3.3): preparing I-94 took 101-106 s,
over the 90 s CD business probe (scripts/cicd/role_probe.py) that a fresh pod meets
on forecast-dashboard. Serving now reads the stored result; it prepares from the CSV
as before when there is none, or when the preparation code or pandas/numpy changed.
Nothing here touches MinIO.
"""
from io import BytesIO
import json
import unittest
from unittest.mock import patch

import pandas as pd

from backend.app.services import prepared_data, predictions
from src.time_series_preprocess import prepare_hourly_time_series
from tests.test_dataset_quality import build_frame, hourly, to_csv

URI = "s3://traffic-datasets/regions/r/datasets/abc/glasgow.csv"


class FakeStore:
    def __init__(self):
        self.objects = {}

    def put(self, bucket, key, body, content_type):
        self.objects[(bucket, key)] = body
        return f"s3://{bucket}/{key}"

    def get(self, bucket, key):
        return self.objects[(bucket, key)]


def gapped_csv() -> bytes:
    times = hourly("2025-01-01", 100 * 24)
    return to_csv(build_frame(times.delete(list(range(300, 310)) + list(range(1000, 1100)))))


class StoredPreparationTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        for name, target in (("put_object", self.store.put), ("_get_bytes", self.store.get)):
            patcher = patch.object(prepared_data, name, side_effect=target)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_stored_result_equals_preparing_the_same_file(self):
        content = gapped_csv()
        status = prepared_data.store(URI, "sha", content)
        self.assertEqual(status["status"], "stored")
        self.assertEqual(sorted(key for _bucket, key in self.store.objects), [
            "regions/r/datasets/abc/prepared/audit.pkl",
            "regions/r/datasets/abc/prepared/hourly.pkl",
            "regions/r/datasets/abc/prepared/manifest.json",
        ])
        loaded = prepared_data.load(URI, "sha")
        expected = prepare_hourly_time_series(pd.read_csv(BytesIO(content)), include_quality_report=False)
        pd.testing.assert_frame_equal(loaded[0], expected[0], check_exact=True)
        pd.testing.assert_frame_equal(loaded[1], expected[1], check_exact=True)

    def test_nothing_stored_means_prepare_from_the_csv(self):
        self.assertIsNone(prepared_data.load(URI, "sha"))

    def test_a_result_for_another_file_or_another_code_version_is_not_used(self):
        prepared_data.store(URI, "sha", gapped_csv())
        self.assertIsNone(prepared_data.load(URI, "other-sha"))
        key = ("traffic-datasets", "regions/r/datasets/abc/prepared/manifest.json")
        manifest = json.loads(self.store.objects[key])
        self.store.objects[key] = json.dumps({**manifest, "fingerprint": "older-code"}).encode()
        self.assertIsNone(prepared_data.load(URI, "sha"))

    def test_a_damaged_result_is_ignored(self):
        prepared_data.store(URI, "sha", gapped_csv())
        self.store.objects[("traffic-datasets", "regions/r/datasets/abc/prepared/hourly.pkl")] = b"not a pickle"
        self.assertIsNone(prepared_data.load(URI, "sha"))

    def test_a_failed_preparation_is_reported_not_raised(self):
        status = prepared_data.store(URI, "sha", b"date_time\nnot-a-date\n")
        self.assertEqual(status["status"], "failed")
        self.assertEqual(self.store.objects, {})


class ServingTests(unittest.TestCase):
    def setUp(self):
        predictions._hourly_context_cached.cache_clear()
        self.addCleanup(predictions._hourly_context_cached.cache_clear)

    def test_serving_uses_the_stored_result_without_preparing(self):
        content = gapped_csv()
        hourly_df, audit_df, _ = prepare_hourly_time_series(pd.read_csv(BytesIO(content)), include_quality_report=False)
        with patch.object(prepared_data, "load", return_value=(hourly_df, audit_df)), \
                patch.object(predictions, "prepare_hourly_time_series") as prepare, \
                patch.object(predictions, "_download_dataset_frame_cached") as download:
            got_hourly, got_audit = predictions._hourly_context_cached(URI, "sha")
        prepare.assert_not_called()
        download.assert_not_called()
        self.assertEqual(len(got_hourly), len(hourly_df))
        self.assertTrue(got_hourly["date_time"].is_monotonic_increasing)

    def test_serving_gives_the_same_frames_either_way(self):
        content = gapped_csv()
        stored = prepare_hourly_time_series(pd.read_csv(BytesIO(content)), include_quality_report=False)[:2]
        with patch.object(prepared_data, "load", return_value=stored):
            from_store = predictions._hourly_context_cached(URI, "sha")
        predictions._hourly_context_cached.cache_clear()
        with patch.object(prepared_data, "load", return_value=None), \
                patch.object(predictions, "_download_dataset_frame_cached", return_value=pd.read_csv(BytesIO(content))):
            computed = predictions._hourly_context_cached(URI, "sha")
        for left, right in zip(from_store, computed):
            pd.testing.assert_frame_equal(left, right, check_exact=True)


class SaveTests(unittest.TestCase):
    def test_saving_a_dataset_stores_its_prepared_data(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import uuid
        from backend.app.services import datasets as dataset_service
        db = Mock()
        db.get.return_value = SimpleNamespace(id=uuid.uuid4())
        db.scalar.return_value = None
        with patch.object(dataset_service.storage, "put_object", side_effect=lambda b, k, c, t: f"s3://{b}/{k}"), \
                patch.object(prepared_data, "store", return_value={"status": "stored", "seconds": 1.0}) as store:
            dataset, report = dataset_service.upload_region_dataset(
                db, uuid.uuid4(), SimpleNamespace(id=uuid.uuid4()), "g.csv", gapped_csv(), "text/csv")
        store.assert_called_once()
        self.assertEqual(store.call_args.args[0], dataset.storage_uri)
        self.assertEqual(store.call_args.args[1], dataset.sha256)
        self.assertEqual(report["prepared"]["status"], "stored")


if __name__ == "__main__":
    unittest.main()
