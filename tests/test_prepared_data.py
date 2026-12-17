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

    def delete(self, bucket, key):
        self.objects.pop((bucket, key), None)


def gapped_csv() -> bytes:
    times = hourly("2025-01-01", 100 * 24)
    return to_csv(build_frame(times.delete(list(range(300, 310)) + list(range(1000, 1100)))))


class StoredPreparationTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        for name, target in (("put_object", self.store.put), ("_get_bytes", self.store.get),
                             ("_delete", self.store.delete)):
            patcher = patch.object(prepared_data, name, side_effect=target)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_stored_result_equals_preparing_the_same_file(self):
        content = gapped_csv()
        status = prepared_data.store(URI, "sha", content)
        self.assertEqual(status["status"], "stored")
        self.assertEqual(sorted(key for _bucket, key in self.store.objects), [
            "regions/r/datasets/abc/prepared/audit.parquet",
            "regions/r/datasets/abc/prepared/hourly.parquet",
            "regions/r/datasets/abc/prepared/manifest.json",
        ])
        self.assertEqual(json.loads(self.store.objects[("traffic-datasets", "regions/r/datasets/abc/prepared/manifest.json")])["format"], "parquet")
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
        self.store.objects[("traffic-datasets", "regions/r/datasets/abc/prepared/hourly.parquet")] = b"not parquet"
        self.assertIsNone(prepared_data.load(URI, "sha"))

    def test_parquet_round_trips_dtypes_index_and_time_zones_exactly(self):
        hourly_df, audit_df, _ = prepare_hourly_time_series(pd.read_csv(BytesIO(gapped_csv())),
                                                            include_quality_report=False)
        for frame in (hourly_df, audit_df):
            back = prepared_data.from_parquet_bytes(prepared_data.to_parquet_bytes(frame))
            pd.testing.assert_frame_equal(back, frame, check_exact=True)
            self.assertEqual(list(back.dtypes), list(frame.dtypes))
        indexed = pd.DataFrame({"value": [1.5, None, 3.0], "label": ["a", None, "c"]},
                               index=pd.date_range("2026-03-29 00:00", periods=3, freq="h", tz="Europe/Berlin",
                                                   name="date_time"))
        back = prepared_data.from_parquet_bytes(prepared_data.to_parquet_bytes(indexed))
        pd.testing.assert_frame_equal(back, indexed, check_exact=True, check_freq=False)
        self.assertEqual(str(back.index.tz), "Europe/Berlin")

    def test_a_result_stored_as_pickles_is_read_once_and_rewritten_as_parquet(self):
        import pickle
        content = gapped_csv()
        hourly_df, audit_df, _ = prepare_hourly_time_series(pd.read_csv(BytesIO(content)), include_quality_report=False)
        prefix = "regions/r/datasets/abc/prepared"
        self.store.objects[("traffic-datasets", f"{prefix}/hourly.pkl")] = pickle.dumps(hourly_df)
        self.store.objects[("traffic-datasets", f"{prefix}/audit.pkl")] = pickle.dumps(audit_df)
        self.store.objects[("traffic-datasets", f"{prefix}/manifest.json")] = json.dumps({
            "version": 1, "fingerprint": prepared_data.FINGERPRINT, "dataset_sha256": "sha",
            "rows": len(hourly_df)}).encode()   # written before 17/12/2026: no "format"
        first = prepared_data.load(URI, "sha")
        pd.testing.assert_frame_equal(first[0], hourly_df, check_exact=True)
        self.assertEqual(sorted(key.rsplit("/", 1)[1] for _bucket, key in self.store.objects),
                         ["audit.parquet", "hourly.parquet", "manifest.json"])
        with patch("pickle.loads", side_effect=AssertionError("no pickle after conversion")):
            second = prepared_data.load(URI, "sha")
        for left, right in zip(second, (hourly_df, audit_df)):
            pd.testing.assert_frame_equal(left, right, check_exact=True)

    def test_new_preparation_code_misses_old_pickles_and_cleans_them_up(self):
        import pickle
        content = gapped_csv()
        hourly_df, audit_df, _ = prepare_hourly_time_series(pd.read_csv(BytesIO(content)), include_quality_report=False)
        prefix = "regions/r/datasets/abc/prepared"
        self.store.objects[("traffic-datasets", f"{prefix}/hourly.pkl")] = pickle.dumps(hourly_df)
        self.store.objects[("traffic-datasets", f"{prefix}/audit.pkl")] = pickle.dumps(audit_df)
        self.store.objects[("traffic-datasets", f"{prefix}/manifest.json")] = json.dumps({
            "version": 1, "fingerprint": "older-preparation-code", "dataset_sha256": "sha",
            "rows": len(hourly_df)}).encode()
        with patch("pickle.loads", side_effect=AssertionError("an outdated result is never unpickled")):
            self.assertIsNone(prepared_data.load(URI, "sha"))     # a plain cache miss
        self.assertEqual(prepared_data.store_frames(URI, "sha", hourly_df, audit_df)["status"], "stored")
        self.assertEqual(sorted(key.rsplit("/", 1)[1] for _bucket, key in self.store.objects),
                         ["audit.parquet", "hourly.parquet", "manifest.json"])
        self.assertIsNotNone(prepared_data.load(URI, "sha"))

    def test_serving_can_store_frames_it_prepared_itself(self):
        content = gapped_csv()
        hourly_df, audit_df, _ = prepare_hourly_time_series(pd.read_csv(BytesIO(content)), include_quality_report=False)
        self.assertEqual(prepared_data.store_frames(URI, "sha", hourly_df, audit_df)["status"], "stored")
        self.assertEqual(prepared_data.store_frames(URI, "sha", hourly_df, audit_df)["status"], "exists")
        pd.testing.assert_frame_equal(prepared_data.load(URI, "sha")[1], audit_df, check_exact=True)

    def test_a_failed_preparation_is_reported_not_raised(self):
        status = prepared_data.store(URI, "sha", b"date_time\nnot-a-date\n")
        self.assertEqual(status["status"], "failed")
        self.assertEqual(self.store.objects, {})


class ServingTests(unittest.TestCase):
    def setUp(self):
        predictions._hourly_context_cached.cache_clear()
        self.addCleanup(predictions._hourly_context_cached.cache_clear)
        # Serving stores what it prepared in a background thread; keep it out of other tests.
        patcher = patch.object(prepared_data, "submit_frames")
        self.write_back = patcher.start()
        self.addCleanup(patcher.stop)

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
        self.assertEqual(self.write_back.call_args.args[:2], (URI, "sha"))
        for left, right in zip(from_store, computed):
            pd.testing.assert_frame_equal(left, right, check_exact=True)


# Saving now prepares in the background: tests/test_progress_survives_refresh.py.


if __name__ == "__main__":
    unittest.main()
