"""One shared, cached dataset CSV reader for serving and drift (17/12/2026)."""
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend.app.services import dataset_frames, drift_monitoring, predictions

CSV = b"date_time,traffic_volume\n2026-01-01 02:00:00,3\n2026-01-01 00:00:00,1\n2026-01-01 01:00:00,2\n"


class Storage:
    def __init__(self, etag="e1"):
        self.gets = 0
        self.etag = etag

    def get_object(self, Bucket, Key):
        self.gets += 1
        return {"Body": BytesIO(CSV)}

    def head_object(self, Bucket, Key):
        return {"ETag": f'"{self.etag}"'}


class DatasetFrameTests(unittest.TestCase):
    def setUp(self):
        dataset_frames.cache_clear()
        self.addCleanup(dataset_frames.cache_clear)
        self.storage = Storage()
        patcher = patch.object(dataset_frames, "get_s3_client", return_value=self.storage)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.dataset = SimpleNamespace(storage_uri="s3://bucket/regions/r/d.csv", sha256="a" * 64)

    def test_drift_checks_reuse_the_parsed_csv(self):
        for _ in range(3):
            frame = drift_monitoring._download_dataset_frame(self.dataset)
        self.assertEqual(self.storage.gets, 1)
        self.assertEqual(frame["traffic_volume"].tolist(), [1, 2, 3])      # sorted by time
        self.assertEqual(str(frame["date_time"].dtype), "datetime64[ns]")

    def test_serving_and_drift_share_one_download_and_get_private_copies(self):
        served = predictions._download_dataset_frame(self.dataset)
        served.loc[0, "traffic_volume"] = 999
        drift = drift_monitoring._download_dataset_frame(self.dataset)
        self.assertEqual(self.storage.gets, 1)
        self.assertNotIn(999, drift["traffic_volume"].tolist())

    def test_a_new_file_version_is_downloaded_again(self):
        dataset_frames.read_csv(self.dataset.storage_uri)
        dataset_frames.read_csv(self.dataset.storage_uri)
        self.assertEqual(self.storage.gets, 1)
        self.storage.etag = "e2"
        dataset_frames.read_csv(self.dataset.storage_uri)
        self.assertEqual(self.storage.gets, 2)

    def test_uri_parsing(self):
        self.assertEqual(dataset_frames.parse_s3_uri("s3://b/x/y.csv"), ("b", "x/y.csv"))
        with self.assertRaises(ValueError):
            dataset_frames.parse_s3_uri("file:///tmp/x.csv")


if __name__ == "__main__":
    unittest.main()
