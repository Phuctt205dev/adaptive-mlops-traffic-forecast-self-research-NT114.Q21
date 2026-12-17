"""One place to read a stored dataset CSV from object storage, with a process cache.

Serving (predictions, model quality, naive baseline) and drift monitoring used to keep
their own copies of ``_parse_s3_uri``/``_download_dataset_frame``; drift re-downloaded
and re-parsed the whole CSV on every check.

The cache is keyed by ``(storage URI, content version)``. For a :class:`Dataset` row the
version is its ``sha256``: the hash of the exact stored bytes, which is immutable and
stronger than an S3 ETag, and costs no extra request. For a bare URI the object's ETag
(from a HEAD request) is used. Callers always receive a copy, so the cached frame can
never be modified by a caller.
"""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO

import pandas as pd

from backend.app.services.storage import get_s3_client

CACHE_SIZE = 8


def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError("Only s3:// dataset URIs are supported.")
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    return bucket, key


@lru_cache(maxsize=CACHE_SIZE)
def read_csv_cached(storage_uri: str, version: str) -> pd.DataFrame:
    """The parsed CSV for this URI and content version. Do not mutate the result."""
    bucket, key = parse_s3_uri(storage_uri)
    response = get_s3_client().get_object(Bucket=bucket, Key=key)
    return pd.read_csv(BytesIO(response["Body"].read()))


def object_version(storage_uri: str) -> str:
    bucket, key = parse_s3_uri(storage_uri)
    head = get_s3_client().head_object(Bucket=bucket, Key=key)
    return str(head.get("ETag", "")).strip('"')


def read_csv(storage_uri: str, version: str | None = None) -> pd.DataFrame:
    """A private copy of the CSV. Without ``version`` the current ETag is looked up."""
    return read_csv_cached(storage_uri, version or object_version(storage_uri)).copy()


def dataset_frame(dataset) -> pd.DataFrame:
    """A private copy of a dataset's stored CSV, as stored (unsorted, raw dtypes)."""
    return read_csv(dataset.storage_uri, dataset.sha256)


def dataset_frame_by_time(dataset) -> pd.DataFrame:
    """A private copy with ``date_time`` parsed and rows sorted by time."""
    frame = dataset_frame(dataset)
    frame["date_time"] = pd.to_datetime(frame["date_time"], errors="raise")
    return frame.sort_values("date_time")


def cache_clear() -> None:
    read_csv_cached.cache_clear()
