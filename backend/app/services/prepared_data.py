"""Prepared hourly data stored with a dataset (rule S1 fallback, 13/12/2026).

Serving prepares a dataset (src.time_series_preprocess.prepare_hourly_time_series)
once per pod. On the api-preview pod (1 CPU, pandas 2.3.3) the I-94 dataset took
101-106 s, more than the 90 s that the CD business probe allows for
forecast-dashboard on a fresh pod. Saving a dataset therefore also stores the
prepared result next to it:

    <dataset folder>/prepared/hourly.pkl, audit.pkl, manifest.json

Serving uses it only when the manifest names the same stored file (sha256) and the
same preparation code, pandas and numpy; otherwise it prepares from the CSV as
before. The pickles are written and read only by the system's own API pods, the
same trust as the model files they already load from this storage.
"""
from datetime import UTC, datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd

from backend.app.services.storage import get_s3_client, put_object
from src import time_series_preprocess

MANIFEST_VERSION = 1


def _fingerprint() -> str:
    digest = hashlib.sha256(Path(time_series_preprocess.__file__).read_bytes())
    digest.update(f"pandas={pd.__version__};numpy={np.__version__};v={MANIFEST_VERSION}".encode())
    return digest.hexdigest()


FINGERPRINT = _fingerprint()


def _location(storage_uri: str) -> tuple[str, str]:
    if not storage_uri.startswith("s3://"):
        raise ValueError("Dataset storage URI must start with s3://.")
    bucket, key = storage_uri[len("s3://"):].split("/", 1)
    return bucket, key.rsplit("/", 1)[0] + "/prepared"


def _get_bytes(bucket: str, key: str) -> bytes:
    return get_s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()


def _pickle(frame: pd.DataFrame) -> bytes:
    return pickle.dumps(frame, protocol=pickle.HIGHEST_PROTOCOL)


def store(storage_uri: str, dataset_sha256: str, content: bytes) -> dict:
    """Prepare the stored CSV bytes and save the result. Never raises: saving the dataset matters more."""
    started = time.perf_counter()
    try:
        bucket, prefix = _location(storage_uri)
        hourly_df, audit_df, _report = time_series_preprocess.prepare_hourly_time_series(
            pd.read_csv(BytesIO(content)), include_quality_report=False)
        seconds = round(time.perf_counter() - started, 1)
        put_object(bucket, f"{prefix}/hourly.pkl", _pickle(hourly_df), "application/octet-stream")
        put_object(bucket, f"{prefix}/audit.pkl", _pickle(audit_df), "application/octet-stream")
        manifest = {"version": MANIFEST_VERSION, "fingerprint": FINGERPRINT, "dataset_sha256": dataset_sha256,
                    "rows": len(hourly_df), "prepare_seconds": seconds,
                    "created_at": datetime.now(UTC).isoformat()}
        # The manifest goes last: without it, a half-written result is never used.
        put_object(bucket, f"{prefix}/manifest.json", json.dumps(manifest).encode("utf-8"), "application/json")
        return {"status": "stored", "seconds": seconds, "rows": len(hourly_df)}
    except Exception as error:  # the dataset itself is still saved; serving prepares from the CSV
        return {"status": "failed", "seconds": round(time.perf_counter() - started, 1),
                "reason": f"{type(error).__name__}: {error}"[:200]}


def load(storage_uri: str, dataset_sha256: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """The stored result when it matches this file and this code, otherwise None."""
    try:
        bucket, prefix = _location(storage_uri)
        manifest = json.loads(_get_bytes(bucket, f"{prefix}/manifest.json"))
        if manifest.get("fingerprint") != FINGERPRINT or manifest.get("dataset_sha256") != dataset_sha256:
            return None
        hourly_df = pickle.loads(_get_bytes(bucket, f"{prefix}/hourly.pkl"))
        audit_df = pickle.loads(_get_bytes(bucket, f"{prefix}/audit.pkl"))
        if not isinstance(hourly_df, pd.DataFrame) or not isinstance(audit_df, pd.DataFrame):
            return None
        if len(hourly_df) != manifest.get("rows") or len(audit_df) != len(hourly_df):
            return None
        return hourly_df, audit_df
    except Exception:
        return None

