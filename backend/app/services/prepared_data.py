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

Background (13/12/2026): preparing inside the save request kept the admin's page at
100% for about two minutes, and after F5 nothing showed until the dataset row was
created. Saving now creates the row first and queues the preparation here: one
dataset at a time per API pod, in a daemon thread. Storage holds the state, so every
pod and a refreshed page see the same answer:

    started.json  a pod is preparing it (stale after STALE_AFTER_SECONDS: the pod restarted)
    failed.json   this code could not prepare it (not retried until the code changes)
    manifest.json ready
"""
from datetime import UTC, datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import pickle
import queue
import threading
import time

import numpy as np
import pandas as pd

from backend.app.services.storage import get_s3_client, put_object
from src import time_series_preprocess

MANIFEST_VERSION = 1
# I-94 took 102.4 s on production; a marker older than this was left by a pod that stopped.
STALE_AFTER_SECONDS = 10 * 60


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


def _delete(bucket: str, key: str) -> None:
    get_s3_client().delete_object(Bucket=bucket, Key=key)


def _now() -> float:
    return time.time()


def _is_missing(error: Exception) -> bool:
    code = str(getattr(error, "response", {}).get("Error", {}).get("Code", ""))
    return code in {"NoSuchKey", "404", "NotFound"}


def _read_json(bucket: str, key: str) -> dict | None:
    """The stored JSON, or None when the file is not there. Other storage errors raise."""
    try:
        return json.loads(_get_bytes(bucket, key))
    except Exception as error:
        if _is_missing(error):
            return None
        raise


def _matches(record: dict | None, dataset_sha256: str) -> bool:
    return bool(record) and record.get("fingerprint") == FINGERPRINT and record.get("dataset_sha256") == dataset_sha256


def _put_json(bucket: str, key: str, value: dict) -> None:
    put_object(bucket, key, json.dumps(value).encode("utf-8"), "application/json")


def _pickle(frame: pd.DataFrame) -> bytes:
    return pickle.dumps(frame, protocol=pickle.HIGHEST_PROTOCOL)


def store(storage_uri: str, dataset_sha256: str, content: bytes, still_wanted=None) -> dict:
    """Prepare the stored CSV bytes and save the result. Never raises: saving the dataset matters more.

    still_wanted, when given, is asked before the manifest is written; False means the
    dataset was deleted meanwhile, so the result is removed instead of left behind.
    """
    started = time.perf_counter()
    try:
        bucket, prefix = _location(storage_uri)
        hourly_df, audit_df, _report = time_series_preprocess.prepare_hourly_time_series(
            pd.read_csv(BytesIO(content)), include_quality_report=False)
        seconds = round(time.perf_counter() - started, 1)
        put_object(bucket, f"{prefix}/hourly.pkl", _pickle(hourly_df), "application/octet-stream")
        put_object(bucket, f"{prefix}/audit.pkl", _pickle(audit_df), "application/octet-stream")
        if still_wanted is not None and not still_wanted():
            for name in ("hourly.pkl", "audit.pkl"):
                _delete(bucket, f"{prefix}/{name}")
            return {"status": "skipped", "seconds": seconds, "reason": "The dataset was deleted while preparing."}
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



# ---- background preparation and its status (13/12/2026) ----

_known: dict[tuple[str, str], str] = {}   # final answers only: ready / failed for this code
_pending: set[tuple[str, str]] = set()    # queued or running on this pod
_lock = threading.Lock()
_queue: queue.Queue = queue.Queue()
_worker: threading.Thread | None = None


def status(storage_uri: str, dataset_sha256: str) -> str:
    """ready, preparing, failed, missing (nobody is preparing it) or unknown (storage did not answer)."""
    key = (storage_uri, dataset_sha256)
    with _lock:
        if key in _known:
            return _known[key]
        if key in _pending:
            return "preparing"
    try:
        bucket, prefix = _location(storage_uri)
        if _matches(_read_json(bucket, f"{prefix}/manifest.json"), dataset_sha256):
            answer = "ready"
        elif _matches(_read_json(bucket, f"{prefix}/failed.json"), dataset_sha256):
            answer = "failed"
        else:
            started = _read_json(bucket, f"{prefix}/started.json")
            fresh = _matches(started, dataset_sha256) and _now() - float(started.get("started_at", 0)) < STALE_AFTER_SECONDS
            return "preparing" if fresh else "missing"
    except Exception:
        return "unknown"
    with _lock:
        _known[key] = answer
    return answer


def ensure(storage_uri: str, dataset_sha256: str) -> str:
    """The status, after queueing the preparation of a dataset that nobody is preparing."""
    current = status(storage_uri, dataset_sha256)
    if current == "missing":
        submit(storage_uri, dataset_sha256)
        return "preparing"
    return current


def submit(storage_uri: str, dataset_sha256: str, content: bytes | None = None) -> bool:
    """Queue one preparation; False when this pod already has it queued."""
    global _worker
    key = (storage_uri, dataset_sha256)
    with _lock:
        if key in _pending:
            return False
        _pending.add(key)
        _known.pop(key, None)
        _queue.put((storage_uri, dataset_sha256, content))
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, name="prepared-data", daemon=True)
            _worker.start()
    return True


def wait_idle(timeout: float) -> bool:
    """For tests and diagnostics: True when the queue emptied within timeout seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _lock:
            if not _pending:
                return True
        time.sleep(0.01)
    return False


def _work() -> None:
    while True:
        storage_uri, dataset_sha256, content = _queue.get()
        try:
            _prepare(storage_uri, dataset_sha256, content)
        except Exception:
            pass  # the next status read finds no manifest and no marker, and queues it again
        finally:
            with _lock:
                _pending.discard((storage_uri, dataset_sha256))
            _queue.task_done()


def _source(storage_uri: str) -> tuple[str, str]:
    bucket, key = storage_uri[len("s3://"):].split("/", 1)
    return bucket, key


def _prepare(storage_uri: str, dataset_sha256: str, content: bytes | None) -> None:
    bucket, prefix = _location(storage_uri)
    marker = {"fingerprint": FINGERPRINT, "dataset_sha256": dataset_sha256}
    _put_json(bucket, f"{prefix}/started.json", {**marker, "started_at": _now()})
    try:
        if content is None:
            try:
                content = _get_bytes(*_source(storage_uri))
            except Exception as error:
                if not _is_missing(error):
                    raise  # storage did not answer: try again on a later status read
                _put_json(bucket, f"{prefix}/failed.json", {**marker, "reason": "The stored CSV file is missing."})
                return

        def still_wanted() -> bool:
            try:
                _get_bytes(*_source(storage_uri))
                return True
            except Exception as error:
                return not _is_missing(error)

        result = store(storage_uri, dataset_sha256, content, still_wanted=still_wanted)
        if result["status"] == "failed":
            _put_json(bucket, f"{prefix}/failed.json", {**marker, "reason": result.get("reason", "")})
    finally:
        _delete(bucket, f"{prefix}/started.json")
