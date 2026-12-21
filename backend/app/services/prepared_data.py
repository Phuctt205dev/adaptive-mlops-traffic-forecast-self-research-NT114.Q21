"""Prepared hourly data stored with a dataset (rule S1 fallback, 13/12/2026).

Serving prepares a dataset (src.time_series_preprocess.prepare_hourly_time_series)
once per pod. On the api-preview pod (1 CPU, pandas 2.3.3) the I-94 dataset took
101-106 s, more than the 90 s that the CD business probe allows for
forecast-dashboard on a fresh pod. Saving a dataset therefore also stores the
prepared result next to it:

    <dataset folder>/prepared/hourly.parquet, audit.parquet, manifest.json

Serving uses it only when the manifest names the same stored file (sha256) and the
same preparation code, pandas and numpy; otherwise it prepares from the CSV as
before.

Format (17/12/2026): the frames are Parquet (pyarrow), not pickles, so reading storage
can never execute code. ``store`` reads every file back before writing the manifest
and refuses a result that does not round-trip exactly (dtypes, index, values).
Results written before that (``hourly.pkl``/``audit.pkl``, manifest without
``format``) are still read, once: ``load`` rewrites them as Parquet, then removes the
pickles.

Background (13/12/2026): preparing inside the save request kept the admin's page at
100% for about two minutes, and after F5 nothing showed until the dataset row was
created. Saving now creates the row first and queues the preparation here: one
dataset at a time per API pod, in a daemon thread. Storage holds the state, so every
pod and a refreshed page see the same answer:

    started.json  a pod is preparing it (stale after STALE_AFTER_SECONDS: the pod restarted)
    failed.json   this code could not prepare it (not retried until the code changes)
    manifest.json ready

Reading the status (``status``) never starts work: the dataset list calls it for every
row, so final answers are remembered and the others for ``STATUS_TTL_SECONDS``.
Preparation is started by saving a dataset, by ``ensure`` (the explicit "prepare"
admin endpoint) and by serving, which stores what it had to compute from the CSV.
"""
from datetime import UTC, datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import logging
import pickle
import queue
import threading
import time

import numpy as np
import pandas as pd

from backend.app.services.storage import get_s3_client, put_object
from src import problem_profiles, time_series_preprocess

logger = logging.getLogger(__name__)

# Part of FINGERPRINT: raising it would discard every stored result. The file format is
# recorded separately (FORMAT), so moving from pickle to Parquet keeps old results usable.
MANIFEST_VERSION = 1
FORMAT = "parquet"
FRAMES = ("hourly", "audit")
# I-94 took 102.4 s on production; a marker older than this was left by a pod that stopped.
STALE_AFTER_SECONDS = 10 * 60
# Non-final status answers (preparing/missing/unknown) are reused this long by the list.
STATUS_TTL_SECONDS = 15


def _fingerprint() -> str:
    digest = hashlib.sha256(Path(time_series_preprocess.__file__).read_bytes())
    digest.update(f"pandas={pd.__version__};numpy={np.__version__};v={MANIFEST_VERSION}".encode())
    return digest.hexdigest()


FINGERPRINT = _fingerprint()

# Fingerprints of older preparation code whose traffic results are identical to this
# code's, so stored traffic results stay usable. 21/12/2026 (problem profiles): the code
# on master 340b699 with pandas 2.3.3 / numpy 2.4.6, the production libraries. Proof:
# tests/test_problem_profile_equivalence.py compares both codes row by row on the real
# Glasgow and I-94 files. Without this every region would prepare again after release
# (I-94 about 100 s on a pod, longer than the delivery check waits).
COMPATIBLE_TRAFFIC_FINGERPRINTS = frozenset({
    "9a2fcd840ea746a182386bb7a02af74dcdec3ce1913f8a869fb6552513ea90c0",
})


def fingerprint(profile=None) -> str:
    """Fingerprint of results prepared for one problem; traffic keeps the plain code fingerprint."""
    profile = problem_profiles.DEFAULT_PROFILE if profile is None else profile
    if profile.key == problem_profiles.DEFAULT_PROFILE.key and profile == problem_profiles.DEFAULT_PROFILE:
        return FINGERPRINT
    digest = hashlib.sha256(FINGERPRINT.encode())
    digest.update(json.dumps(profile.to_dict(), sort_keys=True).encode())
    return digest.hexdigest()


def _accepted(profile=None) -> set[str]:
    current = fingerprint(profile)
    return {current, *COMPATIBLE_TRAFFIC_FINGERPRINTS} if current == FINGERPRINT else {current}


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


def _matches(record: dict | None, dataset_sha256: str, profile=None) -> bool:
    return (bool(record) and record.get("fingerprint") in _accepted(profile)
            and record.get("dataset_sha256") == dataset_sha256)


def _put_json(bucket: str, key: str, value: dict) -> None:
    put_object(bucket, key, json.dumps(value).encode("utf-8"), "application/json")


# Parquet keeps "missing" but not which Python object stood for it in an object column
# (None, NaN or pd.NA; prepare_hourly_time_series's is_holiday holds both pd.NA and NaN).
# The markers are saved in the file's metadata (the most common one per column, plus the
# row positions of any other) and put back on reading.
_MISSING_KEY = b"traffic.missing_markers"
_MISSING_MARKERS = {"None": None, "NaN": float("nan"), "NA": pd.NA, "NaT": pd.NaT}


def _missing_marker(value) -> str:
    if value is None:
        return "None"
    if value is pd.NA:
        return "NA"
    if value is pd.NaT:
        return "NaT"
    return "NaN"


def _missing_markers(frame: pd.DataFrame) -> dict:
    markers = {}
    for position, dtype in enumerate(frame.dtypes):
        if dtype != object:
            continue
        values = frame.iloc[:, position].to_numpy(dtype=object)
        rows = np.flatnonzero(pd.isna(values))
        if not len(rows):
            continue
        kinds: dict[str, list[int]] = {}
        for row in rows:
            kinds.setdefault(_missing_marker(values[row]), []).append(int(row))
        default = max(kinds, key=lambda kind: len(kinds[kind]))
        markers[str(frame.columns[position])] = {
            "default": default,
            "rows": {kind: positions for kind, positions in kinds.items() if kind != default},
        }
    return markers


def to_parquet_bytes(frame: pd.DataFrame) -> bytes:
    """Parquet bytes that read back to an identical frame (dtypes, index, values), or raise."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(frame, preserve_index=None)
    metadata = {**(table.schema.metadata or {}), _MISSING_KEY: json.dumps(_missing_markers(frame)).encode()}
    buffer = BytesIO()
    pq.write_table(table.replace_schema_metadata(metadata), buffer)
    data = buffer.getvalue()
    # Values, dtypes, column and index names/types/time zones must match; an index
    # ``freq`` is derived metadata that Parquet does not keep.
    pd.testing.assert_frame_equal(from_parquet_bytes(data), frame, check_exact=True, check_freq=False)
    return data


def from_parquet_bytes(data: bytes) -> pd.DataFrame:
    import pyarrow.parquet as pq

    table = pq.read_table(BytesIO(data))
    frame = table.to_pandas()
    markers = json.loads((table.schema.metadata or {}).get(_MISSING_KEY, b"{}"))
    for column, marker in markers.items():
        values = frame[column].to_numpy(dtype=object, copy=True)
        values[pd.isna(values)] = _MISSING_MARKERS[marker["default"]]
        for kind, rows in marker["rows"].items():
            values[rows] = _MISSING_MARKERS[kind]
        frame[column] = pd.Series(values, index=frame.index, dtype=object, name=frame[column].name)
    return frame


def _write_frames(storage_uri: str, dataset_sha256: str, hourly_df: pd.DataFrame, audit_df: pd.DataFrame,
                  seconds: float, still_wanted=None, profile=None) -> dict:
    bucket, prefix = _location(storage_uri)
    names = [f"{name}.{FORMAT}" for name in FRAMES]
    # Encode (and verify) both before writing anything.
    payloads = [to_parquet_bytes(hourly_df), to_parquet_bytes(audit_df)]
    for name, payload in zip(names, payloads):
        put_object(bucket, f"{prefix}/{name}", payload, "application/vnd.apache.parquet")
    if still_wanted is not None and not still_wanted():
        for name in names:
            _delete(bucket, f"{prefix}/{name}")
        return {"status": "skipped", "seconds": seconds, "reason": "The dataset was deleted while preparing."}
    manifest = {"version": MANIFEST_VERSION, "format": FORMAT, "fingerprint": fingerprint(profile),
                "dataset_sha256": dataset_sha256, "rows": len(hourly_df), "prepare_seconds": seconds,
                "created_at": datetime.now(UTC).isoformat()}
    # The manifest goes last: without it, a half-written result is never used.
    put_object(bucket, f"{prefix}/manifest.json", json.dumps(manifest).encode("utf-8"), "application/json")
    with _lock:
        _recent.pop((storage_uri, dataset_sha256), None)
    # Pickles left by an older result (e.g. one made by older preparation code) are no
    # longer referenced by the manifest; removing them is best effort.
    for name in FRAMES:
        try:
            _delete(bucket, f"{prefix}/{name}.pkl")
        except Exception:
            pass
    return {"status": "stored", "seconds": seconds, "rows": len(hourly_df)}


def store(storage_uri: str, dataset_sha256: str, content: bytes, still_wanted=None, profile=None) -> dict:
    """Prepare the stored CSV bytes and save the result. Never raises: saving the dataset matters more.

    still_wanted, when given, is asked before the manifest is written; False means the
    dataset was deleted meanwhile, so the result is removed instead of left behind.
    """
    started = time.perf_counter()
    try:
        _location(storage_uri)
        hourly_df, audit_df, _report = time_series_preprocess.prepare_hourly_time_series(
            pd.read_csv(BytesIO(content)), include_quality_report=False, profile=profile)
        seconds = round(time.perf_counter() - started, 1)
        return _write_frames(storage_uri, dataset_sha256, hourly_df, audit_df, seconds, still_wanted, profile)
    except Exception as error:  # the dataset itself is still saved; serving prepares from the CSV
        return {"status": "failed", "seconds": round(time.perf_counter() - started, 1),
                "reason": f"{type(error).__name__}: {error}"[:200]}


def store_frames(storage_uri: str, dataset_sha256: str, hourly_df: pd.DataFrame, audit_df: pd.DataFrame,
                 profile=None) -> dict:
    """Save frames serving already prepared from the CSV. Never raises."""
    try:
        bucket, prefix = _location(storage_uri)
        try:
            existing = _read_json(bucket, f"{prefix}/manifest.json")
        except Exception:
            existing = None   # unreadable: write a fresh result
        if _matches(existing, dataset_sha256, profile):
            return {"status": "exists"}
        return _write_frames(storage_uri, dataset_sha256, hourly_df, audit_df, 0.0, profile=profile)
    except Exception as error:
        return {"status": "failed", "reason": f"{type(error).__name__}: {error}"[:200]}


def _valid(manifest: dict, hourly_df, audit_df) -> bool:
    return (isinstance(hourly_df, pd.DataFrame) and isinstance(audit_df, pd.DataFrame)
            and len(hourly_df) == manifest.get("rows") and len(audit_df) == len(hourly_df))


def _load_legacy_pickles(bucket: str, prefix: str, manifest: dict):
    """A result stored before Parquet: read it once, then store it as Parquet."""
    hourly_df = pickle.loads(_get_bytes(bucket, f"{prefix}/hourly.pkl"))
    audit_df = pickle.loads(_get_bytes(bucket, f"{prefix}/audit.pkl"))
    if not _valid(manifest, hourly_df, audit_df):
        return None
    try:
        names = [f"{name}.{FORMAT}" for name in FRAMES]
        for name, frame in zip(names, (hourly_df, audit_df)):
            put_object(bucket, f"{prefix}/{name}", to_parquet_bytes(frame), "application/vnd.apache.parquet")
        put_object(bucket, f"{prefix}/manifest.json",
                   json.dumps({**manifest, "format": FORMAT}).encode("utf-8"), "application/json")
        for name in FRAMES:
            _delete(bucket, f"{prefix}/{name}.pkl")
        logger.info("Prepared data converted from pickle to Parquet: %s", prefix)
    except Exception as error:  # still usable this time; conversion is retried on the next load
        logger.warning("Prepared data could not be converted to Parquet (%s): %s", type(error).__name__, prefix)
    return hourly_df, audit_df


def load(storage_uri: str, dataset_sha256: str, profile=None) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """The stored result when it matches this file, this code and this problem, otherwise None."""
    try:
        bucket, prefix = _location(storage_uri)
        manifest = json.loads(_get_bytes(bucket, f"{prefix}/manifest.json"))
        if not _matches(manifest, dataset_sha256, profile):
            return None
        if manifest.get("format") != FORMAT:
            return _load_legacy_pickles(bucket, prefix, manifest)
        hourly_df, audit_df = (from_parquet_bytes(_get_bytes(bucket, f"{prefix}/{name}.{FORMAT}")) for name in FRAMES)
        return (hourly_df, audit_df) if _valid(manifest, hourly_df, audit_df) else None
    except Exception:
        return None



# ---- background preparation and its status (13/12/2026) ----

_known: dict[tuple[str, str], str] = {}   # final answers only: ready / failed for this code
_recent: dict[tuple[str, str], tuple[str, float]] = {}  # other answers, with when they were read
_pending: set[tuple[str, str]] = set()    # queued or running on this pod
_lock = threading.Lock()
_queue: queue.Queue = queue.Queue()
_worker: threading.Thread | None = None


def status(storage_uri: str, dataset_sha256: str, *, cached: bool = True, profile=None) -> str:
    """ready, preparing, failed, missing (nobody is preparing it) or unknown (storage did not answer).

    ``cached=False`` reads storage even when a recent non-final answer is remembered.
    """
    key = (storage_uri, dataset_sha256)
    with _lock:
        if key in _known:
            return _known[key]
        if key in _pending:
            return "preparing"
        recent = _recent.get(key) if cached else None
        if recent is not None and time.monotonic() - recent[1] < STATUS_TTL_SECONDS:
            return recent[0]
    try:
        bucket, prefix = _location(storage_uri)
        if _matches(_read_json(bucket, f"{prefix}/manifest.json"), dataset_sha256, profile):
            answer = "ready"
        elif _matches(_read_json(bucket, f"{prefix}/failed.json"), dataset_sha256, profile):
            answer = "failed"
        else:
            started = _read_json(bucket, f"{prefix}/started.json")
            fresh = _matches(started, dataset_sha256, profile) and _now() - float(started.get("started_at", 0)) < STALE_AFTER_SECONDS
            answer = "preparing" if fresh else "missing"
    except Exception:
        answer = "unknown"
    with _lock:
        if answer in {"ready", "failed"}:
            _known[key] = answer
            _recent.pop(key, None)
        else:
            _recent[key] = (answer, time.monotonic())
    return answer


def ensure(storage_uri: str, dataset_sha256: str, profile=None) -> str:
    """The status, after queueing the preparation of a dataset that nobody is preparing.

    Not used by read-only listings; see ``status``.
    """
    current = status(storage_uri, dataset_sha256, cached=False, profile=profile)
    if current == "missing":
        submit(storage_uri, dataset_sha256, profile=profile)
        return "preparing"
    return current


def submit(storage_uri: str, dataset_sha256: str, content: bytes | None = None, profile=None) -> bool:
    """Queue one preparation; False when this pod already has it queued."""
    return _enqueue(storage_uri, dataset_sha256, (storage_uri, dataset_sha256, content, None, profile))


def submit_frames(storage_uri: str, dataset_sha256: str, hourly_df: pd.DataFrame, audit_df: pd.DataFrame,
                  profile=None) -> bool:
    """Queue storing frames that serving already prepared (no second preparation)."""
    return _enqueue(storage_uri, dataset_sha256, (storage_uri, dataset_sha256, None, (hourly_df, audit_df), profile))


def _enqueue(storage_uri: str, dataset_sha256: str, job: tuple) -> bool:
    global _worker
    key = (storage_uri, dataset_sha256)
    with _lock:
        if key in _pending:
            return False
        _pending.add(key)
        _known.pop(key, None)
        _recent.pop(key, None)
        _queue.put(job)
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
        job = _queue.get()
        storage_uri, dataset_sha256, content, frames, profile = job
        try:
            if frames is not None:
                result = store_frames(storage_uri, dataset_sha256, *frames, profile=profile)
            else:
                _prepare(storage_uri, dataset_sha256, content, profile)
                result = None
            if result and result.get("status") == "failed":
                logger.warning("Prepared data not stored: %s", result.get("reason"))
        except Exception as error:
            # The next "prepare" request finds no manifest and no marker, and queues it again.
            logger.warning("Prepared data job failed: %s", type(error).__name__)
        finally:
            with _lock:
                _pending.discard((storage_uri, dataset_sha256))
                _recent.pop((storage_uri, dataset_sha256), None)
            _queue.task_done()


def _source(storage_uri: str) -> tuple[str, str]:
    bucket, key = storage_uri[len("s3://"):].split("/", 1)
    return bucket, key


def _prepare(storage_uri: str, dataset_sha256: str, content: bytes | None, profile=None) -> None:
    bucket, prefix = _location(storage_uri)
    marker = {"fingerprint": fingerprint(profile), "dataset_sha256": dataset_sha256}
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

        result = store(storage_uri, dataset_sha256, content, still_wanted=still_wanted, profile=profile)
        if result["status"] == "failed":
            _put_json(bucket, f"{prefix}/failed.json", {**marker, "reason": result.get("reason", "")})
    finally:
        _delete(bucket, f"{prefix}/started.json")
