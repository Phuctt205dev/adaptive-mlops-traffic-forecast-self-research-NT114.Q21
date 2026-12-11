"""Per-attempt private Kaggle execution with durable, caller-owned journaling.

Every potentially ambiguous write is fenced BEFORE the network request. A
restart reconciles the same resource; it never submits a replacement fit.
"""
import copy
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import re
import time
import threading
import random
import shutil
import sys
from urllib.parse import urlparse

from src.cloud_training.artifacts import MAX_BYTES, MAX_FILES, read_bundle, relative_path
from src.cloud_training.control import CPU_FALLBACK_SUFFIX, LEASE_SECONDS, START_LEASE_SECONDS, render_notebook, source_configuration, source_control, with_control
from src.cloud_training.kaggle_transport import ProviderError
from src.cloud_training.probe import canonical, sha256_file
from src.cloud_training.errors import validate_failure
from src.cloud_training.telemetry import operation_timing, source_timing

TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
TERMINAL_EVENT_WAIT_SECONDS = 90
STOP_POLL_SECONDS = 15
INPUT_PREPARATION_SECONDS = 600
INPUT_ABSENCE_SECONDS = 15
INPUT_UPLOAD_ATTEMPTS = 3
CONTROL_READBACK_POLLS = 3
CONTROL_READBACK_SECONDS = 2
CONTROL_REREAD_SECONDS = 5
CONTROL_GIVE_UP_MARGIN = 30
CONTROL_REJECTION_LIMIT = 4
CONTROL_REJECTION_MARGIN = 45
# A lease that ended this long ago proves its notebook is not training: the
# notebook reads its lease at start and every 3 s while it runs.
LEASE_EXPIRY_MARGIN = 60
# A lost notebook push is replaced only after its lease can no longer be honoured.
SUBMIT_ATTEMPTS = 3
SUBMIT_LEASE_MARGIN = LEASE_EXPIRY_MARGIN
SUBMIT_ABSENCE_POLL_SECONDS = 5
SUBMIT_RECONCILE_SECONDS = START_LEASE_SECONDS + 300
# A running notebook is renewed with a long lease once this little of it is left, so
# a normal run (a few minutes) needs no Quick Save at all. A cancel signal keeps the
# short LEASE_SECONDS so a stopped notebook is provably idle within minutes.
RENEW_BEFORE_SECONDS = 300
# A GPU notebook that Kaggle has not started by then is stopped and the branch runs on
# CPU (admin decision 27/11): Kaggle sometimes needs minutes to prepare a GPU machine.
GPU_QUEUE_FALLBACK_SECONDS = 120
# A delete whose reply is lost to a network blip is sent again only after reading back
# that the resource still exists (11/12: one connect_timeout failed a verified run).
CLEANUP_ATTEMPTS = 3
CLEANUP_RETRY_SECONDS = 10


class TrainingCancelled(ProviderError):
    pass


class ProviderUncertain(ProviderError):
    """The remote outcome is unknown; keep ownership and require reconciliation."""


def transient(error):
    return isinstance(error, ProviderError) and (error.category in {
        "connect_timeout", "connection_error", "response_timeout", "rpc_timeout", "rpc_unavailable", "transfer_error", "file_not_ready"}
        or error.http_status in {408, 429, 500, 502, 503, 504})


def initial_ledger(snapshot, username, accelerator=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{3,50}", username):
        raise ValueError("Invalid Kaggle username.")
    if accelerator is None:
        accelerator = "cpu" if snapshot["context"]["branch"] == "tree" else "gpu"
    if accelerator not in {"gpu", "cpu"}:
        raise ValueError("Invalid Kaggle accelerator.")
    suffix = snapshot["context"]["attempt_id"].replace("-", "")
    reference, dataset_reference = username + "/traffic-train-" + suffix, username + "/traffic-input-" + suffix
    supervisor_configuration = source_configuration(render_notebook(snapshot, reference, dataset_reference))
    return {"backend": "kaggle", "snapshot": copy.deepcopy(snapshot), "accelerator": accelerator,
            "supervisor_configuration": supervisor_configuration,
            "reference": username + "/traffic-train-" + suffix,
            "dataset_reference": username + "/traffic-input-" + suffix,
            "dataset_pending": False, "submit_pending": False, "version": None,
            "terminal": None, "remote_stopped": False,
            "notebook_cleaned": False, "dataset_cleaned": False}


def download_file(url, path, *, limit, expected_size=None, expected_sha256=None, refresh_url=None,
                  session=None, cancelled=lambda: False):
    """Stream only provider-issued HTTPS URLs; bound bytes before disk writes."""
    import requests
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise ProviderError("Output destination must not follow symlinks.", operation="output_download", category="unsafe_destination")
    if path.exists():
        raise ProviderError("Output destination already exists.", operation="output_download", category="destination_exists")
    for attempt in range(3):
        if cancelled():
            raise TrainingCancelled("Output reception was cancelled.")
        created, digest, size = False, hashlib.sha256(), 0
        if attempt and refresh_url:
            url = refresh_url()  # Fresh signed URL for the SAME version/file.
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ProviderError("Kaggle returned an invalid output download URL.", operation="output_download", category="invalid_url")
        try:
            with (session.get if session is not None else requests.get)(url, stream=True, timeout=(10, 45)) as response:
                response.raise_for_status()
                if response.headers.get("Content-Length") and int(response.headers["Content-Length"]) > limit:
                    raise ProviderError("Output download exceeds its byte limit.", operation="output_download", category="byte_budget")
                with path.open("xb") as stream:
                    created = True
                    for chunk in response.iter_content(128 * 1024):
                        if cancelled():
                            raise TrainingCancelled("Output reception was cancelled.")
                        size += len(chunk)
                        if size > limit:
                            raise ProviderError("Output download exceeds its byte limit.", operation="output_download", category="byte_budget")
                        digest.update(chunk)
                        stream.write(chunk)
            if cancelled():
                raise TrainingCancelled("Output reception was cancelled.")
            if expected_size is not None and (size != expected_size or digest.hexdigest() != expected_sha256):
                raise ProviderError("Downloaded output differs from its manifest.", operation="output_download", category="checksum_mismatch")
            return
        except Exception as error:
            if created and path.is_file() and not path.is_symlink():
                path.unlink()  # Only this call's incomplete file.
            if isinstance(error, ProviderError):
                raise
            status = getattr(getattr(error, "response", None), "status_code", None)
            transient = (isinstance(error, (requests.exceptions.Timeout, requests.exceptions.ConnectionError,
                                           requests.exceptions.ChunkedEncodingError))
                         or status in {401, 403, 404, 408, 429, 500, 502, 503, 504})
            if transient and attempt < 2:
                time.sleep(attempt + 1)
                continue  # GET only; no upload, fit or receipt is repeated.
            category = "response_timeout" if isinstance(error, requests.exceptions.Timeout) else "http_error" if status else "transfer_error"
            raise ProviderError("Output could not be downloaded and verified.", status,
                                operation="output_download", category=category) from None


class KaggleExecution:
    def __init__(self, transport, directory, ledger, save, *, clock=time.time,
                 sleep=time.sleep, downloader=download_file, monotonic=time.monotonic, background_progress=True):
        self.transport, self.directory = transport, Path(directory)
        self.ledger, self.save_callback = copy.deepcopy(ledger), save
        self.clock, self.sleep, self.downloader = clock, sleep, downloader
        self.stream = None
        self.last_sequence = 0
        self.monotonic = monotonic
        self._journal_lock = threading.RLock()
        self._drain_lock = threading.Lock()
        self._progress_stop = threading.Event()
        self._progress_thread = None
        self._progress_error = None
        self._next_stream_at = 0
        self.background_progress = background_progress

    def timestamp(self):
        return datetime.fromtimestamp(self.clock(), UTC).isoformat()

    @contextmanager
    def measured(self, operation, *, byte_count=0):
        start, failed = self.monotonic(), False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            with self._journal_lock:
                telemetry = copy.deepcopy(self.ledger.get("telemetry", {}))
                operation_timing(telemetry, operation, max(0, self.monotonic() - start),
                                 failed=failed, byte_count=byte_count)
                self.save(telemetry=telemetry)

    def call(self, operation, **values):
        byte_count = (sum(item["size"] for item in self.ledger["snapshot"]["files"].values())
                      if operation == "dataset_create" else 0)
        with self.measured(operation, byte_count=byte_count):
            result = self.transport.call(operation, **values)
            components = result.pop("_rpc_timing", None)
            reused = result.pop("_rpc_session_reused", None)
            if components or reused is not None:
                with self._journal_lock:
                    telemetry = copy.deepcopy(self.ledger.get("telemetry", {}))
                    for name, seconds in (components or {}).items():
                        operation_timing(telemetry, name, seconds)
                    if reused is not None:
                        operation_timing(telemetry, "sdk_session_reuse" if reused else "sdk_session_start", 0)
                    self.save(telemetry=telemetry)
            return result

    def milestone(self, name, event=None):
        with self._journal_lock:
            telemetry = copy.deepcopy(self.ledger.get("telemetry", {}))
            markers = telemetry.setdefault("milestones", {})
            if name not in markers:
                if len(markers) >= 40:
                    raise ProviderError("Timing milestone budget exceeded.")
                markers[name] = {"observed_at": self.timestamp(), **source_timing(event or {})}
                self.save(telemetry=telemetry)

    def phase(self, name):
        if self.ledger.get("phase") != name:
            self.save(phase=name)
            self.milestone(name)

    def save(self, **values):
        with self._journal_lock:
            self.ledger.update(values)
            self.save_callback(copy.deepcopy(self.ledger))

    def _start_progress(self, progress):
        if not self.background_progress:
            return
        self._progress_stop.clear()
        def pump():
            try:
                while not self._progress_stop.is_set():
                    self.drain(progress)
                    self._progress_stop.wait(.25)
            except Exception as error:
                self._progress_error = error
        self._progress_thread = threading.Thread(target=pump, name="kaggle-progress", daemon=True)
        self._progress_thread.start()

    def _stop_progress(self):
        self._progress_stop.set()
        if self._progress_thread:
            self._progress_thread.join(timeout=5)
            if self._progress_thread.is_alive():
                raise ProviderError("Progress delivery did not stop within its deadline.", category="progress_timeout")
        if self._progress_error:
            raise self._progress_error

    @property
    def reference(self):
        version = self.ledger.get("version")
        if type(version) is not int or version < 1:
            raise ProviderError("No exact notebook execution version was confirmed.")
        return self.ledger["reference"] + "/" + str(version)

    def uses_gpu(self):
        # An attempt journaled before the hardware choice existed has no entry
        # and keeps what it was created with: GPU for LSTM/GRU, CPU for trees.
        accelerator = self.ledger.get("accelerator")
        if accelerator is None:
            return self.ledger["snapshot"]["context"]["branch"] != "tree"
        return accelerator == "gpu"

    def metadata(self):
        context = self.ledger["snapshot"]["context"]
        ref = self.ledger["reference"]
        return {"id": ref, "title": ref.split("/")[1], "code_file": "train.py",
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": self.uses_gpu(), "enable_tpu": False, "enable_internet": True,
                "dataset_sources": [self.ledger["dataset_reference"] + "/1"],
                "competition_sources": [], "kernel_sources": [], "model_sources": []}

    def verify_remote(self, remote):
        snapshot = self.ledger["snapshot"]
        source = remote["source"].replace("\r\n", "\n")
        config = source_configuration(source)
        expected = self.ledger.get("supervisor_configuration") or source_configuration(
            render_notebook(snapshot, self.ledger["reference"], self.ledger["dataset_reference"], clock=self.clock()))
        sources = remote["dataset_data_sources"] or []
        if (config != expected or remote["ref"] != self.ledger["reference"] or remote["is_private"] is not True
                or remote["enable_gpu"] is not self.uses_gpu()
                or remote["enable_internet"] is not True or len(sources) != 1
                or sources[0] not in {self.ledger["dataset_reference"], self.ledger["dataset_reference"] + "/1"}
                or any(remote[key] for key in ("kernel_data_sources", "competition_data_sources", "model_data_sources"))):
            raise ProviderError("Remote notebook source, inputs, privacy or resources differ from this attempt.")
        return source

    def _upload_input(self, inputs, deadline):
        # A retry is the SAME create-only slug, never a dataset version, new
        # attempt or notebook execution. Journal the budget before the write.
        if self.clock() >= deadline:
            raise ProviderUncertain("Input confirmation deadline expired.", operation="dataset_create")
        self.phase("input_upload")
        attempts = self.ledger.get("dataset_upload_attempts", int(self.ledger["dataset_pending"]))
        self.save(dataset_pending=True, dataset_upload_attempts=attempts + 1,
                  dataset_upload_confirmed=False)
        try:
            self.call("dataset_create", directory=str(inputs), timeout=min(300, deadline - self.clock()))
        except ProviderError as error:
            if not transient(error) and error.http_status != 409:
                raise
            self.save(last_failure={"operation": error.operation, "category": error.category,
                                    "http_status": error.http_status})
            self.phase("input_reconciling")
        else:
            self.save(dataset_upload_confirmed=True)
            self.phase("input_processing")

    def _prepare_input(self, inputs, cancelled):
        deadline = self.ledger.get("input_deadline", self.clock() + INPUT_PREPARATION_SECONDS)
        self.save(input_deadline=deadline)
        absent_since = None
        if cancelled():
            raise TrainingCancelled("The run was cancelled before input upload.")
        if self.clock() >= deadline:
            raise ProviderUncertain("Input confirmation deadline expired.", operation="dataset_check")
        if not self.ledger["dataset_pending"]:
            self._upload_input(inputs, deadline)
        while self.clock() < deadline:
            if cancelled():
                raise TrainingCancelled("The run was cancelled before notebook submission.")
            try:
                info = self.call("dataset_check", reference=self.ledger["dataset_reference"],
                                 timeout=min(30, deadline - self.clock()))
            except ProviderError as error:
                if not transient(error) and error.http_status not in {403, 404}:
                    raise
                self.save(last_failure={"operation": error.operation, "category": error.category,
                                        "http_status": error.http_status})
                self.phase("input_reconciling")
                present = None
                if error.http_status in {403, 404} and self.clock() < deadline:
                    try:
                        presence = self.call("resource_exists", kind="dataset", reference=self.ledger["dataset_reference"],
                                             timeout=min(30, deadline - self.clock()))
                        present = presence.get("exists")
                    except ProviderError as read_error:
                        if not transient(read_error):
                            raise
                if present is False:
                    if self.ledger.get("submit_pending") or self.ledger.get("version"):
                        raise ProviderUncertain("Input is missing after a notebook may have started.", operation="dataset_check")
                    # Allow eventual visibility; one 404 or failed presence read
                    # never authorizes another write. A confirmed upload is read
                    # only even while its dataset is still being processed.
                    if absent_since is None:
                        absent_since = self.clock()
                    elif (self.clock() - absent_since >= INPUT_ABSENCE_SECONDS
                          and not self.ledger.get("dataset_upload_confirmed")):
                        if self.clock() >= deadline:
                            break
                        try:
                            notebook = self.call("resource_exists", kind="notebook", reference=self.ledger["reference"],
                                                 timeout=min(30, deadline - self.clock()))
                        except ProviderError as read_error:
                            if not transient(read_error):
                                raise
                            notebook = None
                        if notebook is None:
                            # A failed read is not proof of absence. Recheck the
                            # dataset over a fresh visibility window as well.
                            absent_since = None
                        elif notebook.get("exists") is not False:
                            raise ProviderUncertain("Notebook absence is not confirmed; input retry remains fenced.",
                                                    operation="resource_exists")
                        else:
                            if cancelled():
                                raise TrainingCancelled("The run was cancelled before input retry.")
                            attempts = self.ledger.get("dataset_upload_attempts", 1)
                            if attempts >= INPUT_UPLOAD_ATTEMPTS:
                                raise ProviderError("Input upload failed after bounded retries and confirmed absence.",
                                                    operation="dataset_create", category="input_upload_failed")
                            self._upload_input(inputs, deadline)
                            absent_since = None
                else:
                    absent_since = None
            else:
                absent_since = None
                if info.get("private") is not True or info.get("version") != 1:
                    raise ProviderError("The immutable private dataset version was not confirmed.")
                self.save(dataset_upload_confirmed=True)
                if info["status"] == "ready":
                    return
                if info["status"] in {"error", "failed"}:
                    raise ProviderError("The private dataset failed processing.")
                self.phase("input_processing")
            # Stop stays responsive during read/backoff; no fake ML progress.
            for _ in range(5):
                if cancelled():
                    raise TrainingCancelled("The run was cancelled while confirming input.")
                if self.clock() >= deadline:
                    break
                self.sleep(min(1, deadline - self.clock()))
        raise ProviderUncertain("Input could not be confirmed within its deadline.", operation="dataset_check")

    def submit(self, cancelled=lambda: False):
        inputs = self.directory / "input"
        metadata = {"id": self.ledger["dataset_reference"], "title": self.ledger["dataset_reference"].split("/")[1],
                    "licenses": [{"name": "other"}], "description": "Private temporary training snapshot. All rights reserved."}
        (inputs / "dataset-metadata.json").write_bytes(canonical(metadata))
        self._prepare_input(inputs, cancelled)
        self.milestone("input_ready")
        self.phase("notebook_submit")
        notebook = self.directory / "notebook"
        notebook.mkdir(exist_ok=True)
        (notebook / "kernel-metadata.json").write_bytes(canonical(self.metadata()))
        if self.ledger.get("version"):
            return self.reference
        if not self.ledger["submit_pending"]:
            if cancelled():
                raise TrainingCancelled("The run was cancelled before notebook submission.")
            confirmed = self._push_execution(notebook)
        else:
            confirmed = False  # A restarted owner never knows how the earlier push ended.
        if not confirmed:
            self._reconcile_push(notebook, cancelled)
        # An uncertain response is recovered by read-back, never by a blind new push.
        remote = self.call("kernel_get", reference=self.ledger["reference"])
        self.verify_remote(remote)
        version = remote["current_version_number"]
        if (type(version) is not int or version < 1
                or (self.ledger.get("expected_version") is not None and version != self.ledger["expected_version"])):
            raise ProviderError("The notebook execution version could not be reconciled.")
        self.save(version=version, submit_pending=False)
        self.milestone("submit_confirmed")
        self.phase("provider_wait")
        return self.reference

    def _push_execution(self, notebook):
        """One fenced notebook execution push. False when its reply was lost in transit."""
        rendered_at = self.clock()
        source = render_notebook(self.ledger["snapshot"], self.ledger["reference"], self.ledger["dataset_reference"],
                                 clock=rendered_at, lease_seconds=START_LEASE_SECONDS,
                                 accelerator_override="cpu" if self.ledger.get("gpu_fallback") else None)
        (notebook / "train.py").write_text(source, encoding="utf-8")
        # The lease inside this source starts at rendered_at. Journal it before
        # the network so a later replacement can prove that lease has expired.
        self.save(submit_pending=True, submit_attempts=self.ledger.get("submit_attempts", 0) + 1,
                  submit_attempted_at=rendered_at, lease_until=rendered_at + START_LEASE_SECONDS)
        try:
            response = self.call("kernel_push", directory=str(notebook), no_run=False, timeout=90)
        except ProviderError as error:
            if not transient(error):
                raise
            self.save(last_failure={"operation": error.operation, "category": error.category,
                                    "http_status": error.http_status})
            return False
        if response.get("rejected"):
            self.save(submit_rejected=True, expected_version=response.get("version"))
            raise ProviderError("The provider rejected this notebook execution.", operation="kernel_push",
                                category="submit_rejected", diagnostic=response.get("diagnostic"))
        self.save(expected_version=response["version"])
        if type(response.get("session_id")) is int and response["session_id"] > 0:
            self.save(session_id=response["session_id"])
        keys = response.get("url_query_keys")
        if isinstance(keys, list) and all(type(key) is str for key in keys):
            # Names only. Kaggle has never returned a session id here, and
            # knowing which parameters it does return explains why.
            self.save(submit_url_query_keys=keys[:8])
        return True

    def _effective_lease(self, fallback_start=None):
        """The latest lease the notebook could read, or None when it cannot be proven.

        The notebook reads the newest saved source, so a confirmed write
        replaces the earlier lease; an unconfirmed write may still land, so its
        lease counts too. A journal from before leases were recorded counts
        LEASE_SECONDS from the push, or from the caller's fallback time.
        """
        lease = self.ledger.get("lease_until")
        if lease is None:
            start = self.ledger.get("submit_attempted_at", fallback_start)
            if start is None:
                return None
            lease = start + LEASE_SECONDS
        pending = self.ledger.get("pending_control") if self.ledger.get("control_pending") else None
        if pending:
            lease = max(lease, pending["lease_until"])
        return lease

    def _lease_expired(self, fallback_start=None):
        """True once the notebook can no longer be training, whatever Kaggle reports."""
        lease = self._effective_lease(fallback_start)
        return lease is not None and self.clock() >= lease + LEASE_EXPIRY_MARGIN

    def _push_cannot_run(self, absent_since):
        """True once an unseen notebook could no longer start a fit even if it appeared now."""
        return self.clock() - absent_since >= INPUT_ABSENCE_SECONDS and self._lease_expired(absent_since)

    def _reconcile_push(self, notebook, cancelled):
        """Decide an unconfirmed push by reading Kaggle; push again only when it provably cannot run.

        A notebook that exists is read back as usual and a confirmed reply is
        never replaced. An absent notebook is pushed again (bounded) only after
        it stayed absent across a visibility window AND its lease expired. Once
        the budget is spent the absence is journaled, so Stop needs no read.
        """
        self.phase("submit_reconciling")
        deadline, absent_since = self.clock() + SUBMIT_RECONCILE_SECONDS, None
        while True:
            if cancelled():
                raise TrainingCancelled("The run was cancelled while confirming notebook submission.")
            if self.clock() >= deadline:
                raise ProviderUncertain("Notebook submission could not be confirmed.", operation="kernel_push",
                                        category="provider_unknown")
            try:
                exists = self.call("resource_exists", kind="notebook", reference=self.ledger["reference"])["exists"]
            except ProviderError as error:
                if not transient(error):
                    raise
                exists = None  # A failed read is not proof of absence.
            if exists is True:
                self.phase("notebook_submit")
                return
            if exists is False:
                absent_since = self.clock() if absent_since is None else absent_since
                if self.ledger.get("expected_version") is None and self._push_cannot_run(absent_since):
                    if self.ledger.get("submit_attempts", 1) >= SUBMIT_ATTEMPTS:
                        self.save(submit_pending=False, submit_abandoned=True)
                        raise ProviderError("Kaggle never received the notebook after bounded retries.",
                                            operation="kernel_push", category="submit_failed")
                    self.phase("notebook_submit")
                    if self._push_execution(notebook):
                        return
                    self.phase("submit_reconciling")
                    deadline, absent_since = self.clock() + SUBMIT_RECONCILE_SECONDS, None
                    continue
            else:
                absent_since = None
            for _ in range(SUBMIT_ABSENCE_POLL_SECONDS):
                if cancelled():
                    raise TrainingCancelled("The run was cancelled while confirming notebook submission.")
                self.sleep(1)

    def _stop_unconfirmed_push(self):
        """Stop a branch whose push was never confirmed. None means the notebook exists: stop it normally."""
        since = self.ledger.get("stop_absence_since")
        if since is not None and self.clock() < self.ledger.get("stop_next_poll_at", 0):
            return False  # The watcher sweeps every 2 seconds; read Kaggle gently.
        if self.call("resource_exists", kind="notebook", reference=self.ledger["reference"])["exists"] is not False:
            self.save(stop_absence_since=None)
            return None
        since = self.clock() if since is None else since
        if self._push_cannot_run(since):
            self.save(remote_stopped=True, notebook_cleaned=True, stop_absence_since=since)
            return True
        self.save(stop_absence_since=since, stop_next_poll_at=self.clock() + STOP_POLL_SECONDS)
        return False

    def _renewal_due(self):
        """Renew RENEW_BEFORE_SECONDS before the newest lease written ends."""
        lease = self.ledger.get("lease_until")
        return 0 if lease is None else lease - RENEW_BEFORE_SECONDS

    def _fall_back_to_cpu(self, cancelled):
        """Stop a GPU notebook Kaggle has not started and run this branch in a CPU notebook.

        The cancel signal carries a short lease, so if Kaggle ever starts the GPU
        notebook it exits at once: the branch is never fitted twice. The CPU notebook
        has its own name, reuses the uploaded input and tells the training process to
        use the CPU; the GPU notebook is deleted at cleanup after an identity check.
        """
        waited = self.clock() - self.ledger["submit_attempted_at"]
        self.reconnect(lambda: self.control(cancel=True), cancelled)
        abandoned = copy.deepcopy(self.ledger.get("abandoned_notebooks", []))
        abandoned.append({"reference": self.ledger["reference"], "version": self.ledger["version"],
                          "supervisor_configuration": self.ledger["supervisor_configuration"],
                          "lease_until": self.ledger.get("lease_until"), "notebook_cleaned": False})
        reference = self.ledger["reference"] + CPU_FALLBACK_SUFFIX
        configuration = source_configuration(render_notebook(
            self.ledger["snapshot"], reference, self.ledger["dataset_reference"], accelerator_override="cpu"))
        if self.stream is not None:
            self.stream.stop()
            self.stream = None
        self.last_sequence = 0
        with self._journal_lock:
            # Everything below described the GPU notebook; the input upload stays.
            for key in [key for key in self.ledger if key.endswith("_observed")] + [
                    "expected_version", "submit_attempted_at", "lease_until", "control_version", "control_pending",
                    "pending_control", "cancel_requested", "provider_state", "provider_checked_at",
                    "confirmed_control_writes", "control_rejections", "last_control_confirmed_at", "session_id",
                    "submit_url_query_keys", "stop_waiting_since", "stop_next_poll_at", "stop_absence_since",
                    "submit_rejected", "submit_abandoned", "input_deadline"]:
                self.ledger.pop(key, None)
            self.save(abandoned_notebooks=abandoned, accelerator="cpu", reference=reference,
                      supervisor_configuration=configuration, version=None, submit_pending=False, submit_attempts=0,
                      terminal=None, remote_stopped=False, notebook_cleaned=False,
                      gpu_fallback={"after_seconds": round(waited), "at": self.timestamp()})
        self.milestone("gpu_fallback")
        self.phase("gpu_fallback")
        self.submit(cancelled)

    def _clean_abandoned(self):
        """Delete GPU notebooks replaced by a CPU notebook, only after reading back their identity."""
        for index, item in enumerate(self.ledger.get("abandoned_notebooks", [])):
            if item.get("notebook_cleaned"):
                continue
            if self.call("resource_exists", kind="notebook", reference=item["reference"])["exists"]:
                remote = self.call("kernel_get", reference=item["reference"])
                source = remote["source"].replace("\r\n", "\n")
                try:
                    same = (remote["ref"] == item["reference"] and remote["is_private"] is True
                            and source_configuration(source) == item["supervisor_configuration"])
                except (ValueError, KeyError, SyntaxError):
                    same = False
                if not same:
                    raise ProviderError("A replaced notebook's identity differs; it was not deleted.",
                                        operation="cleanup", category="cleanup_identity")
                if not self._delete("notebook", item["reference"]):
                    return False
            abandoned = copy.deepcopy(self.ledger["abandoned_notebooks"])
            abandoned[index]["notebook_cleaned"] = True
            self.save(abandoned_notebooks=abandoned)
        return True

    def control(self, *, cancel=False):
        cancel = bool(cancel or self.ledger.get("cancel_requested"))
        remote = self.call("kernel_get", reference=self.ledger["reference"])
        source = self.verify_remote(remote)
        cancel = bool(cancel or source_control(source)["cancel"])
        base_version = remote["current_version_number"]
        if type(base_version) is not int or base_version < self.ledger.get("control_version", self.ledger["version"]):
            raise ProviderError("Control version identity differs.", operation="kernel_get", category="control_identity")
        pending = self.ledger.get("pending_control") if self.ledger.get("control_pending") else None
        if pending:
            # A previous process may have lost the reply. Read back its original
            # intent, never replace it with a newly generated lease or write.
            seconds = pending.get("lease_seconds", LEASE_SECONDS)
            controlled = with_control(source, cancel=pending["cancel"], clock=pending["lease_until"] - seconds,
                                      lease_seconds=seconds)
            if (hashlib.sha256(controlled.encode()).hexdigest() != pending["sha256"]
                    or source != controlled or base_version <= pending["base_version"]):
                raise ProviderError("Pending control update is not confirmed.", operation="kernel_get",
                                    category="control_unconfirmed")
            self.save(control_pending=False, pending_control=None, control_version=base_version, control_rejections=0,
                      lease_until=pending["lease_until"], last_control_confirmed_at=self.timestamp(),
                      confirmed_control_writes=self.ledger.get("confirmed_control_writes", 0) + 1)
            if not cancel or pending["cancel"]:
                return
        if (cancel and source_control(source)["cancel"] and not self.ledger.get("control_pending")
                and base_version == self.ledger.get("control_version", self.ledger["version"])):
            # The cancel signal is latched in the saved source and nothing newer
            # exists. Saving it again only creates versions that Kaggle runs.
            self.save(cancel_requested=True)
            return
        control_clock = self.clock()
        # Renewals write a long lease so a normal run needs none; a cancel keeps a
        # short one so the stopped notebook is provably idle within minutes.
        seconds = LEASE_SECONDS if cancel else START_LEASE_SECONDS
        controlled = with_control(source, cancel=cancel, clock=control_clock, lease_seconds=seconds)
        directory = self.directory / "control"
        directory.mkdir(exist_ok=True)
        (directory / "kernel-metadata.json").write_bytes(canonical(self.metadata()))
        (directory / "train.py").write_text(controlled, encoding="utf-8")
        pending = {"base_version": base_version, "sha256": hashlib.sha256(controlled.encode()).hexdigest(),
                   "lease_until": control_clock + seconds, "lease_seconds": seconds, "cancel": cancel, "writes": 0}
        self.save(control_pending=True, pending_control=pending,
                  cancel_requested=self.ledger.get("cancel_requested", False) or cancel)
        # Quick Save edits the existing private source. It never starts a fit.
        for attempt in range(2):
            pending["writes"] += 1
            self.save(pending_control=copy.deepcopy(pending))
            error, response = None, None
            try:
                response = self.call("kernel_push", directory=str(directory), no_run=True, timeout=75)
                if response.get("rejected"):
                    raise ProviderError("The provider did not accept the control update.", operation="kernel_push",
                                        category="control_rejected", diagnostic=response.get("diagnostic"))
            except ProviderError as failure:
                error = failure
                diagnostic = failure.diagnostic or {}
                self.save(last_failure={"operation": failure.operation, "category": failure.category,
                                        "http_status": failure.http_status, "diagnostic": diagnostic})
                if diagnostic.get("reason") in {"authentication", "quota", "invalid_sources"}:
                    self.save(control_pending=False, pending_control=None)
                    raise
            remote = self.call("kernel_get", reference=self.ledger["reference"])
            actual = self.verify_remote(remote)
            version = remote["current_version_number"]
            expected = response.get("version") if response and not response.get("rejected") else None

            def committed():
                return (type(version) is int and version > base_version and actual == controlled
                        and (expected is None or expected == version))
            ambiguous = error is None or transient(error)
            for _ in range(CONTROL_READBACK_POLLS if ambiguous and not committed() else 0):
                # A reply that was lost or a read that lags can hide a write that
                # did commit. Read again, never write again, before deciding.
                self.sleep(CONTROL_READBACK_SECONDS)
                remote = self.call("kernel_get", reference=self.ledger["reference"])
                actual = self.verify_remote(remote)
                version = remote["current_version_number"]
                if committed():
                    break
            if committed():
                self.save(control_pending=False, pending_control=None, control_version=version, control_rejections=0,
                          lease_until=pending["lease_until"], last_control_confirmed_at=self.timestamp(),
                          confirmed_control_writes=self.ledger.get("confirmed_control_writes", 0) + 1)
                return
            # One identical repeat is allowed only after reading back an exactly
            # unchanged notebook: an explicit transient refusal, or a transient
            # network failure that never produced a newer version. Nothing else
            # writes this private source, so the repeat cannot overwrite anything.
            refused = (error is not None and error.category == "control_rejected"
                       and (error.diagnostic or {}).get("retryable") is True)
            lost = error is not None and error.category != "control_rejected" and transient(error)
            retryable = ((refused or lost) and version == base_version and actual == source
                         and self.clock() < pending["lease_until"] - 75)
            if attempt == 0 and retryable:
                self.sleep(.5)
                continue
            if error:
                if error.category == "control_rejected" and version == base_version and actual == source:
                    self.save(control_pending=False, pending_control=None)
                    # Kaggle sometimes refuses one Quick Save and accepts the next seconds later. A refused
                    # lease renewal changed nothing, so while the current lease still has time it is simply
                    # asked again. A refused stop signal is never tolerated.
                    rejections = self.ledger.get("control_rejections", 0) + 1
                    self.save(control_rejections=rejections)
                    if (not cancel and rejections < CONTROL_REJECTION_LIMIT
                            and source_control(source)["lease_until"] - control_clock > CONTROL_REJECTION_MARGIN):
                        return "deferred"
                raise error
            raise ProviderError("The cooperative control write was not confirmed.",
                                operation="kernel_get", category="control_unconfirmed")

    def renew_lease(self, cancelled):
        """True once the lease is written or confirmed; False when it will simply be asked again.

        An unconfirmed lease is only read again (never rewritten) while it still
        has time, and a refused renewal is asked again within seconds, so one lost
        reply or one refusal no longer ends the branch.
        """
        try:
            return self.reconnect(self.control, cancelled) != "deferred"
        except ProviderError as error:
            pending = self.ledger.get("pending_control") if self.ledger.get("control_pending") else None
            if (error.category == "control_unconfirmed" and pending
                    and self.clock() < pending["lease_until"] - CONTROL_GIVE_UP_MARGIN):
                if (self.ledger.get("last_failure") or {}).get("category") != "control_unconfirmed":
                    self.save(last_failure={"operation": error.operation, "category": error.category,
                                            "http_status": error.http_status})
                return False
            raise

    def status(self):
        state = self.call("status", reference=self.reference)["state"]
        changed = self.ledger.get("provider_state") != state
        checked_at = self.timestamp()
        self.save(provider_state=state, provider_checked_at=checked_at,
                  provider_observed_at=checked_at if changed else self.ledger.get("provider_observed_at"))
        if changed:
            self.milestone("provider_" + state.lower() + "_observed")
        if state in TERMINAL:
            self.save(terminal=state, remote_stopped=True)
        return state

    def drain(self, progress):
        with self._drain_lock:
            if self._progress_error:
                raise self._progress_error
            self._drain(progress)

    def _drain(self, progress):
        if self.stream is None:
            if self.ledger.get("child_completed_observed"):
                return
            if self.monotonic() < self._next_stream_at:
                return
            self.stream = self.transport.stream(self.reference, self.ledger["snapshot"]["context"])
        events = self.stream.drain()
        # returncode() joins the stdout reader after process exit. That reader
        # can enqueue the final acknowledgement AFTER the first queue drain.
        ended = self.stream.returncode() is not None
        if ended:
            events.extend(self.stream.drain())
        for event in events:
            if "control" in event:
                stage = event["control"]
                if stage not in {"supervisor_started", "control_ready", "input_ready", "runtime_preparing",
                                 "runtime_ready", "child_running", "child_completed", "output_writing",
                                 "output_written", "cancelled", "failed"}:
                    raise ProviderError("Invalid notebook control event.")
                new_stage = not self.ledger.get(stage + "_observed")
                self.milestone("supervisor_input_ready" if stage == "input_ready" else stage, event)
                self.save(**{stage + "_observed": True})
                if (new_stage and stage in {"supervisor_started", "runtime_preparing", "runtime_ready", "child_running", "output_writing"}
                        and (self.last_sequence == 0 or stage == "output_writing")):
                    self.phase(stage)
                if "failure" in event:
                    if stage != "failed":
                        raise ProviderError("Unexpected child failure stage.")
                    self.save(failure_diagnostic=validate_failure(event["failure"]))
                if "supervisor_failure" in event:
                    status, phase = event.get("supervisor_http_status"), event.get("supervisor_phase")
                    child_code = event.get("supervisor_child_returncode")
                    if (stage != "failed" or phase not in {"startup", "control_check", "input_validation", "child_monitoring"}
                            or status is not None and (type(status) is not int or not 100 <= status <= 599)):
                        raise ProviderError("Invalid supervisor failure metadata.")
                    if child_code is not None and (type(child_code) is not int or not -999 <= child_code <= 999):
                        raise ProviderError("Invalid child exit code.")
                    self.save(supervisor_failure=validate_failure(event["supervisor_failure"]),
                              supervisor_http_status=status, supervisor_phase=phase,
                              supervisor_child_returncode=child_code)
            else:
                sequence = event.get("sequence")
                if type(sequence) is not int or sequence < 1:
                    raise ProviderError("Invalid notebook progress sequence.")
                if sequence > self.last_sequence:
                    progress(event)
                    self.last_sequence = sequence
                    if self.ledger.get("phase") not in {"ml_running", "output_writing"}:
                        self.phase("ml_running")
        if self.stream.reader_failed:
            raise ProviderError("Notebook progress stream could not be validated.")
        if ended or self.ledger.get("child_completed_observed"):
            self.stream.stop()
            self.stream = None
            self._next_stream_at = self.monotonic() + 3

    def reconnect(self, action, cancelled, *, budget=300):
        """Retry reads or a fenced control intent, never an unconfirmed new submit."""
        deadline, attempt = self.clock() + budget, 0
        previous = self.ledger.get("phase", "provider_wait")
        while True:
            if cancelled():
                raise TrainingCancelled("Training stop requested while reconnecting.")
            try:
                result = action()
                if self.ledger.get("phase") == "reconnecting":
                    self.phase(previous)
                return result
            except ProviderError as error:
                if not transient(error):
                    raise
                self.save(phase="reconnecting", last_failure={"category": error.category,
                    "operation": error.operation, "http_status": error.http_status})
                if self.clock() >= deadline:
                    raise ProviderUncertain("Kaggle could not be reached. The original attempt remains fenced.",
                                            category="provider_unknown") from None
                delay = min(30, 2 ** min(attempt + 1, 5)) + random.random()
                attempt += 1
                # Remain responsive to stop even during a longer backoff.
                for _ in range(max(1, int(min(delay, deadline - self.clock())))):
                    if cancelled():
                        raise TrainingCancelled("Training stop requested while reconnecting.")
                    self.sleep(1)

    def run(self, progress, cancelled):
        deadline = self.clock() + 8 * 3600
        queued_polls = 0
        try:
            self.submit(cancelled)
            renewal = self._renewal_due()
            self._start_progress(progress)
            while self.clock() < deadline:
                if cancelled():
                    raise TrainingCancelled("The training run requested cancellation.")
                self.drain(progress)
                state = self.reconnect(self.status, cancelled)
                self.drain(progress)
                if state in TERMINAL:
                    # Provider status and persisted logs arrive independently.
                    # Re-read the SAME version while awaiting its completion
                    # acknowledgement; COMPLETE alone never permits output.
                    wait = TERMINAL_EVENT_WAIT_SECONDS if state == 'COMPLETE' else 3
                    event_deadline = min(deadline, self.clock() + wait)
                    for _ in range(wait + 1):
                        if cancelled():
                            raise TrainingCancelled("The training run requested cancellation.")
                        self.drain(progress)
                        if self.ledger.get("child_completed_observed") or self.ledger.get('failed_observed'):
                            break
                        remaining = event_deadline - self.clock()
                        if remaining <= 0:
                            break
                        self.sleep(min(1, remaining))
                    if state != "COMPLETE" or not self.ledger.get("child_completed_observed") or self.ledger.get('failed_observed'):
                        category = ("ml_execution_failed" if self.ledger.get("failure_diagnostic") or self.ledger.get("supervisor_child_returncode") not in (None, 0) else
                                    "supervisor_failed" if self.ledger.get("supervisor_failure") else
                                    "completion_unconfirmed" if state == 'COMPLETE' else "execution_validation")
                        raise ProviderError("The notebook ended without successful ML output.",
                                            operation='terminal_events', category=category)
                    self._stop_progress()
                    return self.receive_output(cancelled)
                queued_lease = (self._effective_lease() if state == "QUEUED" and self.last_sequence == 0
                                and not self.ledger.get("child_running_observed")
                                and not self.ledger.get("supervisor_started_observed") else None)
                if queued_lease is not None:
                    # A queued run reads its lease only when Kaggle starts it. A Quick Save
                    # now adds a version that Kaggle tries to run and fails, while the queued
                    # one keeps waiting (run 98f8a8bd). The start lease covers the wait.
                    if self.clock() >= queued_lease:
                        raise ProviderError("Kaggle did not start the notebook before its start lease ended.",
                                            operation="provider_wait", category="queue_timeout")
                    if (self.uses_gpu() and not self.ledger.get("gpu_fallback")
                            and self.ledger.get("submit_attempted_at") is not None
                            and self.clock() - self.ledger["submit_attempted_at"] >= GPU_QUEUE_FALLBACK_SECONDS):
                        self._fall_back_to_cpu(cancelled)
                        renewal = self._renewal_due()
                        queued_polls = 0
                        continue
                # Never Quick Save a queued run; once it runs, renew in time (the schedule
                # is always derived from the newest lease written, never from the queue).
                if queued_lease is None and self.clock() >= renewal:
                    # Do not Quick Save an execution already observed terminal.
                    if self.renew_lease(cancelled):
                        renewal = max(self._renewal_due(), self.clock() + CONTROL_REREAD_SECONDS)
                    else:
                        renewal = self.clock() + CONTROL_REREAD_SECONDS + random.random() * 3
                    self.drain(progress)
                    if renewal <= self.clock():
                        continue
                queued_polls = (queued_polls + 1 if state == "QUEUED" and self.last_sequence == 0
                                and not self.ledger.get("child_running_observed") else 0)
                delay = min(15, 3 * 2 ** min(queued_polls - 1, 3)) if queued_polls else 3
                before = (self.last_sequence, bool(self.ledger.get("child_running_observed")), bool(self.ledger.get("child_completed_observed")))
                # Poll Kaggle less during a confirmed queue. Cancellation,
                # incoming ML events and lease renewal remain responsive.
                for _ in range(delay):
                    self.sleep(1)
                    if cancelled():
                        raise TrainingCancelled("The training run requested cancellation.")
                    self.drain(progress)
                    after = (self.last_sequence, bool(self.ledger.get("child_running_observed")), bool(self.ledger.get("child_completed_observed")))
                    if after != before or (queued_lease is None and self.clock() >= renewal):
                        break
            raise ProviderUncertain("Kaggle execution exceeded its monitoring deadline.", category="provider_unknown")
        except ProviderError as error:
            if not isinstance(error, TrainingCancelled) and (isinstance(error, ProviderUncertain) or transient(error)
                    or error.category == "control_unconfirmed" or self.ledger.get("control_pending")
                    or (self.ledger.get("submit_pending") and not self.ledger.get("submit_rejected"))):
                self.save(phase="needs_attention", last_failure={"operation": error.operation,
                    "category": error.category, "http_status": error.http_status})
                raise ProviderUncertain("Kaggle outcome needs confirmation. No replacement job was submitted.",
                                        category="provider_unknown") from None
            raise
        finally:
            error_in_flight = sys.exc_info()[0] is not None
            try:
                try:
                    self._stop_progress()
                except Exception:
                    if not error_in_flight:
                        raise
            finally:
                if self.stream is not None:
                    self.stream.stop()  # Stops the log reader, never claims remote cancellation.
                    self.stream = None

    def receive_output(self, cancelled):
        attempted = [False]
        def receive():
            if attempted[0]:
                output = self.directory / "output"
                if output.exists():
                    root, resolved = self.directory.resolve(strict=True), output.resolve(strict=True)
                    if (output.is_symlink() or any(p.is_symlink() for p in output.parents)
                            or resolved == root or not resolved.is_relative_to(root)):
                        raise ProviderError("Unsafe partial-output directory.", category="unsafe_destination")
                    shutil.rmtree(resolved)
            attempted[0] = True
            return self.fetch(cancelled=cancelled)
        return self.reconnect(receive, cancelled)

    def stop(self):
        if self.ledger.get("remote_stopped"):
            return True
        if not self.ledger.get("submit_pending") and not self.ledger.get("version"):
            self.save(remote_stopped=True)
            return True
        if not self.ledger.get("version"):
            if self.ledger.get("submit_rejected") and not self.call(
                    "resource_exists", kind="notebook", reference=self.ledger["reference"])["exists"]:
                self.save(remote_stopped=True, notebook_cleaned=True)
                return True
            if not self.ledger.get("submit_rejected") and self.ledger.get("expected_version") is None:
                # The push reply was lost: reading the notebook would only 404
                # forever if Kaggle never created it. Decide by absence + lease.
                stopped = self._stop_unconfirmed_push()
                if stopped is not None:
                    return stopped
            remote = self.call("kernel_get", reference=self.ledger["reference"])
            self.verify_remote(remote)
            self.save(version=remote["current_version_number"])
        if self.status() not in TERMINAL:
            if self._lease_expired():
                # The notebook reads its lease at start and every 3 s, so it cannot be
                # training. A queued run that Kaggle starts later exits at once.
                self.save(remote_stopped=True, stopped_by_lease_expiry=True)
                return True
            if self.ledger.get("stop_waiting_since") and self.clock() < self.ledger.get("stop_next_poll_at", 0):
                return False  # The signal is written; the watcher sweeps every 2 seconds.
            if self.ledger.get("session_id") and not self.ledger.get("cancel_session_pending"):
                self.save(cancel_session_pending=True)
                self.call("cancel_session", reference=self.reference, session_id=self.ledger["session_id"])
            self.control(cancel=True)
            # The owning watcher retries until the exact original version is
            # terminal. Expiry is additional protection, never a fake stop ack.
            # A notebook still queued on Kaggle reads the signal only when Kaggle
            # starts it, so the wait can be long: remember since when for the UI.
            self.save(stop_waiting_since=self.ledger.get("stop_waiting_since") or self.timestamp(),
                      stop_next_poll_at=self.clock() + STOP_POLL_SECONDS)
            return False
        return True

    def fetch(self, *, cancelled=lambda: False):
        if not self.ledger.get("remote_stopped") or self.ledger.get("terminal") != "COMPLETE":
            raise ProviderError("Only completed output may be received.")
        self.phase("output_listing")
        files = self.call("output_list", reference=self.reference)["files"]
        listing_lock = threading.RLock()
        stop_transfers = threading.Event()
        cancel_lock = threading.Lock()
        cancellation = {"checked_at": float("-inf"), "requested": False}
        def cancel_check():
            if stop_transfers.is_set():
                return True
            with cancel_lock:
                if self.monotonic() - cancellation["checked_at"] >= .5:
                    cancellation.update(checked_at=self.monotonic(), requested=bool(cancelled()))
                return cancellation["requested"]
        def listed_url(name):
            nonlocal files
            for retry in range(12):
                if cancel_check():
                    raise TrainingCancelled("Output listing was cancelled.")
                if name in files:
                    return files[name]
                if retry < 11:
                    self.sleep(5)
                    files = self.call("output_list", reference=self.reference)["files"]
            raise ProviderError("Notebook output file is not ready.", operation="output_listing", category="file_not_ready")

        def refreshed_url(name):
            nonlocal files
            with listing_lock:
                files = self.call("output_list", reference=self.reference)["files"]
                return listed_url(name)
        manifest_name = "output/manifest.json"
        manifest_url = listed_url(manifest_name)
        output = self.directory / "output"
        output.mkdir(exist_ok=False)
        self.phase("output_download")
        with self.measured("manifest_download"):
            self.downloader(manifest_url, output / "manifest.json", limit=1024 * 1024,
                            refresh_url=lambda: refreshed_url(manifest_name), cancelled=cancel_check)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("context") != self.ledger["snapshot"]["context"] or not isinstance(manifest.get("files"), list):
            raise ProviderError("Output manifest belongs to another attempt.", operation="output_manifest", category="context_mismatch")
        entries, total, names = manifest["files"], 0, set()
        if len(entries) > MAX_FILES:
            raise ProviderError("Output file count exceeds its budget.", operation="output_manifest", category="file_budget")
        for item in entries:
            if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
                raise ProviderError("Invalid output descriptor.", operation="output_manifest", category="invalid_descriptor")
            name = relative_path(item["path"])
            if (name in names or name == "manifest.json" or name.startswith("manifest.json/")
                    or any(name.startswith(other + "/") or other.startswith(name + "/") for other in names)
                    or type(item["size"]) is not int or item["size"] <= 0
                    or not isinstance(item["sha256"], str) or not re.fullmatch("[a-f0-9]{64}", item["sha256"])):
                raise ProviderError("Invalid output path, size or checksum.", operation="output_manifest", category="invalid_descriptor")
            names.add(name)
            total += item["size"]
        if total > MAX_BYTES:
            raise ProviderError("Output bytes exceed their budget.", operation="output_manifest", category="byte_budget")
        # Resolve the immutable manifest's paths first. A bounded pool then
        # reuses one HTTP session per thread, never a shared mutable Session.
        downloads = [(item, listed_url("output/" + item["path"])) for item in entries]
        sessions, local, sessions_lock = [], threading.local(), threading.Lock()
        def receive(item, url):
            import requests
            if not hasattr(local, "session"):
                local.session = requests.Session()
                with sessions_lock:
                    sessions.append(local.session)
            if cancel_check():
                raise TrainingCancelled("Output reception was cancelled.")
            remote = "output/" + item["path"]
            with self.measured("output_download", byte_count=item["size"]):
                self.downloader(url, output / item["path"], limit=item["size"], expected_size=item["size"],
                                expected_sha256=item["sha256"], refresh_url=lambda: refreshed_url(remote),
                                session=local.session, cancelled=cancel_check)
        try:
            with self.measured("output_transfer_wall"), ThreadPoolExecutor(max_workers=3, thread_name_prefix="kaggle-output") as pool:
                futures = [pool.submit(receive, item, url) for item, url in downloads]
                try:
                    for future in as_completed(futures):
                        future.result()
                except Exception:
                    stop_transfers.set()
                    for future in futures:
                        future.cancel()
                    raise
        finally:
            for session in sessions:
                session.close()
        if cancel_check():
            raise TrainingCancelled("Output verification was cancelled.")
        self.phase("output_verification")
        with self.measured("output_verification"):
            result = read_bundle(output, self.ledger["snapshot"]["context"])
        self.phase("output_verified")
        return result

    def cleanup(self):
        if not self.ledger.get("remote_stopped"):
            return False
        self.milestone("cleanup_started")
        if not self._clean_abandoned():
            return False
        # Read identity before each destructive provider operation. References
        # were derived from a unique attempt UUID and never supplied by a user.
        if self.ledger.get("version") and not self.ledger["notebook_cleaned"]:
            if self.ledger.get("notebook_delete_pending") and not self.call(
                    "resource_exists", kind="notebook", reference=self.ledger["reference"])["exists"]:
                self.save(notebook_cleaned=True)
            else:
                remote = self.call("kernel_get", reference=self.ledger["reference"])
                self.verify_remote(remote)
                self.save(notebook_delete_pending=True)
                if not self._delete("notebook", self.ledger["reference"]):
                    return False
                self.save(notebook_cleaned=True)
        if self.ledger["dataset_pending"] and not self.ledger["dataset_cleaned"]:
            if not self.call(
                    "resource_exists", kind="dataset", reference=self.ledger["dataset_reference"])["exists"]:
                self.save(dataset_cleaned=True)
            else:
                self.call("dataset_check", reference=self.ledger["dataset_reference"])
                self.save(dataset_delete_pending=True)
                if not self._delete("dataset", self.ledger["dataset_reference"]):
                    return False
                self.save(dataset_cleaned=True)
        self.milestone("cleanup_confirmed")
        return True

    def _delete(self, kind, reference):
        """Delete one per-attempt resource; True only when a read-back shows it is gone.

        A delete is idempotent, but a lost reply does not prove it landed: read the
        resource back first and send the delete again only while it still exists.
        Refusals (not network errors) still fail at once.
        """
        for attempt in range(1, CLEANUP_ATTEMPTS + 1):
            try:
                self.call("cleanup", **{kind: reference})
                break
            except ProviderError as error:
                if not transient(error) or attempt == CLEANUP_ATTEMPTS:
                    raise
            self.sleep(CLEANUP_RETRY_SECONDS * attempt)
            if not self.call("resource_exists", kind=kind, reference=reference)["exists"]:
                return True
        return not self.call("resource_exists", kind=kind, reference=reference)["exists"]
