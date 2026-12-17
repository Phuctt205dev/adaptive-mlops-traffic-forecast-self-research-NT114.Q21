"""One worker operation, durable cancellation and scoped artifact cleanup.

Imported only by the training worker entrypoint. HTTP start is short; the
controller owns a real subprocess/remote execution until it is stopped.
"""
import copy
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager

from sqlalchemy import select

from backend.app.core.errors import ApplicationError
from backend.app.db.models import TrainingRun
from backend.app.db.training_execution import TrainingExecution
from backend.app.services import training_execution as state
from src.cloud_training.artifacts import read_bundle

logger = logging.getLogger(__name__)
from src.cloud_training.kaggle_execution import KaggleExecution, ProviderUncertain, TrainingCancelled, initial_ledger
from src.cloud_training.kaggle_transport import ProviderError, SDKTransport
from src.cloud_training.package import configuration_digest, kaggle_accelerator, prepare_package
from src.cloud_training.process import ExecutionProcess, cleanup_execution, execution_directory
from src.cloud_training.telemetry import operation_timing
from src.local_training.execution import LocalExecution, initial_ledger as local_ledger


def failure_facts(error, phase, branch):
    """Keep technical locations without exception text, locals or credentials."""
    return {'training_operation_failed': True, 'phase': phase, 'branch': branch,
            'error_type': type(error).__name__,
            'frames': [{'file': Path(frame.filename).name, 'line': frame.lineno}
                       for frame in traceback.extract_tb(error.__traceback__)[-6:]]}


def failure_code(backend, provider_started, error):
    """Run error code for a failed branch; a Kaggle queue timeout keeps its own reason."""
    if backend != "kaggle" or not provider_started:
        return "training_failed"
    if isinstance(error, ProviderError) and error.category == "queue_timeout":
        return "kaggle_queue_timeout"
    if isinstance(error, ProviderError) and error.category == "ml_execution_failed":
        return "training_failed"
    return "cloud_unavailable"


def delete_prefix(store, prefix):
    """Only callers deriving UUID-owned staging prefixes may invoke this."""
    if not prefix.endswith("/"):
        raise ValueError("Cleanup requires an exact directory prefix.")
    count, token = 0, None
    while True:
        arguments = {"Bucket": store.bucket, "Prefix": prefix, "MaxKeys": 1000}
        if token:
            arguments["ContinuationToken"] = token
        response = store.client.list_objects_v2(**arguments)
        keys = [item["Key"] for item in response.get("Contents", [])]
        if any(not key.startswith(prefix) for key in keys):
            raise ValueError("Storage returned an out-of-scope cleanup key.")
        count += len(keys)
        if count > 20000:
            raise ValueError("Cleanup exceeded its object budget.")
        if keys:
            result = store.client.delete_objects(Bucket=store.bucket, Delete={"Objects": [{"Key": key} for key in keys], "Quiet": True})
            if result.get("Errors"):
                return False
        if not response.get("IsTruncated"):
            break
        token = response.get("NextContinuationToken")
        if not token:
            raise ValueError("Storage cleanup pagination was incomplete.")
    return not store.client.list_objects_v2(Bucket=store.bucket, Prefix=prefix, MaxKeys=1).get("Contents")


class WorkerController:
    def __init__(self, sessions, training, bridge, *, role, identity, root, project,
                 username="", transport=None, operation_lock=None, barrier_factory=None, status_state=None,
                 producer_profile=None):
        self.sessions, self.training, self.bridge = sessions, training, bridge
        self.role, self.identity, self.root = role, identity, Path(root)
        self.project, self.username = Path(project), username
        self.transport = transport or SDKTransport(username, repository=self.project, persistent=True)
        self.barrier_factory = barrier_factory
        self.status_state = status_state
        self.producer_profile = producer_profile
        self.worker = identity["pod"] + ":" + str(uuid.uuid4())
        self.operation_lock = operation_lock or threading.Lock()
        self.handles, self.handles_lock = {}, threading.RLock()
        self._lease_count, self._lease_run_id = 0, None
        self._verification_lock = threading.Lock()
        self._next_dispatch_check = 0
        self._dispatch_cursor = 0
        self.shutdown = threading.Event()
        self.watcher = None

    def owns(self, branch):
        return (self.role == "tree" and branch == "tree") or (self.role == "recurrent" and branch in {"lstm", "gru"})

    def save_provider(self, run_id, branch, attempt, value):
        with self.sessions() as db:
            state.update_provider(db, run_id, branch, attempt, value)

    @contextmanager
    def local_admission(self):
        from sqlalchemy import text
        with self.sessions() as db:
            if db.get_bind().dialect.name != "postgresql":
                raise RuntimeError("Local resource admission requires PostgreSQL advisory locking.")
            admitted = db.scalar(text("SELECT pg_try_advisory_xact_lock(73918046701)"))
            try:
                yield bool(admitted)
            finally:
                db.rollback()  # Releases the lock even when a Kubernetes reply is lost.

    def start(self, run_id, branch):
        if not self.owns(branch):
            raise ApplicationError("worker_role_mismatch", "Wrong worker role for this branch.", 409)
        key = (str(run_id), branch)
        with self.handles_lock, self.sessions() as db:
            run, dataset, _region = self.training._get_training_context(db, run_id)
            if (run.configuration_json or {}).get("_execution_protocol") != 2:
                raise ApplicationError("training_protocol_mismatch", "This endpoint requires a controlled training run.", 409)
            record = state.execution(db, run_id)
            state.assert_open(record)
            from backend.app.services.training_policy import cloud_configuration
            cloud_configuration(run.configuration_json or {})
            if record.backend == "local":
                from backend.app.services.training_policy import require_backend
                require_backend(self.training.get_settings(), run.configuration_json)
            current = record.branches_json[branch]
            if current.get("attempt_id"):
                if current["state"] not in {"ready", "skipped"} and key not in self.handles:
                    raise ApplicationError("training_recovery_pending", "This attempt needs recovery before more work.", 409)
                return self.response(db, run_id, branch)
            pending = db.scalars(select(TrainingExecution).where(TrainingExecution.state != "completed")).all()
            if any(self.owns(name) and item.get("attempt_id") and not item.get("cleanup_confirmed")
                   and (pending_run.cancel_requested or item.get("provider", {}).get("phase") == "needs_attention")
                   for pending_run in pending for name, item in pending_run.branches_json.items()):
                raise ApplicationError("training_recovery_pending", "An earlier attempt is still being stopped or cleaned.", 503)
            joining = (self.role == "recurrent" and self._lease_run_id == str(run_id)
                       and 0 < self._lease_count < 2)
            acquired = not joining
            if acquired and not self.operation_lock.acquire(blocking=False):
                raise ApplicationError("training_worker_busy", "This worker already owns a training operation.", 503)
            claimed_slot = False
            try:
                current = state.claim_branch(db, run_id, branch, self.worker)
                self._lease_count += 1
                self._lease_run_id = str(run_id)
                claimed_slot = True
                if self.status_state is not None:
                    self.status_state["busy"] = True
                    self.status_state["active_cloud_branches"] = self._lease_count
                    self.status_state["operation_count"] += 1
                handle = {"attempt_id": current["attempt_id"], "process": None, "provider": None,
                          "lease_owned": True, "stopped": False, "thread": None, "failed": False, "barrier": None,
                          "backend": record.backend}
                self.handles[key] = handle
                thread = threading.Thread(target=self.execute, args=(run_id, branch, handle), daemon=True)
                handle["thread"] = thread
                thread.start()
            except Exception:
                self.handles.pop(key, None)
                if claimed_slot:
                    self.release_slot()
                elif acquired:
                    self.operation_lock.release()
                if current.get("attempt_id"):
                    state.fail_run(db, run_id, branch, current["attempt_id"], "worker_restarted")
                raise
            # A failed HTTP snapshot does not undo an already-started owner.
            # Airflow can repeat start and obtain this same durable attempt.
            return self.response(db, run_id, branch)

    def response(self, db, run_id, branch, after=0):
        run, dataset, _ = self.training._get_training_context(db, run_id)
        record = state.execution(db, run_id)
        result = state.snapshot(record, run, dataset)
        result["events"] = [event for event in result["events"] if event["sequence"] > after]
        result.update(attempt_id=record.branches_json[branch]["attempt_id"],
                      branch_state=record.branches_json[branch]["state"],
                      artifact_receipt=record.branches_json[branch].get("receipt"),
                      execution_worker={**self.identity, "control_revision": "cloud-training-v1"})
        # Provider journal belongs to the worker, not the browser/Airflow log.
        result["branches"] = {name: {key: value for key, value in entry.items() if key != "provider"}
                              for name, entry in result["branches"].items()}
        return result

    def status(self, run_id, branch, attempt, after):
        if not self.owns(branch) or type(after) is not int or after < 0:
            raise ApplicationError("training_poll_invalid", "Invalid training polling request.", 422)
        with self.sessions() as db:
            state.heartbeat(db, run_id, branch, attempt)
            return self.response(db, run_id, branch, after)

    def cancelled(self, run_id, branch, attempt):
        with self.sessions() as db:
            record = state.execution(db, run_id)
            current = state.matching_attempt(record, branch, attempt)
            if record.cancel_requested or record.state not in {"running", "queued"}:
                return True
            if current.get("airflow_lease_until", 0) < time.time():
                state.fail_run(db, run_id, branch, attempt, "monitoring_timeout")
                return True
            return self.shutdown.is_set()

    def progress(self, run_id, branch, attempt, event):
        with self.sessions() as db:
            state.progress(db, run_id, branch, attempt, event)

    def execute(self, run_id, branch, handle):
        attempt = handle["attempt_id"]
        cancelled = lambda: self.cancelled(run_id, branch, attempt)
        progress = lambda event: self.progress(run_id, branch, attempt, event)
        directory = execution_directory(self.root, str(run_id), branch, attempt)
        phase = 'prepare_input'
        backend = handle.get("backend", "kaggle")
        preparation_start = time.monotonic()
        preparation = {"backend": handle.get("backend", "kaggle"), "phase": "prepare_input", "telemetry": {}}
        attempt_transport = None
        try:
            self.save_provider(run_id, branch, attempt, preparation)
            if self.barrier_factory:
                barrier = self.barrier_factory()
                barrier.__enter__()
                handle["barrier"] = barrier
            directory.mkdir(parents=True, exist_ok=False)
            with self.sessions() as db:
                run, dataset, _ = self.training._get_training_context(db, run_id)
                configuration = copy.deepcopy(run.configuration_json)
                context = {"run_id": str(run.id), "region_id": str(run.region_id), "dataset_id": str(run.dataset_id),
                           "branch": branch, "attempt_id": attempt,
                           "configuration_sha256": configuration_digest(configuration)}
                backend = state.execution(db, run_id).backend
                skip = not any(state.MODEL_BRANCH.get(name) == branch for name in configuration["selected_models"])
                profile = None
                if backend == "kaggle" and not skip:
                    packages = ["scikit-learn", "joblib", "pandas"]
                    if branch == "tree" and "xgboost_lag" in configuration["selected_models"]:
                        packages.append("xgboost")
                    if branch == "tree" and "lightgbm_lag" in configuration["selected_models"]:
                        packages.append("lightgbm")
                    profile = {name: importlib.metadata.version(
                        'xgboost-cpu' if name == 'xgboost' and self.producer_profile is not None else name)
                        for name in packages}
                    if self.producer_profile is not None:
                        if any(self.producer_profile.get(name) != value for name, value in profile.items()):
                            raise RuntimeError('Worker and producer dependency contracts differ')
                        if configuration.get("shap", {}).get("enabled", True):
                            profile['shap'] = self.producer_profile['shap']
                    elif configuration.get("shap", {}).get("enabled", True):
                        profile["shap"] = importlib.metadata.version("shap")
                if not skip:
                    source = self.training._ensure_dataset_downloaded(dataset, run)
                    snapshot = prepare_package(self.project, source, configuration, context, directory / "input", dataset.sha256, profile)
                    registered_rows = dataset.row_count
            operation_timing(preparation["telemetry"], "prepare_input", time.monotonic() - preparation_start)
            if cancelled():
                raise TrainingCancelled("Training stopped before execution.")
            if skip:
                # Explicit empty receipt preserves the DAG/bridge contract.
                # No upload, notebook, GPU allocation or local fit is needed.
                result = {"branch": branch, "status": "skipped", "candidates": []}
                handle["stopped"] = True
                self.save_provider(run_id, branch, attempt, {"backend": backend, "skipped": True, "started": False})
            elif backend == "local":
                phase = 'local_execution'
                ledger = local_ledger(snapshot)
                ledger["telemetry"] = preparation["telemetry"]
                self.save_provider(run_id, branch, attempt, ledger)
                provider = LocalExecution(self.bridge.store, directory, ledger,
                    lambda value: self.save_provider(run_id, branch, attempt, value), self.training.get_settings(), admission=self.local_admission)
                handle["provider"] = provider
                result = provider.run(progress, cancelled)
                handle["stopped"] = True
                if not provider.cleanup():
                    raise RuntimeError("Local staging cleanup is not confirmed.")
            elif backend == "kaggle":
                if not self.username or not self.training.get_settings().cloud_training_enabled:
                    raise ApplicationError("cloud_training_not_ready", "Cloud execution is not configured on this worker.", 503)
                phase = 'prepare_notebook'
                ledger = initial_ledger(snapshot, self.username, kaggle_accelerator(configuration, branch))
                ledger["telemetry"] = preparation["telemetry"]
                ledger["workload"] = {"configuration_sha256": context["configuration_sha256"],
                    "dataset_sha256": snapshot["files"]["dataset.csv"]["sha256"],
                    "source_sha256": snapshot["files"]["source.bin"]["sha256"], "registered_dataset_rows": registered_rows}
                self.save_provider(run_id, branch, attempt, ledger)
                attempt_transport = self.transport.fork() if hasattr(self.transport, "fork") else self.transport
                provider = KaggleExecution(attempt_transport, directory, ledger,
                    lambda value: self.save_provider(run_id, branch, attempt, value))
                handle["provider"] = provider
                phase = 'provider_execution'
                result = provider.run(progress, cancelled)
                handle["stopped"] = True
                with provider.measured("cloud_cleanup"):
                    if not provider.cleanup():
                        raise RuntimeError("Cloud staging cleanup was not confirmed.")
            if cancelled():
                raise TrainingCancelled("Training stopped before result publication.")
            phase = 'verify_serving'
            provider = handle["provider"]
            if provider:
                provider.phase("verify_serving")
            verify_started = time.monotonic()
            self.verify_serving(directory, context, result, handle, cancelled)
            if provider:
                telemetry = copy.deepcopy(provider.ledger.get("telemetry", {}))
                operation_timing(telemetry, "verify_serving", time.monotonic() - verify_started)
                provider.save(telemetry=telemetry)
            phase = 'publish_branch'
            if provider:
                provider.phase("publish_branch")
            publish_started = time.monotonic()
            with self.sessions() as db:
                # Serialize publication against a concurrent sibling failure.
                record = state.execution(db, run_id, lock=True)
                state.assert_open(record)
                run = db.get(TrainingRun, run_id)
                receipt = self.bridge.publish_branch(run, branch, result)
                state.branch_ready(db, run_id, branch, attempt, receipt, skipped=result.get("status") == "skipped")
            if provider:
                telemetry = copy.deepcopy(provider.ledger.get("telemetry", {}))
                operation_timing(telemetry, "publish_branch", time.monotonic() - publish_started)
                provider.save(telemetry=telemetry)
                provider.phase("branch_ready")
            cleanup_execution(self.root, str(run_id), branch, attempt)
        except Exception as error:
            if isinstance(error, ProviderUncertain):
                # Keep both the durable attempt and the worker slot. A network
                # failure is not a stop acknowledgement or permission to refit.
                if handle["provider"] is not None:
                    handle["provider"].phase("needs_attention")
                return
            handle["failed"] = True
            # A pre-provider packaging error otherwise leaves only the generic
            # browser message. Preserve its location without logging payloads.
            logger.error("Training branch failed: %s", json.dumps(failure_facts(error, phase, branch)))
            if handle["provider"] is not None and isinstance(error, ProviderError):
                # Keep only normalized technical facts, never SDK exception text.
                try:
                    handle["provider"].save(last_failure={"operation": error.operation, "category": error.category,
                                                           "http_status": error.http_status,
                                                           "diagnostic": error.diagnostic or {}})
                except Exception:
                    pass  # Diagnostics must not prevent the fail/stop fence.
            if handle["process"] is not None:
                handle["stopped"] = handle["process"].stop()
            if handle["provider"] is None:
                operation_timing(preparation["telemetry"], "prepare_input", time.monotonic() - preparation_start, failed=True)
                try:
                    self.save_provider(run_id, branch, attempt, preparation)
                except Exception:
                    pass
            with self.sessions() as db:
                db.rollback()
                state.fail_run(db, run_id, branch, attempt, failure_code(backend, handle["provider"] is not None, error))
            # Watcher retries network/cleanup failures without making a new fit.
        finally:
            if attempt_transport is not None and attempt_transport is not self.transport:
                attempt_transport.close()
            if handle["stopped"]:
                self.release(handle)

    def verify_serving(self, directory, context, result, handle, cancelled):
        # GPU fits may run together on Kaggle. Keep CPU reload checks serial on
        # this worker so two TensorFlow imports do not double local memory peaks.
        while not self._verification_lock.acquire(timeout=.25):
            if cancelled():
                raise TrainingCancelled("Serving verification was cancelled while waiting.")
        try:
            if cancelled():
                raise TrainingCancelled("Serving verification was cancelled.")
            return self._verify_serving(directory, context, result, handle, cancelled)
        finally:
            self._verification_lock.release()

    def _verify_serving(self, directory, context, result, handle, cancelled):
        candidates = result.get("candidates", [])
        if not candidates:
            return
        entries = []
        for candidate in candidates:
            if not candidate.get("compatibility_file"):
                raise RuntimeError("The ML result lacks serving compatibility samples.")
            entries.append({key: candidate.get(key) for key in (
                "model_file", "model_family", "preprocessor_file", "compatibility_file")})
        request = directory / "serving-check.json"
        request.write_text(json.dumps(entries), encoding="utf-8")
        child = ExecutionProcess([sys.executable, "-u", "-B", str(self.project / "scripts/cloud_training/verify_execution.py"),
                                  "--request", str(request)], context, cwd=self.project)
        handle["process"], handle["stopped"] = child, False
        deadline = time.monotonic() + 180
        try:
            while child.returncode() is None:
                if cancelled() or time.monotonic() >= deadline:
                    raise RuntimeError("CPU compatibility verification was interrupted.")
                self.shutdown.wait(.25)
            if child.returncode() != 0:
                raise RuntimeError("The saved model could not be reloaded for serving.")
        finally:
            handle["stopped"] = child.stop()

    def release(self, handle):
        with self.handles_lock:
            if handle.get("barrier") is not None:
                barrier = handle["barrier"]
                handle["barrier"] = None
                try:
                    barrier.__exit__(None, None, None)
                except Exception:
                    handle["failed"] = True
            if handle["lease_owned"]:
                handle["lease_owned"] = False
                self.release_slot()

    def release_slot(self):
        # Called under handles_lock. Cleanup/lifecycle still see one exclusive
        # run lock until the last owned neural branch has stopped.
        self._lease_count -= 1
        if self._lease_count == 0:
            self._lease_run_id = None
            self.operation_lock.release()
        if self.status_state is not None:
            self.status_state.update(busy=self._lease_count > 0, active_cloud_branches=self._lease_count)

    def prefixes(self, run, branch):
        region, run_id = str(uuid.UUID(str(run.region_id))), str(uuid.UUID(str(run.id)))
        if branch not in state.BRANCHES:
            raise ValueError("Invalid cleanup branch.")
        return (self.bridge.store.prefix + f"/regions/{region}/runs/{run_id}/branches/{branch}/",
                f"models/distributed-serving/v1/{region}/{run_id}/")

    def sweep(self, *, recovery=False):
        with self.sessions() as db:
            records = db.scalars(select(TrainingExecution).where(TrainingExecution.dismissed.is_(False),
                TrainingExecution.state.in_(["queued", "running", "finalizing", "cancelling", "completed"]))
                .order_by(TrainingExecution.created_at, TrainingExecution.training_run_id)).all()
            ids = [record.training_run_id for record in records]
            queued_ids = [record.training_run_id for record in records if record.state == 'queued'
                          and not any(b.get('attempt_id') for b in record.branches_json.values())]
        # One role owns this check. Bound API traffic independently of the 2s
        # cleanup watcher; never use a read failure to cancel a real attempt.
        if self.role == 'tree' and time.monotonic() >= self._next_dispatch_check:
            self._next_dispatch_check = time.monotonic() + 15
            selected = [queued_ids[(self._dispatch_cursor + offset) % len(queued_ids)]
                        for offset in range(min(3, len(queued_ids)))]
            self._dispatch_cursor += len(selected)
            for run_id in selected:
                with self.sessions() as db:
                    state.reconcile_dispatch(db, run_id)
        for run_id in ids:
            for branch in state.BRANCHES:
                if not self.owns(branch):
                    continue
                with self.sessions() as db:
                    record = state.execution(db, run_id)
                    current = copy.deepcopy(record.branches_json[branch])
                    if not current.get("attempt_id"):
                        continue
                    key, attempt = (str(run_id), branch), current["attempt_id"]
                    with self.handles_lock:
                        handle = self.handles.get(key)
                    running_thread = handle and handle["thread"] and handle["thread"].is_alive()
                    if (current.get("provider", {}).get("phase") == "needs_attention"
                            and not record.cancel_requested):
                        continue
                    if (recovery and record.state not in {"completed", "failed"}
                            and current.get("worker") != self.worker):
                        state.fail_run(db, run_id, branch, attempt, "worker_restarted")
                        record = state.execution(db, run_id)
                    if handle and handle["failed"] and not running_thread and record.state not in {"completed", "failed"}:
                        state.fail_run(db, run_id, branch, attempt)
                        record = state.execution(db, run_id)
                    if not running_thread and current["state"] == "running" and not record.cancel_requested:
                        state.fail_run(db, run_id, branch, attempt, "worker_restarted")
                        record = state.execution(db, run_id)
                    if record.state != "completed" and not record.cancel_requested:
                        continue
                    if running_thread or (record.cancel_requested and current.get("cleanup_confirmed")):
                        continue
                    provider_journal = current.get("provider") or {"backend": record.backend}
                    if record.state == "completed" and provider_journal.get("staging_cleaned"):
                        continue
                    run = db.get(TrainingRun, run_id)
                    exchange, serving = self.prefixes(run, branch)
                    completed = record.state == "completed"
                attempt_transport = None
                try:
                    directory = execution_directory(self.root, str(run_id), branch, attempt)
                    stopped = bool(handle and handle["stopped"])
                    if provider_journal["backend"] == "local" and provider_journal.get("snapshot"):
                        provider = LocalExecution(self.bridge.store, directory, provider_journal,
                            lambda value, r=run_id, b=branch, a=attempt: self.save_provider(r, b, a, value), self.training.get_settings())
                        stopped = provider.stop()
                        cleaned_cloud = stopped and provider.cleanup()
                    elif provider_journal["backend"] == "kaggle" and provider_journal.get("snapshot"):
                        directory.mkdir(parents=True, exist_ok=True)
                        attempt_transport = self.transport.fork() if hasattr(self.transport, "fork") else self.transport
                        provider = KaggleExecution(attempt_transport, directory, provider_journal,
                            lambda value, r=run_id, b=branch, a=attempt: self.save_provider(r, b, a, value))
                        stopped = provider.stop()
                        with provider.measured("cloud_cleanup"):
                            cleaned_cloud = stopped and provider.cleanup()
                        provider_journal = copy.deepcopy(provider.ledger)
                    else:
                        # A local child in a dead container cannot survive. In
                        # a same-container supervisor restart, inspect its exact
                        # proc command before signalling the owned process group.
                        stopped = stopped or not provider_journal.get("started") or provider_journal.get("stopped", False)
                        pid = provider_journal.get("pid")
                        if not stopped and sys.platform == "linux" and type(pid) is int:
                            proc = Path("/proc") / str(pid)
                            if not proc.exists():
                                stopped = True
                            else:
                                import signal
                                command = (proc / "cmdline").read_bytes().split(b"\0")
                                if str(directory / "input/job.json").encode() not in command or os.getpgid(pid) != pid:
                                    raise RuntimeError("Local recovery process ownership is unconfirmed.")
                                os.killpg(pid, signal.SIGTERM)
                        cleaned_cloud = True
                    cleaned = False
                    if stopped and cleaned_cloud:
                        cleaned = delete_prefix(self.bridge.store, exchange)
                        if not completed and branch == "tree":
                            cleaned = delete_prefix(self.bridge.store, serving) and cleaned
                            from backend.app.services.training_tracking import TrainingTracker
                            cleaned = TrainingTracker().cleanup(run) and cleaned
                        cleaned = cleanup_execution(self.root, str(run_id), branch, attempt) and cleaned
                    if not completed:
                        with self.sessions() as db:
                            state.acknowledge_stop(db, run_id, branch, attempt, stopped=bool(stopped), cleaned=bool(cleaned))
                    elif cleaned:
                        self.save_provider(run_id, branch, attempt, {**provider_journal, "staging_cleaned": True})
                    if stopped and handle:
                        self.release(handle)
                    if cleaned:
                        with self.handles_lock:
                            self.handles.pop(key, None)
                except Exception:
                    # Retain cancelling/red state and retry. No raw SDK, path,
                    # token or dataset value enters application logs.
                    continue
                finally:
                    if attempt_transport is not None and attempt_transport is not self.transport:
                        attempt_transport.close()

    def boot(self):
        self.root.mkdir(parents=True, exist_ok=True)
        # Fence old attempts before accepting HTTP, but never block the server
        # startup on Kaggle/network cleanup. The watcher reconciles those jobs.
        with self.sessions() as db:
            ids = list(db.scalars(select(TrainingExecution.training_run_id).where(
                TrainingExecution.state.in_(["running", "finalizing", "queued", "cancelling"]))))
        for run_id in ids:
            with self.sessions() as db:
                record = state.execution(db, run_id)
                for branch, current in record.branches_json.items():
                    if current.get("provider", {}).get("phase") == "needs_attention" and not record.cancel_requested:
                        continue
                    if self.owns(branch) and current.get("attempt_id") and current.get("worker") != self.worker:
                        state.fail_run(db, run_id, branch, current["attempt_id"], "worker_restarted")
                        break
        def watch():
            while not self.shutdown.wait(2):
                try:
                    self.sweep()
                except Exception:
                    pass
        self.watcher = threading.Thread(target=watch, daemon=True)
        self.watcher.start()
