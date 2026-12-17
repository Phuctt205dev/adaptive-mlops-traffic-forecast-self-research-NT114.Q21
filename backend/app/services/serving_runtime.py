"""Tracked serving cache/queue contract ported from the deployed runtime.

The release manifest verifies this source before application imports.
"""

import asyncio
import logging
import os
import re
import threading
import uuid
from pathlib import Path
from contextlib import nullcontext
from backend.app.services.artifact_cache import configured
from backend.app.services.model_cache import ModelCache, inference_gate, install as install_model_cache
from backend.app.services.restore_cache import bootstrap_keys

logger = logging.getLogger(__name__)

PROTECTED = re.compile(r"^/api/v1/regions/[^/]+/(predictions|forecast-dashboard|prediction-window)/?$")


class PredictionRuntime:
    """Artifact restore + model cache for the deployed API role.

    ``build_app`` installs ``self.cache`` as the process model cache, so every code path
    (predictions, model quality, warm-up) loads models through it. Nothing in the
    prediction service is monkey-patched any more, so the import order of routes and
    services does not matter.

    ``lock`` only guards artifact restoration (``ensure_file``). Predictions are not
    serialized by it: they share ``inference`` (see ``model_cache.InferenceGate``), which a
    quality report takes exclusively.
    """

    def __init__(self, error_class, loader, *, root="/app/models", client=None,
                 max_models=2, file_budget=900 * 1024 * 1024, dashboard_ttl=30):
        self.error_class = error_class
        self.root = Path(root).resolve()
        self.client = client
        self.lock = threading.RLock()
        self.inference = inference_gate
        self.max_models = max_models
        self.file_budget = file_budget
        self.dashboard_ttl = dashboard_ttl
        self.disk_cache = configured(self.root)
        self.cache = ModelCache(loader, resolver=self.ensure_file, hold=self.disk_hold,
                                max_entries=max_models, file_budget=file_budget)

    @property
    def models(self):
        """Loaded models keyed by (path, mtime_ns, size, model id): region cleanup evicts from here."""
        return self.cache.entries

    @property
    def dashboards(self):
        from backend.app.services.predictions import dashboard_cache
        return dashboard_cache.entries

    def disk_hold(self):
        return self.disk_cache.hold() if self.disk_cache else nullcontext()

    def _s3(self):
        if self.client is None:
            import boto3
            from botocore.config import Config
            self.client = boto3.client(
                "s3", endpoint_url=os.environ.get("S3_ENDPOINT_URL", "http://minio:9000"),
                aws_access_key_id=os.environ["MINIO_ROOT_USER"],
                aws_secret_access_key=os.environ["MINIO_ROOT_PASSWORD"],
                region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
                config=Config(connect_timeout=5, read_timeout=30, retries={"max_attempts": 2}),
            )
        return self.client

    def ensure_file(self, filename):
        original=Path(filename).absolute()
        if self.disk_cache and any(p.is_symlink() for p in (original,*original.parents)):
            raise self.error_class('model_artifact_path_invalid','Model cache cannot follow symlinks.',500)
        path = Path(filename).resolve()
        try:
            relative = path.relative_to(self.root)
        except ValueError:
            raise self.error_class("model_artifact_path_invalid", "Active model path is invalid.", 500)
        if not relative.parts:
            raise self.error_class("model_artifact_path_invalid", "Active model path is invalid.", 500)
        with self.lock:
            if self.disk_cache:
                try:
                    if path.is_file() and path.stat().st_size>0:
                        return self.disk_cache.ensure(relative.as_posix(),client=self._s3(),
                            bucket=os.environ['TRAFFIC_API_RUNTIME_BUCKET'])
                    from backend.app.services.region_cleanup import database_barrier
                    from backend.app.db.session import engine
                    with database_barrier(engine):
                        pins={k.removeprefix('models/') for k in bootstrap_keys()}
                        return self.disk_cache.ensure(relative.as_posix(),client=self._s3(),
                            bucket=os.environ['TRAFFIC_API_RUNTIME_BUCKET'],pinned=pins)
                except Exception as error:
                    logger.warning('Prediction artifact cache deferred: %s', type(error).__name__)
                    raise self.error_class('model_artifact_unavailable',
                        'The requested model is temporarily unavailable. Please try again shortly.',503) from None
            if path.is_file() and path.stat().st_size > 0:
                return path
            key = "models/" + relative.as_posix()
            temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
            try:
                from boto3.s3.transfer import TransferConfig
                bucket = os.environ["TRAFFIC_API_RUNTIME_BUCKET"]
                client = self._s3()
                head = client.head_object(Bucket=bucket, Key=key)
                if head["ContentLength"] <= 0:
                    raise ValueError("Empty object")
                path.parent.mkdir(parents=True, exist_ok=True)
                client.download_file(bucket, key, str(temporary), Config=TransferConfig(
                    max_concurrency=1, use_threads=False, io_chunksize=256 * 1024,
                ))
                if temporary.stat().st_size != head["ContentLength"]:
                    raise ValueError("Incomplete download")
                os.replace(temporary, path)
                logger.info("Prediction artifact restored: %s", key)
            except Exception as error:
                logger.error("Prediction artifact restore failed: %s (%s)", key, type(error).__name__)
                raise self.error_class(
                    "model_artifact_unavailable",
                    "The active model is temporarily unavailable. Please try again shortly.", 503,
                ) from None
            finally:
                temporary.unlink(missing_ok=True)
            return path

    def load_model(self, filename, model_id=""):
        return self.cache.load(filename, model_id=model_id)

    def try_exclusive(self):
        return self.inference.try_exclusive()

    def release_exclusive(self):
        self.inference.release_exclusive()


class PredictionGate:
    """Queue a bounded number of prediction requests before DB dependencies.

    Installed inside existing CORS middleware, so busy replies retain CORS.
    Health/login/OPTIONS requests bypass the gate; each pod remains responsive.
    ``concurrency`` requests run at once (PREDICTION_MAX_CONCURRENCY, default 2); the rest
    wait up to ``timeout`` seconds, and more than ``capacity`` in total are answered 503.
    """
    def __init__(self, app, *, capacity=9, timeout=60, concurrency=None):
        if concurrency is None:
            from backend.app.core.config import get_settings
            concurrency = get_settings().prediction_max_concurrency
        self.app = app
        self.capacity = max(capacity, concurrency)  # running plus waiting requests
        self.timeout = timeout
        self.count = 0
        self.semaphore = asyncio.Semaphore(max(1, concurrency))

    async def busy(self, scope, receive, send):
        from starlette.responses import JSONResponse
        response = JSONResponse({"error": {
            "code": "prediction_busy", "message": "Prediction service is busy. Please try again shortly.",
            "details": {},
        }}, status_code=503, headers={"Retry-After": "2"})
        await response(scope, receive, send)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in ("GET", "POST") or not PROTECTED.fullmatch(scope.get("path", "")):
            await self.app(scope, receive, send)
            return
        # No await between this check and increment: atomic on the event loop.
        if self.count >= self.capacity:
            await self.busy(scope, receive, send)
            return
        self.count += 1
        acquired = False
        try:
            try:
                await asyncio.wait_for(self.semaphore.acquire(), timeout=self.timeout)
                acquired = True
            except asyncio.TimeoutError:
                await self.busy(scope, receive, send)
                return
            await self.app(scope, receive, send)
        finally:
            if acquired:
                self.semaphore.release()
            self.count -= 1

def build_app():
    from backend.app.core.errors import ApplicationError
    from backend.app.services import predictions
    from backend.app.core.config import get_settings
    import joblib
    settings = get_settings()
    runtime = PredictionRuntime(ApplicationError, joblib.load, max_models=settings.model_cache_max_entries,
                                dashboard_ttl=settings.forecast_dashboard_cache_seconds)
    # One registration instead of patching predictions' functions: every caller of
    # predictions._load_model / the neural loaders now restores through this runtime.
    install_model_cache(runtime.cache)
    predictions.dashboard_cache.ttl = runtime.dashboard_ttl
    from backend.app.main import app
    from starlette.middleware import Middleware
    app.user_middleware.append(Middleware(PredictionGate))
    app.state.prediction_runtime = runtime
    app.state.training_execution_disabled = True
    app.state.neural_artifact_restore = True
    return app
