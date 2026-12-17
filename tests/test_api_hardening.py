"""API hardening of 17/12/2026: secrets, rate limits, internal tokens, storage, uploads, logging.

Nothing here touches the network, MinIO or a real database server.
"""
import asyncio
import io
import json
import logging
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.requests import Request

from backend.app.core import rate_limit
from backend.app.core.config import Settings
from backend.app.core.errors import ApplicationError, register_exception_handlers
from backend.app.core.internal_auth import internal_token_matches, require_internal_token
from backend.app.core.logging_config import JsonFormatter, RequestIdFilter, request_id_var
from backend.app.core.middleware import register_operational_middleware

STRONG = {
    "auth_secret_key": "x" * 48,
    "internal_training_token": "internal-" + "y" * 40,
    "bootstrap_admin_password": "a-long-admin-password-1",
    "aws_access_key_id": "traffic-minio",
    "aws_secret_access_key": "z" * 40,
    "airflow_admin_password": "airflow-" + "w" * 20,
}


def settings(**values):
    return Settings(_env_file=None, **values)


class ProductionSecretsTests(unittest.TestCase):
    def test_production_refuses_every_default_and_names_them(self):
        with self.assertRaises(ValidationError) as caught:
            settings(app_env="production")
        message = str(caught.exception)
        for name in ("AUTH_SECRET_KEY", "INTERNAL_TRAINING_TOKEN", "BOOTSTRAP_ADMIN_PASSWORD",
                     "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AIRFLOW_ADMIN_PASSWORD"):
            self.assertIn(name, message)

    def test_production_starts_with_strong_values(self):
        self.assertEqual(settings(app_env="production", **STRONG).insecure_settings(), [])

    def test_template_placeholders_and_short_auth_keys_are_refused(self):
        for change in ({"auth_secret_key": "replace-with-a-long-random-secret-0123456789"},
                       {"auth_secret_key": "short-but-random"},
                       {"internal_training_token": "replace-with-a-long-random-internal-token"}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                settings(app_env="production", **{**STRONG, **change})

    def test_an_empty_bootstrap_password_disables_bootstrap_and_is_allowed(self):
        self.assertEqual(settings(app_env="production", **{**STRONG, "bootstrap_admin_password": ""}).insecure_settings(), [])

    def test_development_only_warns(self):
        with self.assertLogs("backend.app.core.config", level="WARNING") as logs:
            value = settings(app_env="development")
        self.assertEqual(value.app_env, "development")
        self.assertIn("AUTH_SECRET_KEY", "\n".join(logs.output))

    def test_app_env_is_read_from_the_environment(self):
        with patch.dict("os.environ", {"APP_ENV": "production", **{k.upper(): v for k, v in STRONG.items()}}):
            self.assertEqual(Settings(_env_file=None).app_env, "production")


def request(peer, forwarded=None):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return Request({"type": "http", "client": (peer, 1234), "headers": headers, "method": "GET", "path": "/"})


class RateLimitTests(unittest.TestCase):
    def setUp(self):
        rate_limit.reset()
        self.addCleanup(rate_limit.reset)

    def test_limit_applies_per_key(self):
        for _ in range(3):
            rate_limit.check_rate_limit("login:a", 3, 60)
        with self.assertRaises(ApplicationError) as caught:
            rate_limit.check_rate_limit("login:a", 3, 60)
        self.assertEqual(caught.exception.status_code, 429)
        rate_limit.check_rate_limit("login:b", 3, 60)

    def test_keys_are_bounded_and_idle_buckets_are_swept(self):
        for number in range(50):
            rate_limit.check_rate_limit(f"login:{number}", 5, 60, max_keys=10)
        self.assertEqual(len(rate_limit._requests), 10)
        self.assertIn("login:49", rate_limit._requests)
        with patch.object(rate_limit.time, "monotonic", return_value=rate_limit.time.monotonic() + 3600):
            rate_limit.check_rate_limit("login:new", 5, 60, max_keys=10)
        self.assertEqual(list(rate_limit._requests), ["login:new"])

    def test_forwarded_for_is_used_only_behind_a_trusted_proxy(self):
        trusted = ["10.0.0.0/8", "127.0.0.0/8"]
        self.assertEqual(rate_limit.client_ip(request("10.0.0.5", "203.0.113.9"), trusted), "203.0.113.9")
        # A client that is not a proxy cannot pick its own key.
        self.assertEqual(rate_limit.client_ip(request("198.51.100.7", "203.0.113.9"), trusted), "198.51.100.7")
        # Read right to left, skipping trusted hops; a spoofed left-most entry is ignored.
        self.assertEqual(rate_limit.client_ip(request("127.0.0.1", "1.1.1.1, 203.0.113.9, 10.1.2.3"), trusted),
                         "203.0.113.9")
        self.assertEqual(rate_limit.client_ip(request("10.0.0.5", "not-an-ip"), trusted), "10.0.0.5")
        self.assertEqual(rate_limit.client_ip(request("10.0.0.5"), trusted), "10.0.0.5")

    def test_default_trusted_proxies_are_loopback_and_private_ranges(self):
        defaults = Settings(_env_file=None).trusted_proxies
        self.assertEqual(rate_limit.client_ip(request("192.168.1.10", "8.8.8.8"), defaults), "8.8.8.8")
        self.assertEqual(rate_limit.client_ip(request("8.8.4.4", "1.2.3.4"), defaults), "8.8.4.4")


class InternalTokenTests(unittest.TestCase):
    def test_comparison_is_constant_time_and_refuses_empty_values(self):
        with patch("hmac.compare_digest", wraps=__import__("hmac").compare_digest) as compare:
            self.assertTrue(internal_token_matches("secret-token", "secret-token"))
        compare.assert_called_once()
        self.assertFalse(internal_token_matches("secret-token", "other-token"))
        self.assertFalse(internal_token_matches(None, "secret-token"))
        self.assertFalse(internal_token_matches("", ""))
        self.assertTrue(internal_token_matches("tôken", "tôken"))

    def test_every_internal_router_uses_the_shared_dependency(self):
        from backend.app.api.routes import internal_drift
        from backend.app.services import worker_context
        self.assertIs(worker_context.require_internal_token, require_internal_token)
        dependencies = {dependency.call for route in internal_drift.router.routes
                        for dependency in route.dependant.dependencies}
        self.assertIn(require_internal_token, dependencies)

    def test_dependency_answers_403(self):
        app = FastAPI()
        register_exception_handlers(app)

        @app.get("/internal", dependencies=[Depends(require_internal_token)])
        def internal():
            return {"ok": True}

        with patch("backend.app.core.config.get_settings", return_value=SimpleNamespace(internal_training_token="t-1")):
            client = TestClient(app)
            self.assertEqual(client.get("/internal").status_code, 403)
            self.assertEqual(client.get("/internal", headers={"X-Internal-Token": "t-2"}).status_code, 403)
            self.assertEqual(client.get("/internal", headers={"X-Internal-Token": "t-1"}).status_code, 200)


class StorageClientTests(unittest.TestCase):
    def test_s3_client_has_timeouts_and_standard_retries(self):
        from backend.app.services import storage
        config = storage.client_config(Settings(_env_file=None, s3_connect_timeout_seconds=2, s3_read_timeout_seconds=9,
                                                s3_max_attempts=4))
        self.assertEqual(config.connect_timeout, 2)
        self.assertEqual(config.read_timeout, 9)
        self.assertEqual(config.retries, {"max_attempts": 4, "mode": "standard"})
        storage.get_s3_client.cache_clear()
        self.addCleanup(storage.get_s3_client.cache_clear)
        with patch.object(storage.boto3, "client") as client:
            storage.get_s3_client()
        self.assertEqual(client.call_args.kwargs["config"].retries["mode"], "standard")


class UploadLimitTests(unittest.TestCase):
    def read(self, body, limit, content_length=None):
        from backend.app.api.routes.datasets import read_upload_limited
        upload = Mock()
        stream = io.BytesIO(body)
        reads = []

        async def read(size=-1):
            reads.append(size)
            return stream.read(size)

        upload.read = read
        headers = {"content-length": str(content_length)} if content_length is not None else {}
        req = SimpleNamespace(headers=headers)
        return asyncio.run(read_upload_limited(req, upload, limit)), reads

    def test_a_file_within_the_limit_is_returned_whole(self):
        body = b"x" * (3 * 1024 * 1024 + 5)
        content, reads = self.read(body, 10 * 1024 * 1024)
        self.assertEqual(content, body)
        self.assertTrue(all(size == 1024 * 1024 for size in reads))

    def test_reading_stops_at_the_first_chunk_over_the_limit(self):
        with self.assertRaises(ApplicationError) as caught:
            self.read(b"x" * (50 * 1024 * 1024), 2 * 1024 * 1024)
        self.assertEqual(caught.exception.status_code, 413)
        self.assertEqual(caught.exception.code, "dataset_too_large")

    def test_a_declared_length_over_the_limit_is_refused_before_reading(self):
        with self.assertRaises(ApplicationError) as caught:
            self.read(b"", 1024 * 1024, content_length=5 * 1024 * 1024)
        self.assertEqual(caught.exception.status_code, 413)


class LoggingAndErrorTests(unittest.TestCase):
    def test_json_lines_carry_the_request_id(self):
        record = logging.LogRecord("traffic", logging.INFO, __file__, 1, "hello %s", ("world",), None)
        token = request_id_var.set("abc123")
        try:
            RequestIdFilter().filter(record)
        finally:
            request_id_var.reset(token)
        document = json.loads(JsonFormatter().format(record))
        self.assertEqual(document["message"], "hello world")
        self.assertEqual(document["request_id"], "abc123")
        self.assertEqual(document["level"], "INFO")

    def app(self):
        app = FastAPI()
        register_operational_middleware(app)
        register_exception_handlers(app)

        @app.get("/boom")
        def boom():
            raise RuntimeError("database password=hunter2 leaked in a message")

        @app.get("/ok")
        def ok():
            return {"ok": True}

        return app

    def test_unexpected_errors_are_logged_and_answered_without_internals(self):
        client = TestClient(self.app(), raise_server_exceptions=False)
        with self.assertLogs("traffic_api.errors", level="ERROR") as logs:
            response = client.get("/boom", headers={"X-Request-ID": "req-42"})
        self.assertEqual(response.status_code, 500)
        body = response.json()
        self.assertEqual(body["error"]["code"], "internal_error")
        self.assertEqual(body["error"]["details"], {"request_id": "req-42"})
        self.assertNotIn("hunter2", response.text)
        self.assertIn("hunter2", "\n".join(logs.output))   # the full error stays in the logs

    def test_every_response_has_a_request_id(self):
        client = TestClient(self.app())
        self.assertEqual(client.get("/ok", headers={"X-Request-ID": "given-1"}).headers["X-Request-ID"], "given-1")
        generated = client.get("/ok", headers={"X-Request-ID": "bad id with spaces"}).headers["X-Request-ID"]
        self.assertRegex(generated, r"^[0-9a-f]{32}$")


class LegacyEndpointTests(unittest.TestCase):
    def test_the_anonymous_predict_endpoint_is_gone(self):
        from backend.app.main import app
        client = TestClient(app)   # no startup event: nothing touches the database
        self.assertEqual(client.post("/predict", json={"date_time": "2026-01-01T00:00"}).status_code, 404)
        for path in ("/model-info", "/health"):
            self.assertEqual(client.get(path).status_code, 404)
        self.assertEqual(client.get("/").status_code, 200)

    def test_the_static_page_no_longer_calls_it(self):
        from pathlib import Path
        page = (Path(__file__).resolve().parents[1] / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('fetch(', page)


class InternalTrainingDeduplicationTests(unittest.TestCase):
    def test_retired_routes_reuse_the_worker_helpers(self):
        try:
            from backend.app.api.routes import internal_training
        except ImportError as error:   # src.pipeline needs the training extras
            self.skipTest(f"training dependencies unavailable: {error}")
        from backend.app.services import worker_context
        for name in ("_get_training_context", "_read_branch_result", "_write_branch_result",
                     "_branch_xcom_response", "_comparison_entries", "_ensure_dataset_downloaded"):
            self.assertIs(getattr(internal_training, name), getattr(worker_context, name), name)

    def test_finalize_uses_the_helpers_of_the_given_module(self):
        from backend.app.services import worker_context
        run = SimpleNamespace(id=uuid.uuid4(), region_id=uuid.uuid4(), dataset_id=uuid.uuid4(),
                              configuration_json={"selected_models": ["random_forest_lag"]})
        candidate = {"best_model_name": "RandomForest", "model_family": "legacy_sklearn", "validation_MAE": 3.0,
                     "validation_MAE_std": 0.1}
        registered = SimpleNamespace(id=uuid.uuid4(), version="model_v1", variant="RandomForest",
                                     status=SimpleNamespace(value="candidate"))
        completed = SimpleNamespace(id=run.id, status=SimpleNamespace(value="completed"))
        context = SimpleNamespace(
            _get_training_context=lambda db, run_id: (run, None, None),
            _read_branch_result=lambda r, branch: {"candidates": [dict(candidate)]},
            _read_optional_branch_result=lambda r, branch: {},
            _comparison_entries=lambda item: [{"model_name": item["best_model_name"],
                                               "model_family": item["model_family"]}],
            register_training_result=Mock(return_value=(completed, registered)),
            mark_training_run_failed=Mock(),
        )
        result = worker_context.finalize_training_run(run.id, Mock(), context=context)
        self.assertEqual(result["best_model_name"], "RandomForest")
        context.register_training_result.assert_called_once()
        context.mark_training_run_failed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
