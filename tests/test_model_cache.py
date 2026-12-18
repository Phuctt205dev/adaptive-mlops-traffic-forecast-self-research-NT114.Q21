"""Process model cache and inference gate (17/12/2026).

Replaces a joblib.load per prediction call in plain uvicorn, the import-order dependent
monkey-patching in serving_runtime.build_app, and the global lock that serialized every
prediction.
"""
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import joblib

from backend.app.core.errors import ApplicationError
from backend.app.services import model_cache, predictions
from backend.app.services.model_cache import InferenceGate, ModelCache


class ModelCacheTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "model.pkl"
        joblib.dump({"weights": [1, 2, 3]}, self.path)
        self.addCleanup(model_cache.reset)

    def test_a_model_is_loaded_once_and_reloaded_when_the_file_changes(self):
        cache = ModelCache(max_entries=2)
        first = cache.load(self.path, model_id="a")
        self.assertIs(cache.load(self.path, model_id="a"), first)
        self.assertEqual(cache.loads, 1)
        joblib.dump({"weights": [4]}, self.path)
        os.utime(self.path, ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))
        self.assertEqual(cache.load(self.path, model_id="a"), {"weights": [4]})
        self.assertEqual(cache.loads, 2)
        self.assertEqual(len(cache.entries), 1)   # the stale entry of the same file is gone

    def test_another_model_version_of_the_same_file_is_a_separate_key(self):
        cache = ModelCache(max_entries=4)
        cache.load(self.path, model_id="a")
        cache.load(self.path, model_id="b")
        self.assertEqual(cache.loads, 2)

    def test_the_default_cache_keeps_every_active_region_model(self):
        # 18/12/2026: with a limit of 2, the 4 active regions evicted each other and every
        # dashboard reloaded a model of up to 202 MB, so pod memory climbed in steps. The
        # count must not be the binding limit; the byte budget is.
        from backend.app.core.config import Settings
        self.assertGreaterEqual(Settings.model_fields["model_cache_max_entries"].default, 4)
        cache = ModelCache(max_entries=model_cache._configured_max_entries())
        paths = []
        for name in ("a", "b", "c", "d"):
            path = Path(self.directory.name) / f"{name}.pkl"
            joblib.dump(name, path)
            paths.append(path)
        for _round in range(3):          # three users viewing all 4 regions in turn
            for path in paths:
                cache.load(path)
        self.assertEqual(cache.loads, 4)

    def test_least_recently_used_models_are_evicted(self):
        cache = ModelCache(max_entries=2)
        paths = []
        for name in ("a", "b", "c"):
            path = Path(self.directory.name) / f"{name}.pkl"
            joblib.dump(name, path)
            paths.append(path)
            cache.load(path)
        self.assertEqual([Path(key[0]).name for key in cache.entries], ["b.pkl", "c.pkl"])

    def test_concurrent_requests_for_a_cold_model_load_it_once(self):
        started = threading.Event()

        def slow(path):
            started.set()
            time.sleep(0.2)
            return joblib.load(path)

        cache = ModelCache(slow)
        results = []
        threads = [threading.Thread(target=lambda: results.append(cache.load(self.path))) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertEqual(cache.loads, 1)
        self.assertTrue(all(result is results[0] for result in results))

    def test_a_missing_file_is_reported(self):
        with self.assertRaises(model_cache.ArtifactMissing):
            ModelCache().load(Path(self.directory.name) / "absent.pkl")

    def test_prediction_service_uses_the_process_cache(self):
        version = SimpleNamespace(id=uuid.uuid4(), artifact_uri=str(self.path))
        with patch("joblib.load", wraps=joblib.load) as load:
            model_cache.install(ModelCache())
            first = predictions._load_model(version)
            self.assertIs(predictions._load_model(version), first)
        self.assertEqual(load.call_count, 1)

    def test_prediction_service_reports_a_missing_artifact(self):
        model_cache.install(ModelCache())
        with self.assertRaises(ApplicationError) as caught:
            predictions._load_model(SimpleNamespace(id=1, artifact_uri=str(self.path) + ".missing"))
        self.assertEqual(caught.exception.code, "model_artifact_not_found")

    def test_an_installed_cache_resolves_through_its_resolver(self):
        restored = []

        def resolver(path):
            restored.append(path)
            return Path(path)

        model_cache.install(ModelCache(resolver=resolver))
        predictions._load_model(SimpleNamespace(id=1, artifact_uri=str(self.path)))
        self.assertEqual(restored, [str(self.path)])


class ServingRuntimeWiringTests(unittest.TestCase):
    def test_build_app_registers_the_runtime_cache_instead_of_patching_functions(self):
        from backend.app.services import serving_runtime
        originals = {name: getattr(predictions, name) for name in (
            "_load_model", "get_forecast_dashboard", "predict_for_region", "get_prediction_window",
            "_predict_tree_lag", "_predict_value", "_load_keras_model_from_path", "_load_neural_preprocessors")}
        self.addCleanup(model_cache.reset)
        app = serving_runtime.build_app()

        def restore():
            app.user_middleware.pop()
            for name in ("prediction_runtime", "training_execution_disabled", "neural_artifact_restore"):
                delattr(app.state, name)

        self.addCleanup(restore)
        for name, function in originals.items():
            self.assertIs(getattr(predictions, name), function, name)
        self.assertIs(model_cache.get_cache(), app.state.prediction_runtime.cache)
        self.assertIs(app.state.prediction_runtime.inference, model_cache.inference_gate)


class InferenceGateTests(unittest.TestCase):
    def test_predictions_run_concurrently(self):
        gate = InferenceGate()
        inside = threading.Barrier(3, timeout=2)

        def predict():
            with gate.shared():
                inside.wait()   # all three are inside together, or this times out

        threads = [threading.Thread(target=predict) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(3)
        self.assertFalse(inside.broken)

    def test_a_quality_report_is_refused_while_predictions_run_and_blocks_new_ones(self):
        gate = InferenceGate()
        with gate.shared():
            self.assertFalse(gate.try_exclusive())
        self.assertTrue(gate.try_exclusive())
        entered = threading.Event()
        thread = threading.Thread(target=lambda: gate.shared().__enter__() or entered.set())
        thread.start()
        self.assertFalse(entered.wait(0.2))
        gate.release_exclusive()
        self.assertTrue(entered.wait(2))
        thread.join(2)

    def test_model_quality_uses_the_runtime_gate(self):
        from backend.app.services import model_quality
        runtime = SimpleNamespace(try_exclusive=lambda: False, release_exclusive=lambda: None)
        self.assertIsNone(model_quality._acquire_serving(runtime))
        released = []
        runtime = SimpleNamespace(try_exclusive=lambda: True, release_exclusive=lambda: released.append(1))
        model_quality._acquire_serving(runtime)()
        self.assertEqual(released, [1])


if __name__ == "__main__":
    unittest.main()
