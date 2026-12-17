"""Tree thread budget, seeds at training entry points and the tree-branch model ids."""
from contextlib import ExitStack
import os
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import pipeline
from src import time_series_cross_validation as cv
from src.model_variants import TREE_LAG_VARIANTS
from src.models import (
    AUTOREGRESSIVE_MODEL_NAMES,
    ORIGINAL_MODEL_NAMES,
    build_autoregressive_model,
    build_original_model,
)
from src.training_configuration import seed_global_generators
from tests.test_region_pipeline import make_raw_training_csv, train_constant
from tests.test_time_series_training import make_feature_data


class TreeThreadBudgetTests(unittest.TestCase):
    def test_every_tree_builder_uses_the_training_thread_budget(self):
        builders = [(build_original_model, name) for name in ORIGINAL_MODEL_NAMES]
        builders += [(build_autoregressive_model, name) for name in AUTOREGRESSIVE_MODEL_NAMES]
        for budget, expected in ((None, -1), ("1", 1), ("2", 2)):
            environment = {} if budget is None else {"TRAFFIC_LOCAL_CPU_THREADS": budget}
            with patch.dict(os.environ, environment, clear=False):
                if budget is None:
                    os.environ.pop("TRAFFIC_LOCAL_CPU_THREADS", None)
                for builder, name in builders:
                    with self.subTest(builder=builder.__name__, model=name, budget=budget):
                        model = builder(name, 7)
                        self.assertEqual(model.get_params()["n_jobs"], expected)
                        self.assertEqual(model.get_params()["random_state"], 7)

    def test_parallel_random_forest_fits_the_same_trees_as_single_thread(self):
        rng = np.random.default_rng(3)
        X = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
        y = X["a"] * 3 + rng.normal(size=120)
        tree_predictions = []
        forest_predictions = []
        for budget in ("1", "2"):
            with patch.dict(os.environ, {"TRAFFIC_LOCAL_CPU_THREADS": budget}):
                model = build_original_model("RandomForest", 42).set_params(n_estimators=20).fit(X, y)
            tree_predictions.append(np.stack([tree.predict(X.to_numpy()) for tree in model.estimators_]))
            forest_predictions.append(model.predict(X))
        # random_state fixes every tree whatever the thread count ...
        np.testing.assert_array_equal(tree_predictions[0], tree_predictions[1])
        # ... only the order of summing the trees differs (last-bit rounding).
        np.testing.assert_allclose(forest_predictions[0], forest_predictions[1], rtol=1e-12, atol=0)


class SeedTests(unittest.TestCase):
    def test_seed_global_generators_repeats_python_and_numpy_draws(self):
        draws = []
        for _ in range(2):
            self.assertEqual(seed_global_generators(np.int64(11)), 11)
            draws.append((random.random(), np.random.rand()))
        self.assertEqual(draws[0], draws[1])

    def test_tree_pipeline_seeds_before_training(self):
        order = []
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            data_path = os.path.join(directory, "synthetic.csv")
            make_raw_training_csv(data_path)
            stack.enter_context(patch.object(pipeline, "mlflow", pipeline._NullMLflow()))
            stack.enter_context(patch.object(pipeline, "seed_global_generators",
                                             side_effect=lambda seed: order.append(("seed", seed))))
            for name in ("train_random_forest", "train_xgboost", "train_lightgbm"):
                stack.enter_context(patch.object(pipeline, name, side_effect=lambda X, y, seed: (
                    order.append(("fit", seed)), train_constant(X, y, seed))[1]))
            stack.enter_context(patch.object(pipeline, "explain_saved_model", return_value={"status": "disabled"}))
            pipeline.run_pipeline("2025-01-01", "2025-01-03", data_path=data_path, data_audit_path="",
                                  artifact_root=directory, cv_splits=2, random_state=23)
        self.assertEqual(order[0], ("seed", 23))
        self.assertTrue(all(seed == 23 for _kind, seed in order))

    def test_cross_validation_entry_point_seeds_before_training(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(cv, "seed_global_generators", side_effect=RuntimeError("seeded")) as seed:
            with self.assertRaisesRegex(RuntimeError, "seeded"):
                cv.run_model_time_series_cross_validation(
                    "RandomForest", make_feature_data(), n_splits=2, random_state=31,
                    output_directory=directory, result_directory=directory)
        seed.assert_called_once_with(31)


class TreeBranchModelIdTests(unittest.TestCase):
    """The *_lag ids select the legacy weather + calendar trees (see run_pipeline)."""

    def test_lag_ids_train_only_the_selected_legacy_trees_without_traffic_history(self):
        fitted = []

        def trainer(name):
            def fit(X, y, seed):
                fitted.append((name, list(X.columns)))
                return train_constant(X, y, seed)
            return fit

        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            data_path = os.path.join(directory, "synthetic.csv")
            make_raw_training_csv(data_path)
            stack.enter_context(patch.object(pipeline, "mlflow", pipeline._NullMLflow()))
            for function, name in (("train_random_forest", "RandomForest"), ("train_xgboost", "XGBoost"),
                                   ("train_lightgbm", "LightGBM")):
                stack.enter_context(patch.object(pipeline, function, side_effect=trainer(name)))
            stack.enter_context(patch.object(pipeline, "explain_saved_model", return_value={"status": "disabled"}))
            info = pipeline.run_pipeline("2025-01-01", "2025-01-03", data_path=data_path, data_audit_path="",
                                         artifact_root=directory, cv_splits=2,
                                         selected_models=["xgboost_lag", "lstm"])
        self.assertEqual({name for name, _columns in fitted}, {"XGBoost"})
        self.assertEqual([row["model_family"] for row in info["model_comparison"]], ["legacy_sklearn"])
        for _name, columns in fitted:
            self.assertFalse([column for column in columns if "lag" in column or "rolling" in column])
            self.assertNotIn("traffic_volume", columns)
        self.assertEqual(TREE_LAG_VARIANTS, {"random_forest_lag": "RandomForest", "xgboost_lag": "XGBoost",
                                             "lightgbm_lag": "LightGBM"})


if __name__ == "__main__":
    unittest.main()
