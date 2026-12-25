"""LSTM and GRU that forecast a whole day at its 00:00, like the trees (E11).

They read the same inputs as the trees and are scored on the same hours, so their errors can be
compared. What is tested here: nothing of a scored day reaches the network that is scored on it,
the saved files give the forecasts that were scored, and SHAP explains that same calculation.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from scripts.cloud_training.verify_execution import verify
from src import day_ahead_network_training as training
from src import region_training_variants as variants
from src import time_series_cross_validation as cross_validation
from src.day_ahead_features import HOURS, DayAheadHistory, input_columns
from src.day_ahead_networks import DayAheadNetwork, day_values, learn_scales, level_column, ordinary_days, scaled_steps
from src.feature_selection import rank_training_features
from src.model_variants import DAY_AHEAD_NETWORKS, HOURLY_NETWORKS
from src.problem_profiles import BIKE_RENTALS, TRAFFIC
from src.training_progress import reporting
from tests.test_day_ahead_features import dataset

LEVEL = "traffic_volume_mean_168h_before_day"
FAST_SHAP = {"max_samples": 2, "background_samples": 2, "nsamples": 4}


class Echo:
    """Stands in for a network: answers with one number of each step, so forecasts can be checked by hand."""

    def __init__(self, position):
        self.position = position

    def __call__(self, steps, training=False):
        assert training is False
        return steps[..., self.position:self.position + 1]


def scales_of(days, inputs=None):
    inputs = inputs or input_columns()
    values, names = day_values(days, inputs)
    return learn_scales(values, names, days["traffic_volume"].to_numpy().reshape(-1, HOURS), inputs, LEVEL)


class DayValuesTests(unittest.TestCase):
    def setUp(self):
        self.days = DayAheadHistory.from_rows(dataset(days=40)).training_days()

    def test_a_day_becomes_24_steps_with_switches_for_the_hour_and_the_weekday(self):
        values, names = day_values(self.days, input_columns())
        self.assertEqual(values.shape, (26, HOURS, 24 + 7 + 2 + 2 + 11))
        self.assertEqual(list(dict.fromkeys(names)), input_columns())
        np.testing.assert_array_equal(values[3, :, :24], np.eye(24))
        weekday = pd.Timestamp("2026-01-18").dayofweek   # the fourth day: the first 14 are history
        np.testing.assert_array_equal(values[3, 5, 24:31], np.eye(7)[weekday])
        row = self.days.iloc[3 * HOURS + 5]
        self.assertEqual(values[3, 5, names.index(LEVEL)], row[LEVEL])
        self.assertEqual(values[3, 5, names.index("traffic_volume_lag_24h")], row["traffic_volume_lag_24h"])

    def test_january_and_december_are_neighbours(self):
        month = {m: day_values(self.days.iloc[:HOURS].assign(month=m), ["month"])[0][0, 0] for m in (1, 2, 7, 12)}
        self.assertAlmostEqual(np.linalg.norm(month[1] - month[12]), np.linalg.norm(month[1] - month[2]))
        self.assertGreater(np.linalg.norm(month[1] - month[7]), np.linalg.norm(month[1] - month[12]))

    def test_part_of_a_day_other_hours_and_holes_are_refused(self):
        inputs = input_columns()
        for rows in (self.days.iloc[:23], self.days.iloc[5:29], self.days.iloc[:0]):
            with self.subTest(len(rows)), self.assertRaisesRegex(ValueError, "whole days"):
                day_values(rows, inputs)
        holed = self.days.iloc[:HOURS].copy()
        holed.loc[holed.index[3], "traffic_volume_lag_24h"] = np.nan
        with self.assertRaisesRegex(ValueError, "holes"):
            day_values(holed, inputs)


class ScalesTests(unittest.TestCase):
    def setUp(self):
        self.days = DayAheadHistory.from_rows(dataset(days=40)).training_days()

    def test_the_scales_are_plain_numbers_learned_from_the_days_given(self):
        scales = scales_of(self.days)
        self.assertEqual(json.loads(json.dumps(scales)), scales)   # no class of ours is needed to read them
        values, names = day_values(self.days, input_columns())
        steps, _level = scaled_steps(values, scales)
        for position, name in enumerate(names):
            if name.startswith("traffic_volume"):
                self.assertAlmostEqual(steps[..., position].mean(), 0, places=6)
            else:
                np.testing.assert_allclose(steps[..., position], values[..., position], atol=1e-6)
        self.assertNotEqual(scales, scales_of(self.days.iloc[:-HOURS]))

    def test_an_hour_that_was_not_recorded_does_not_count_as_zero(self):
        holed = self.days.copy()
        holed.loc[holed.index[::5], "traffic_volume"] = np.nan
        self.assertAlmostEqual(scales_of(holed)["target_mean"], scales_of(self.days)["target_mean"], delta=.02)

    def test_a_place_twice_as_busy_gets_forecasts_twice_as_high(self):
        # The network learns the shape of a day; the level of the last week sets its size.
        scales = scales_of(self.days)
        past = [name for name in input_columns() if name.startswith("traffic_volume")]
        day = self.days.iloc[-HOURS:]
        busier = day.assign(**{name: 2 * day[name] for name in past})
        read = [scaled_steps(day_values(rows, input_columns())[0], scales)[0] for rows in (day, busier)]
        np.testing.assert_allclose(*read, atol=1e-6)            # it reads the same numbers, whatever the network is
        network = DayAheadNetwork(Echo(scales["names"].index("traffic_volume_same_hour_mean_7d")), scales)
        np.testing.assert_allclose(network.predict(busier[input_columns()]), 2 * network.predict(day[input_columns()]), rtol=1e-5)

    def test_a_number_beyond_the_learned_days_counts_as_the_nearest_learned_one(self):
        scales = scales_of(self.days)
        values, names = day_values(self.days, input_columns())
        learned = scaled_steps(values, scales)[0].reshape(-1, len(names))
        strange = self.days.iloc[-HOURS:].copy()
        strange["traffic_volume_lag_24h"], strange["traffic_volume_lag_168h"] = 0.0, 50 * strange[LEVEL]
        strange["month"], strange["is_holiday"] = 7, 1          # only January and February without a holiday were learned
        steps = scaled_steps(day_values(strange, input_columns())[0], scales)[0].reshape(-1, len(names))
        self.assertTrue(((steps >= learned.min(0) - 1e-5) & (steps <= learned.max(0) + 1e-5)).all())
        for name, edge in (("traffic_volume_lag_24h", np.min), ("traffic_volume_lag_168h", np.max)):
            position = names.index(name)
            np.testing.assert_allclose(steps[:, position], edge(learned[:, position]), rtol=1e-5)

    def test_a_closed_road_does_not_divide_by_zero(self):
        scales = scales_of(self.days)
        past = [name for name in input_columns() if name.startswith("traffic_volume")]
        closed = self.days.iloc[-HOURS:].assign(**{name: 0.0 for name in past})
        network = DayAheadNetwork(Echo(scales["names"].index("traffic_volume_lag_24h")), scales)
        self.assertTrue(np.isfinite(network.predict(closed[input_columns()])).all())


class ClosedRoadTests(unittest.TestCase):
    """Two weeks of zeros in the training days: a closure, or a dead sensor that wrote 0."""

    def left_out(self, frame):
        days = DayAheadHistory.from_rows(frame).training_days()
        kept = ordinary_days(days, days["traffic_volume"].to_numpy().reshape(-1, HOURS), LEVEL)
        return days["date_time"].dt.date.astype(str).to_numpy()[::HOURS][~kept].tolist()

    def closed(self, days=80):
        frame = dataset(days=days)
        frame.loc[pd.to_datetime(frame["date_time"]).between("2026-02-10", "2026-02-23 23:00"), "traffic_volume"] = 0
        return frame

    def test_only_the_first_days_after_it_teach_nothing(self):
        self.assertEqual(self.left_out(dataset(days=80)), [])
        self.assertEqual(self.left_out(self.closed()), ["2026-02-24", "2026-02-25", "2026-02-26"])

    def test_the_other_days_keep_their_size(self):
        spread = {}
        for label, frame in {"open": dataset(days=80), "closed": self.closed()}.items():
            days = DayAheadHistory.from_rows(frame).training_days()
            network = training.fit_network("GRU", days, days["traffic_volume"], input_columns(), level=LEVEL, epochs=1)
            spread[label] = network.scales["target_spread"]
        # The days that are left out would make it more than six times as large.
        self.assertLess(spread["closed"], 1.5 * spread["open"])

    def test_a_road_that_is_busy_on_sundays_only_is_ordinary(self):
        frame = dataset(days=80)
        frame.loc[pd.to_datetime(frame["date_time"]).dt.dayofweek != 6, "traffic_volume"] = 0
        self.assertEqual(self.left_out(frame), [])

    def test_a_dataset_of_zeros_can_still_be_trained(self):
        frame = dataset(days=30).assign(traffic_volume=0.0)
        self.assertEqual(self.left_out(frame), [])


class NetworkTests(unittest.TestCase):
    """With a real, barely trained GRU."""

    @classmethod
    def setUpClass(cls):
        cls.frame = dataset(days=60)
        cls.history = DayAheadHistory.from_rows(cls.frame)
        cls.days = cls.history.training_days()
        cls.network = training.fit_network("GRU", cls.days, cls.days["traffic_volume"], input_columns(), level=LEVEL, epochs=2)

    def test_the_same_seed_gives_the_same_network(self):
        again = training.fit_network("GRU", self.days, self.days["traffic_volume"], input_columns(), level=LEVEL, epochs=2)
        other = training.fit_network("GRU", self.days, self.days["traffic_volume"], input_columns(), level=LEVEL, epochs=2, random_state=7)
        rows = self.days[input_columns()]
        np.testing.assert_allclose(again.predict(rows), self.network.predict(rows), rtol=1e-6)
        self.assertGreater(np.abs(other.predict(rows) - self.network.predict(rows)).max(), .01)

    def test_a_day_does_not_depend_on_the_days_forecast_with_it(self):
        rows = self.days[input_columns()]
        together = self.network.predict(rows).reshape(-1, HOURS)
        alone = np.stack([self.network.predict(rows.iloc[start:start + HOURS]) for start in range(0, 5 * HOURS, HOURS)])
        np.testing.assert_allclose(together[:5], alone, rtol=1e-5)

    def test_nothing_recorded_from_midnight_on_reaches_a_forecast(self):
        day = pd.Timestamp("2026-02-10")
        reference = self.history.forecast(self.network, day, 3)["forecast"]
        changed = self.frame.copy()
        changed.loc[pd.to_datetime(changed["date_time"]) >= day, ["traffic_volume", "temperature"]] = [9999.0, 99.0]
        for frame in (changed, self.frame[pd.to_datetime(self.frame["date_time"]) < day]):
            pd.testing.assert_series_equal(DayAheadHistory.from_rows(frame).forecast(self.network, day, 3)["forecast"],
                                           reference, check_freq=False)

    def test_hours_without_a_record_teach_nothing(self):
        # Their place in the day is still read, but whatever stands there must not matter.
        holed = self.days["traffic_volume"].copy()
        holed[::7] = np.nan
        with patch("src.models.recurrent.build_day_network") as build:
            training.fit_network("GRU", self.days, holed, input_columns(), level=LEVEL, epochs=3, batch_days=8)
        fit = build.return_value.fit.call_args
        weights = fit.kwargs["sample_weight"].reshape(-1)
        np.testing.assert_array_equal(weights, np.where(np.arange(len(holed)) % 7 == 0, 0, 1))
        self.assertTrue(np.isfinite(fit.args[1]).all())
        self.assertEqual(build.call_args.kwargs["updates"], 3 * 6)   # 46 days in batches of 8
        whole_day_missing = self.days["traffic_volume"].copy()
        whole_day_missing[HOURS:2 * HOURS] = np.nan
        with patch("src.models.recurrent.build_day_network") as build:
            training.fit_network("GRU", self.days, whole_day_missing, input_columns(), level=LEVEL, epochs=3)
        self.assertEqual(len(build.return_value.fit.call_args.args[0]), 45)

    def test_shap_explains_the_forecast_that_is_served(self):
        inputs = input_columns()
        days = self.days.set_index("date_time", drop=False)
        hours = days.index[[5, 100, 700]]
        asked = training.AskedHours(days, hours, inputs)
        explained = np.asarray(training.explained_model(self.network)(asked[np.array([0, 1, 2])])).reshape(-1)
        served = pd.Series(self.network.predict(days[inputs]), index=days.index)[hours]
        np.testing.assert_allclose(explained, served, rtol=1e-4)
        # One number per input: the 24 switches of the hour and the asked hour are all "hour".
        from src.shap_reporting import input_totals
        values = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
        np.testing.assert_array_equal(input_totals(values, ["hour", "day", "day", "hour"]),
                                      [[values[0][:, [0, 3]].sum(), values[0][:, [1, 2]].sum()],
                                       [values[1][:, [0, 3]].sum(), values[1][:, [1, 2]].sum()]])

    def test_an_input_counts_once_in_the_ranking_however_many_numbers_it_became(self):
        # The switches of the hour push in both directions and cancel out: the hour did nothing to the forecast.
        pushes = np.zeros((2, HOURS, 5))
        pushes[..., :4], pushes[..., 4] = [5, -5, 5, -5], 1

        class Explainer:
            def __init__(self, *_arguments, **_options):
                pass

            def shap_values(self, batch, **_options):
                return pushes[:len(batch)]

        with patch("shap.GradientExplainer", Explainer):
            kept = rank_training_features(None, np.zeros_like(pushes), ["hour"] * 4 + ["traffic_volume_lag_24h"],
                                          sequence=True, by_input=True, shap_config=FAST_SHAP)
        self.assertEqual(kept, ["traffic_volume_lag_24h"])

    def test_every_forecasting_problem_has_a_level(self):
        for problem in (TRAFFIC, BIKE_RENTALS):
            self.assertEqual(level_column(problem), f"{problem.target_column}_mean_168h_before_day")


class TrainingCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        patcher = patch.object(cross_validation, "_load_mlflow", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def train(self, frame, start="2026-01-15", end="2026-02-15", *, model="GRU", family=DAY_AHEAD_NETWORKS, **config):
        path = self.root / "dataset.csv"
        frame.to_csv(path, index=False)
        result = variants.train_region_recurrent_candidate(
            [model.lower()], model, str(path), str(self.root), "region", "dataset", "run",
            {"train_start_date": start, "train_end_date": end, "cv_splits": 2, "neural_epochs": 1, "random_state": 5,
             "shap": FAST_SHAP, **config}, model_family=family)
        return result["candidates"][0]


class ScoredFits(TrainingCase):
    """What each network learns, without training one: fits are recorded and answer with last week's values."""

    def setUp(self):
        super().setUp()
        self.fits = []
        for name, stand_in in (("fit_network", self.fit), ("explain_saved_model", lambda *_a, **_k: {"status": "disabled"})):
            patcher = patch.object(training, name, side_effect=stand_in)
            patcher.start()
            self.addCleanup(patcher.stop)

    def train(self, frame, *window, model="LSTM", **config):
        return super().train(frame, *window, model=model, **config)

    def fit(self, _name, rows, target, inputs, **options):
        self.fits.append((rows.copy(), target.copy(), list(inputs), options))
        values, names = day_values(rows, inputs)
        scales = learn_scales(values, names, target.to_numpy().reshape(-1, HOURS), inputs, LEVEL)
        network = DayAheadNetwork(Echo(names.index("traffic_volume_lag_168h")), scales)
        network.model.save = lambda path: Path(path).write_bytes(b"echo")
        return network

    def test_no_scored_network_learns_from_the_day_it_is_scored_on(self):
        candidate = self.train(dataset(days=50), cv_splits=3)
        self.assertEqual(len(self.fits), 5)   # three folds, the scored fit, the served fit
        last = [rows.index[target.notna()][-1] for rows, target, _inputs, _options in self.fits]
        self.assertEqual(last[3], pd.Timestamp("2026-02-09 23:00"))   # the final test starts on 10 February at 08:00
        self.assertEqual(last[4], pd.Timestamp("2026-02-14 23:00"))   # all of it, after scoring
        self.assertTrue(all(rows.index[0] == pd.Timestamp("2026-01-15") for rows, *_rest in self.fits))
        self.assertEqual([options["purpose"] for *_rest, options in self.fits], ["cv_full"] * 3 + ["final"] * 2)
        report = json.loads(Path(candidate["source_report"]).read_text())
        for fold, end in zip(report["folds"], last):
            self.assertEqual(end, pd.Timestamp(fold["validation"]["start"]).normalize() - pd.Timedelta(hours=1))
        self.assertEqual(report["final_test"]["start"], "2026-02-10T08:00:00")
        self.assertEqual(candidate["final_fit"], {"window": "development_and_test", "rows": 744, "development_rows": 624})

    def test_the_gru_that_was_scored_is_the_one_that_serves(self):
        # E11 step 6: learning the last 15% as well helped the LSTM, for the GRU it was not shown.
        candidate = self.train(dataset(days=50), model="GRU")
        self.assertEqual([options["purpose"] for *_rest, options in self.fits], ["cv_full"] * 2 + ["final"])
        rows, target, *_rest = self.fits[-1]
        self.assertEqual(rows.index[target.notna()][-1], pd.Timestamp("2026-02-09 23:00"))
        self.assertEqual(candidate["final_fit"], {"window": "development", "rows": 624, "development_rows": 624})

    def test_it_is_scored_on_the_same_hours_as_the_trees(self):
        from src import pipeline
        from sklearn.ensemble import RandomForestRegressor
        frame = dataset(days=50).drop(index=[24 * 20 + 3, 24 * 33 + 5, 24 * 44 + 20])   # some hours were not recorded
        candidate = self.train(frame, start="2026-01-16", end="2026-02-17", cv_splits=3)
        neural = json.loads(Path(candidate["source_report"]).read_text())
        with patch.object(pipeline, "mlflow", pipeline._NullMLflow()), \
                patch.object(pipeline, "explain_saved_model", return_value={"status": "disabled"}), \
                patch.object(pipeline, "train_random_forest",
                             side_effect=lambda X, y, seed: RandomForestRegressor(n_estimators=2, max_depth=2, random_state=0).fit(X, y)):
            tree = pipeline.run_pipeline("2026-01-16", "2026-02-17", data_path=str(self.root / "dataset.csv"), data_audit_path="",
                                         artifact_root=str(self.root), cv_splits=3, selected_models=["random_forest_lag"])
        for key in ("final_test_start", "final_test_end", "development_start", "development_end"):
            self.assertEqual(pd.Timestamp(neural["split_policy"][key]), pd.Timestamp(tree["split_policy"][key]), key)
        self.assertEqual(candidate["final_fit"], tree["final_fit"])
        # Last week's values are the baseline the pipeline reports, so the hours are the same ones.
        predictions = pd.read_csv(neural["predictions_path"], parse_dates=["date_time"])
        self.assertAlmostEqual(np.abs(predictions.iloc[:, 1] - predictions.iloc[:, 2]).mean(), candidate["test_MAE"], places=3)

    def test_hours_after_the_window_change_nothing(self):
        frame = dataset(days=50)
        later = frame.copy()
        later.loc[pd.to_datetime(later["date_time"]) >= "2026-02-05", "traffic_volume"] = 1.0
        scores = [self.train(data, end="2026-02-05") for data in (frame, later)]
        self.assertEqual(scores[0]["test_MAE"], scores[1]["test_MAE"])
        self.assertEqual(scores[0]["validation_MAE"], scores[1]["validation_MAE"])
        half = len(self.fits) // 2
        for (_rows, first, *_a), (_rows2, second, *_b) in zip(self.fits[:half], self.fits[half:]):
            pd.testing.assert_series_equal(first, second)

    def test_it_is_scored_with_the_limits_of_the_served_forecasts(self):
        with patch.object(DayAheadNetwork, "predict", lambda _network, rows: np.full(len(rows), -50.0)):
            candidate = self.train(dataset(days=50))
        predictions = pd.read_csv(json.loads(Path(candidate["source_report"]).read_text())["predictions_path"])
        self.assertEqual(set(predictions.iloc[:, 2]), {0.0})

    def test_a_window_that_starts_inside_a_day_reads_the_day_and_learns_only_its_hours(self):
        self.train(dataset(days=50), start="2026-01-15 06:00", end="2026-02-15 06:00")
        rows, target, *_rest = self.fits[-1]
        self.assertEqual((rows.index[0], rows.index[-1]), (pd.Timestamp("2026-01-15"), pd.Timestamp("2026-02-15 23:00")))
        taught = target.index[target.notna()]
        self.assertEqual((taught[0], taught[-1]), (pd.Timestamp("2026-01-15 06:00"), pd.Timestamp("2026-02-15 05:00")))

    def test_too_little_data_and_unknown_families_are_explained(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            self.train(dataset(days=17), end="2026-01-18", cv_splits=5)
        with self.assertRaisesRegex(ValueError, "No training data"):
            self.train(dataset(days=14), start="2026-01-01", end="2026-01-15")
        with self.assertRaisesRegex(ValueError, "tree_day_ahead"):
            self.train(dataset(days=40), family="tree_day_ahead")

    def test_a_retrain_keeps_the_inputs_that_carry_the_forecast(self):
        kept = ["hour", "day_of_week", "traffic_volume_lag_24h", "traffic_volume_lag_168h", "is_holiday"]
        with patch.object(training, "rank_training_features", return_value=kept):
            candidate = self.train(dataset(days=50), feature_selection={"enabled": True, "mode": "refresh", "profiles": {}})
        selection = candidate["feature_selection_result"]
        self.assertEqual(selection["mode"], "reduced")   # the stand-in answers with last week's values either way
        expected = ["hour", "day", "is_weekend", "is_holiday", "traffic_volume_lag_24h", "traffic_volume_lag_168h", LEVEL]
        self.assertEqual(candidate["model_input_features"], expected)   # the level always stays: it sets the size
        self.assertEqual([options["purpose"] for *_rest, options in self.fits], ["cv_full", "cv_reduced"] * 2 + ["final"] * 2)
        self.assertEqual([inputs for _r, _t, inputs, _o in self.fits][-1], expected)
        # A choice made on data before the first fold can be used again without another ranking.
        self.fits.clear()
        profile = {**candidate["feature_profiles"]["lstm"], "selection_train_end": "2026-01-20"}
        again = self.train(dataset(days=50), feature_selection={"enabled": True, "mode": "reuse", "profiles": {"lstm": profile}})
        self.assertEqual(again["model_input_features"], expected)
        self.assertEqual([options["purpose"] for *_rest, options in self.fits], ["cv_reused"] * 2 + ["final"] * 2)
        self.assertEqual(again["feature_selection_result"]["selection_train_end"], "2026-01-20")

    def test_a_failed_ranking_keeps_every_input(self):
        with patch.object(training, "rank_training_features", side_effect=TimeoutError("too slow")):
            candidate = self.train(dataset(days=50), feature_selection={"enabled": True, "mode": "refresh", "profiles": {}})
        self.assertEqual(candidate["model_input_features"], input_columns())
        self.assertEqual([row["status"] for row in candidate["feature_selection_result"]["folds"]], ["full_fallback"] * 2)


class SavedNetworkTests(TrainingCase):
    def test_the_saved_files_are_checked_and_give_the_scored_forecasts(self):
        for model in ("LSTM", "GRU"):
            with self.subTest(model), reporting(lambda _event: None):   # as on Kaggle: also saves a day to check on the worker
                candidate = self.train(dataset(days=45), model=model)
            self.assertEqual(candidate["model_family"], DAY_AHEAD_NETWORKS)
            self.assertEqual(candidate["model_input_features"], input_columns())
            self.assertEqual(candidate["shap_report"]["status"], "completed")
            item = {key: candidate[key] for key in ("model_file", "compatibility_file", "preprocessor_file", "model_family")}
            verify([item])
        with np.load(item["compatibility_file"]) as saved:
            day = {name: saved[name] for name in saved.files}
        day["expected"] = day["expected"] + 1
        np.savez(item["compatibility_file"], **day)
        with self.assertRaises(AssertionError):
            verify([item])
        report = json.loads(Path(candidate["shap_report"]["source_report"]).read_text())
        self.assertEqual({row["feature"] for row in report["importance"]}, set(input_columns()))
        self.assertAlmostEqual(sum(row["share_percent"] for row in report["importance"]), 100)
        self.assertEqual((report["sequence_length"], report["aggregation"]), (HOURS, "mean_samples_abs_input_shap"))
        self.assertEqual(report["context"]["model_family"], DAY_AHEAD_NETWORKS)
        self.assertNotIn("time_importance", report)
        self.assertEqual(set(joblib.load(candidate["preprocessor_file"])),
                         {"inputs", "names", "level", "lowest_level", "mean", "spread", "smallest", "largest",
                          "target_mean", "target_spread"})

    def test_experiments_can_still_train_the_networks_before_e11(self):
        with patch.object(variants, "_train_variant", return_value={"model_family": HOURLY_NETWORKS}) as old, \
                patch.object(training, "train_day_ahead_network") as new:
            self.assertEqual(self.train(dataset(days=40), family=HOURLY_NETWORKS), {"model_family": HOURLY_NETWORKS})
        old.assert_called_once()
        new.assert_not_called()


if __name__ == "__main__":
    unittest.main()
