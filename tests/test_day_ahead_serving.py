"""The website serves the day-ahead models: Dashboard, Prediction, Model Quality, Activate (E10, 24/12/2026).

The dataset of a region may already hold the hours that are being forecast (synthetic data
runs into the future, real data is replayed). A forecast must not use them: today is
forecast from its 00:00, and later days from today's 00:00. The three pages must also show
the same forecast for the same hour. tests/test_day_ahead_network_serving.py runs all of this
again with an LSTM and a GRU (E12).
"""
from datetime import UTC, datetime
from io import BytesIO
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.app.core.errors import ApplicationError
from backend.app.db.models import (
    Base, Dataset, DatasetStatus, ModelVersion, ModelVersionStatus, Prediction, Region, TrainingRun,
    TrainingRunStatus, User, UserRole,
)
from backend.app.schemas.model_quality import ModelQualityReport
from backend.app.schemas.prediction import ForecastDashboardResponse, PredictionCreate, PredictionWindowResponse
from backend.app.services import dataset_frames, model_quality, model_registry, predictions
from src.day_ahead_features import DayAheadHistory
from src.model_variants import DAY_AHEAD_TREES, WEATHER_CALENDAR_TREES
from src.problem_profiles import TRAFFIC
from tests.test_day_ahead_features import SameHourYesterday, dataset

TODAY = pd.Timestamp("2026-02-10")
NOW = TODAY + pd.Timedelta(hours=17)
FRAME = dataset(days=100)   # 2026-01-01 to 2026-04-10
REGION_HOUR = predictions._region_hour


class HourPlusYesterday(SameHourYesterday):
    """Depends on the hour and on the day before, so a wrong hour or a wrong day shows."""
    feature_names_in_ = np.array(["hour", "traffic_volume_lag_24h", "traffic_volume_1h_before_day"])

    def predict(self, rows):
        return (rows["hour"] + 0.9 * rows["traffic_volume_lag_24h"] + 0.1 * rows["traffic_volume_1h_before_day"]).to_numpy()


class ServingCase(unittest.TestCase):
    """One region whose active model is a day-ahead model trained up to 2026-02-01."""

    family = DAY_AHEAD_TREES
    variant = "RandomForest"
    tolerance = 1e-12

    def save_model(self, directory):
        """Write the files of the active model; returns the model, its path and what its run records about it."""
        joblib.dump(HourPlusYesterday(), f"{directory}/model.pkl")
        return HourPlusYesterday(), f"{directory}/model.pkl", {}

    def setUp(self):
        for cache in (dataset_frames.cache_clear, predictions._day_ahead_history_cached.cache_clear,
                      predictions.dashboard_cache.clear, model_quality._reports.clear):
            cache()
            self.addCleanup(cache)
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        self.db = Session(engine)
        self.addCleanup(engine.dispose)
        self.addCleanup(self.db.close)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.forecaster, artifact, self.recorded = self.save_model(directory.name)

        self.user = User(email="user@example.com", password_hash="hash", role=UserRole.USER)
        self.region = Region(name="Region A", latitude="10.000000", longitude="106.000000", timezone="Asia/Ho_Chi_Minh")
        self.db.add_all([self.user, self.region])
        self.db.flush()
        self.dataset = Dataset(region_id=self.region.id, contract_version=TRAFFIC.contract_version,
                               original_filename="traffic.csv", storage_uri="s3://traffic-datasets/traffic.csv",
                               sha256="a" * 64, row_count=len(FRAME), status=DatasetStatus.VALID,
                               uploaded_by=self.user.id)
        self.db.add(self.dataset)
        self.db.flush()
        self.training = TrainingRun(region_id=self.region.id, dataset_id=self.dataset.id,
                                    status=TrainingRunStatus.COMPLETED, split_policy="time_series_cv_70_15_15",
                                    requested_by=self.user.id,
                                    configuration_json=self.configuration())
        self.db.add(self.training)
        self.db.flush()
        self.model = ModelVersion(region_id=self.region.id, training_run_id=self.training.id, variant=self.variant,
                                  version="model_v1", mlflow_run_id="run-1", mlflow_model_uri="runs:/run-1/model",
                                  artifact_uri=artifact, cv_mean_mae=1.0, cv_std_mae=0.1, final_test_mae=1.2,
                                  status=ModelVersionStatus.ACTIVE)
        self.db.add(self.model)
        self.db.flush()
        self.region.active_model_version_id = self.model.id
        self.db.commit()
        self.serve(FRAME)
        self.at(NOW)

    def configuration(self, family=None, train_end="2026-02-01"):
        return {"train_start_date": "2026-01-15", "train_end_date": train_end, "model_family": family or self.family,
                **self.recorded}

    def serve(self, frame, sha256=None):
        """Put a CSV behind the region's dataset."""
        if sha256:
            self.dataset.sha256 = sha256
            self.db.commit()
        content = frame.to_csv(index=False).encode("utf-8")
        client = SimpleNamespace(get_object=lambda Bucket, Key: {"Body": BytesIO(content)})
        patcher = patch("backend.app.services.dataset_frames.get_s3_client", return_value=client)
        patcher.start()
        self.addCleanup(patcher.stop)

    def at(self, now):
        patcher = patch.object(predictions, "_region_hour", return_value=pd.Timestamp(now))
        patcher.start()
        self.addCleanup(patcher.stop)

    def expected(self, origin, days=1):
        return DayAheadHistory.from_rows(FRAME).forecast(self.forecaster, origin, days)["forecast"]

    def predict(self, when):
        payload = PredictionCreate(forecast_for=pd.Timestamp(when).to_pydatetime().replace(tzinfo=UTC))
        return predictions.predict_for_region(self.db, self.region.id, payload, self.user)[0]

    def replayed(self, day, days):
        """Every day forecast from the data recorded before it."""
        return pd.concat([self.expected(when) for when in pd.date_range(day, periods=days)])

    def points(self):
        dashboard = predictions.get_forecast_dashboard(self.db, self.region.id)
        ForecastDashboardResponse.model_validate(dashboard)
        return dashboard, {point["forecast_for"]: point["prediction"]
                           for day in dashboard["daily_7d"] for point in day["points"]}

    def assert_same(self, actual, expected):
        """The same forecasts: exactly for a tree; a network rounds a little differently in batches of other sizes."""
        if isinstance(actual, dict):
            self.assertEqual(list(actual), [when.to_pydatetime() for when in expected.index])
            actual = list(actual.values())
        np.testing.assert_allclose(actual, expected, rtol=self.tolerance)

    def quality(self, start, hours):
        report = model_quality._build_report(self.region, self.model, self.training, self.dataset, FRAME,
                                             "reference", start, hours)
        ModelQualityReport.model_validate(report)
        return report


class DashboardTests(ServingCase):

    def test_the_week_is_forecast_from_midnight_today(self):
        dashboard, week = self.points()
        expected = self.expected(TODAY, days=7)
        self.assert_same(week, expected)
        self.assertEqual([day["date"] for day in dashboard["daily_7d"]],
                         [when.to_pydatetime() for when in pd.date_range(TODAY, periods=7)])
        hours = [point["forecast_for"] for point in dashboard["hourly_24h"]]
        self.assertEqual(hours, [when.to_pydatetime() for when in pd.date_range(NOW, periods=24, freq="h")])
        self.assertTrue(all(point["prediction"] == week[point["forecast_for"]] for point in dashboard["hourly_24h"]))

    def test_what_the_dataset_holds_from_today_on_is_not_used(self):
        _dashboard, week = self.points()
        changed = FRAME.copy()
        later = pd.to_datetime(changed["date_time"]) >= TODAY
        changed.loc[later, ["traffic_volume", "temperature"]] = [9999.0, 99.0]
        self.serve(changed.drop(index=changed.index[later][5:9]), sha256="b" * 64)   # and four hours are missing
        self.assertEqual(self.points()[1], week)

    def test_what_was_not_recorded_yesterday_is_not_filled_with_what_came_after(self):
        times = pd.to_datetime(FRAME["date_time"])
        gap = (times >= TODAY - pd.Timedelta(hours=6)) & (times < TODAY)
        self.serve(FRAME[~gap], sha256="b" * 64)
        week = self.points()[1]
        self.assertNotEqual(week, {when.to_pydatetime(): value for when, value in self.expected(TODAY, days=7).items()})
        later = FRAME[~gap].copy()
        later.loc[pd.to_datetime(later["date_time"]) >= TODAY, "traffic_volume"] = 9999.0
        self.serve(later, sha256="c" * 64)
        self.assertEqual(self.points()[1], week)

    def test_data_that_ended_is_replayed_from_the_end_of_training_like_the_other_pages(self):
        self.at("2026-12-24 09:00")
        dashboard, week = self.points()
        start = pd.Timestamp("2026-02-01")
        self.assert_same(week, self.replayed(start, 7))
        self.assertEqual(dashboard["hourly_24h"][0]["forecast_for"], start.to_pydatetime())
        for hours in (8, 24 + 8, 6 * 24 + 23):
            when = start + pd.Timedelta(hours=hours)
            self.assert_same(self.predict(when).prediction, week[when.to_pydatetime()])
        report = self.quality("2026-02-01 00:00:00", 168)
        self.assert_same([point["prediction"] for point in report["points"]], list(week.values()))

    def test_only_hours_the_dataset_covers_are_shown(self):
        for now, hours_today, days in (("2026-04-08 09:00", 24, 3), ("2026-04-10 20:00", 4, 1)):
            with self.subTest(now):
                self.at(now)
                predictions.dashboard_cache.clear()
                dashboard, week = self.points()
                self.assertEqual(len(dashboard["hourly_24h"]), hours_today)
                self.assertEqual([len(day["points"]) for day in dashboard["daily_7d"]], [24] * days)
                self.assertEqual(max(week), datetime(2026, 4, 10, 23))
                self.assert_same(self.predict(max(week)).prediction, week[max(week)])
        # The same when the data has ended three days after training, in the middle of a day.
        self.training.configuration_json = self.configuration(train_end="2026-04-08")
        self.serve(FRAME[pd.to_datetime(FRAME["date_time"]) < "2026-04-10 15:00"], sha256="b" * 64)
        self.at("2026-12-24 09:00")
        dashboard, week = self.points()
        self.assertEqual([len(day["points"]) for day in dashboard["daily_7d"]], [24, 24, 15])
        expected = self.replayed("2026-04-08", 3)
        self.assert_same(week, expected[:"2026-04-10 14:00"])

    def test_a_dataset_recorded_at_half_past_is_forecast_by_whole_hours(self):
        times = pd.to_datetime(FRAME["date_time"]) + pd.Timedelta(minutes=30)
        self.serve(FRAME.assign(date_time=times.dt.strftime("%Y-%m-%d %H:%M:%S")), sha256="b" * 64)
        for now, start in ((NOW, TODAY), ("2026-12-24 09:00", pd.Timestamp("2026-02-01"))):
            with self.subTest(str(now)):
                self.at(now)
                predictions.dashboard_cache.clear()
                dashboard, week = self.points()
                self.assertEqual(len(dashboard["hourly_24h"]), 24)
                self.assertEqual(list(week), [when.to_pydatetime() for when in pd.date_range(start, periods=168, freq="h")])

    def test_too_little_history_is_explained(self):
        self.training.configuration_json = self.configuration(train_end="2026-01-05")
        self.db.commit()
        self.at("2026-01-08 09:00")
        with self.assertRaises(ApplicationError) as caught:
            predictions.get_forecast_dashboard(self.db, self.region.id)
        self.assertEqual((caught.exception.code, caught.exception.status_code), ("prediction_history_insufficient", 409))
        self.assertIn("14 days before it", caught.exception.message)


class PredictionPageTests(ServingCase):
    def test_today_is_forecast_from_its_midnight_and_keeps_its_inputs(self):
        prediction = self.predict(TODAY + pd.Timedelta(hours=8))
        self.assert_same(prediction.prediction, self.expected(TODAY)[TODAY + pd.Timedelta(hours=8)])
        snapshot = self.db.query(Prediction).one().feature_snapshot_json
        self.assertEqual(snapshot["forecast_origin"], "2026-02-10T00:00:00")
        self.assertEqual(snapshot["days_ahead"], 0)
        read = list(self.forecaster.feature_names_in_)
        self.assertEqual(snapshot["model_features"], read)
        history = DayAheadHistory.from_rows(FRAME).inputs([TODAY]).loc[TODAY + pd.Timedelta(hours=8)]
        self.assertEqual({name: snapshot[name] for name in read}, history[read].to_dict())
        self.assertEqual(snapshot["feature_source"], f"day_ahead_dataset:{self.dataset.id}")
        self.assertEqual(snapshot["production_window"], {"start": "2026-02-01T00:00:00", "end": "2026-04-10T23:00:00"})

    def test_later_days_are_forecast_from_midnight_today_like_the_dashboard(self):
        when = TODAY + pd.Timedelta(days=3, hours=7)
        prediction = self.predict(when)
        self.assertEqual(prediction.feature_snapshot_json["forecast_origin"], "2026-02-10T00:00:00")
        self.assertEqual(prediction.feature_snapshot_json["days_ahead"], 3)
        self.assert_same(prediction.prediction, self.points()[1][when.to_pydatetime()])

    def test_a_model_trained_past_today_forecasts_from_the_first_day_after_its_training(self):
        # Synthetic data runs into the future, so a window can be trained that has not happened yet.
        self.training.configuration_json = self.configuration(train_end="2026-03-01")
        self.db.commit()
        self.assertEqual(NOW, pd.Timestamp("2026-02-10 17:00"))
        first, when = pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-05 08:00")
        prediction, week = self.predict(when), self.points()[1]
        self.assertEqual(prediction.feature_snapshot_json["forecast_origin"], "2026-03-01T00:00:00")
        self.assertEqual(prediction.feature_snapshot_json["days_ahead"], 4)
        self.assert_same(week, self.expected(first, days=7))
        self.assert_same(prediction.prediction, week[when.to_pydatetime()])
        window = predictions.get_prediction_window(self.db, self.region.id)
        self.assertEqual(window["forecast_end_at"], datetime(2026, 3, 31, 23))
        self.predict(window["forecast_end_at"])
        with self.assertRaises(ApplicationError) as caught:
            self.predict("2026-04-01 00:00")
        self.assertEqual(caught.exception.code, "prediction_too_far_ahead")

    def test_a_request_inside_an_hour_gets_the_forecast_of_that_hour(self):
        prediction = self.predict(TODAY + pd.Timedelta(hours=8, minutes=30))
        self.assert_same(prediction.prediction, self.expected(TODAY)[TODAY + pd.Timedelta(hours=8)])
        self.assertEqual(prediction.feature_snapshot_json["date_time"], "2026-02-10T08:00:00")
        self.assertEqual(prediction.feature_snapshot_json["hour"], 8)

    def test_a_dataset_is_read_once_and_again_when_its_content_changes(self):
        when = TODAY + pd.Timedelta(hours=8)
        first = self.predict(when).prediction
        doubled = FRAME.assign(traffic_volume=2 * FRAME["traffic_volume"])
        self.serve(doubled)   # same digest: the history in memory is used
        self.assertEqual(self.predict(when).prediction, first)
        self.serve(doubled, sha256="b" * 64)
        self.assertGreater(self.predict(when).prediction, 1.5 * first)
        self.assert_same(self.predict(when).prediction,
                         DayAheadHistory.from_rows(doubled).forecast(self.forecaster, TODAY)["forecast"][when])

    def test_a_day_that_passed_is_forecast_from_its_own_midnight(self):
        when = pd.Timestamp("2026-02-05 13:00")
        prediction = self.predict(when)
        self.assertEqual(prediction.feature_snapshot_json["forecast_origin"], "2026-02-05T00:00:00")
        self.assert_same(prediction.prediction, self.expected("2026-02-05")[when])

    def test_an_hour_missing_from_the_dataset_is_forecast_all_the_same(self):
        when = TODAY + pd.Timedelta(hours=8)
        self.serve(FRAME[pd.to_datetime(FRAME["date_time"]) != when], sha256="c" * 64)
        self.assert_same(self.predict(when).prediction, self.expected(TODAY)[when])

    def test_thirty_days_ahead_is_the_limit(self):
        last = TODAY + pd.Timedelta(days=30, hours=23)
        self.assertEqual(self.predict(last).feature_snapshot_json["days_ahead"], 30)
        with self.assertRaises(ApplicationError) as caught:
            self.predict(last + pd.Timedelta(hours=1))
        self.assertEqual((caught.exception.code, caught.exception.status_code), ("prediction_too_far_ahead", 422))
        self.assertIn("before 2026-03-13", caught.exception.message)
        window = predictions.get_prediction_window(self.db, self.region.id)
        self.assertEqual(window["forecast_end_at"], last.to_pydatetime())
        self.assertEqual(window["production_end_at"], datetime(2026, 4, 10, 23))
        PredictionWindowResponse.model_validate(window)

    def test_the_limit_never_passes_the_end_of_the_dataset(self):
        self.at("2026-03-30 09:00")
        window = predictions.get_prediction_window(self.db, self.region.id)
        self.assertEqual(window["forecast_end_at"], datetime(2026, 4, 10, 23))
        with self.assertRaises(ApplicationError) as caught:
            self.predict("2026-04-11 00:00")
        self.assertEqual(caught.exception.code, "prediction_outside_production_window")

    def test_data_that_ended_can_be_replayed_to_its_last_hour(self):
        self.at("2026-12-24 09:00")
        when = pd.Timestamp("2026-04-10 23:00")
        prediction = self.predict(when)
        self.assertEqual(prediction.feature_snapshot_json["forecast_origin"], "2026-04-10T00:00:00")
        self.assertEqual(prediction.feature_snapshot_json["days_ahead"], 0)
        self.assert_same(prediction.prediction, self.expected("2026-04-10")[when])
        window = predictions.get_prediction_window(self.db, self.region.id)
        self.assertEqual(window["forecast_end_at"], window["production_end_at"])

    def test_older_models_keep_the_whole_window(self):
        self.training.configuration_json = self.configuration(WEATHER_CALENDAR_TREES)
        self.db.commit()
        window = predictions.get_prediction_window(self.db, self.region.id)
        self.assertEqual(window["forecast_end_at"], window["production_end_at"])

    def test_the_clock_is_the_region_clock(self):
        for timezone in ("Asia/Ho_Chi_Minh", "America/Chicago", "not/a-zone", None):
            zone = timezone if timezone and "/" in timezone and not timezone.startswith("not") else "UTC"
            before = pd.Timestamp.now(zone).tz_localize(None).floor("h")
            hour = REGION_HOUR(SimpleNamespace(timezone=timezone))
            after = pd.Timestamp.now(zone).tz_localize(None).floor("h")
            with self.subTest(timezone):
                self.assertTrue(before <= hour <= after)


class ModelQualityTests(ServingCase):
    def test_every_day_is_scored_as_forecast_at_its_own_midnight(self):
        report = self.quality("2026-02-03 06:00:00", 60)
        self.assertEqual(report["evaluation_policy"], "post_training_day_ahead_replay")
        self.assertTrue(any("00:00" in warning for warning in report["warnings"]))
        times = pd.date_range("2026-02-03 06:00", periods=60, freq="h")
        expected = self.replayed("2026-02-03", 3)[times]
        self.assert_same([point["prediction"] for point in report["points"]], expected)
        actual = pd.Series(FRAME["traffic_volume"].to_numpy(), index=pd.to_datetime(FRAME["date_time"]))[times]
        np.testing.assert_allclose(report["metrics"]["mae"], (expected - actual).abs().mean(), rtol=1e-4)

    def test_the_drift_check_scores_the_same_forecasts(self):
        self.region.timezone = "UTC"
        self.db.commit()
        weeks = ["2026-02-02", "2026-02-20"]
        errors = model_quality.window_errors(self.db, self.region.id, weeks, hours=168,
                                             expected_model_id=self.model.id)
        actual = pd.Series(FRAME["traffic_volume"].to_numpy(), index=pd.to_datetime(FRAME["date_time"]))
        for start, measured in zip(weeks, errors):
            forecast = self.replayed(start, 7)
            self.assertEqual(measured["hours"], 168)
            np.testing.assert_allclose(measured["mae"], (forecast - actual[forecast.index]).abs().mean(), rtol=1e-4)

    def test_a_row_recorded_inside_an_hour_is_scored_with_that_hour(self):
        self.region.timezone = "UTC"
        rows = pd.concat([FRAME, FRAME.iloc[[24 * 40 + 8]].assign(date_time="2026-02-10 08:30:00")])
        self.serve(rows, sha256="b" * 64)
        measured = model_quality.window_errors(self.db, self.region.id, ["2026-02-09"], hours=168,
                                               expected_model_id=self.model.id)[0]
        self.assertEqual(measured["hours"], 169)
        rows = rows.assign(date_time=pd.to_datetime(rows["date_time"])).iloc[[24 * 40 + 8, -1]]
        predicted = model_quality._predict_points(self.model, self.training, self.dataset, rows)
        self.assertEqual(predicted[datetime(2026, 2, 10, 8, 30)], predicted[datetime(2026, 2, 10, 8)])
        self.assertEqual(len(predicted), 2)

    def test_too_little_history_is_a_clear_answer(self):
        rows = FRAME.assign(date_time=pd.to_datetime(FRAME["date_time"])).iloc[24 * 10:24 * 11]
        with self.assertRaises(ApplicationError) as caught:
            model_quality._predict_points(self.model, self.training, self.dataset, rows)
        self.assertEqual((caught.exception.code, caught.exception.status_code), ("prediction_history_insufficient", 409))


class ActivationTests(ServingCase):
    def test_a_day_ahead_model_can_be_activated(self):
        self.region.active_model_version_id = None
        self.model.status = ModelVersionStatus.CANDIDATE
        self.db.commit()
        self.assertEqual(model_registry.activate_model_version(self.db, self.model.id).status, ModelVersionStatus.ACTIVE)
        self.training.configuration_json = self.configuration("tree_of_another_release")
        self.db.commit()
        with self.assertRaises(ApplicationError) as caught:
            model_registry.activate_model_version(self.db, self.model.id)
        self.assertEqual(caught.exception.code, "model_version_not_activatable")

    def test_removing_a_region_drops_its_history_from_memory(self):
        from backend.app.services import region_cleanup_runtime
        predictions.get_forecast_dashboard(self.db, self.region.id)
        self.assertEqual(predictions._day_ahead_history_cached.cache_info().currsize, 1)
        plan = {"region_id": str(self.region.id), "local_prefixes": []}
        region_cleanup_runtime.clear_caches(SimpleNamespace(state=SimpleNamespace()), plan)
        self.assertEqual(predictions._day_ahead_history_cached.cache_info().currsize, 0)


if __name__ == "__main__":
    unittest.main()
