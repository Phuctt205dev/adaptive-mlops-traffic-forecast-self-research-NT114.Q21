"""Three drift levels: normal, warning, retrain (experiment E9). Dispatch is mocked."""
from contextlib import ExitStack
from datetime import datetime, timedelta
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.app.core.config import Settings
from backend.app.core.errors import ApplicationError
from backend.app.db.models import Base, DriftCheck, DriftCheckStatus, Region, User, UserRole
from backend.app.services import drift_levels as levels, drift_monitoring as drift, drift_settings, model_quality


class DecisionRuleTests(unittest.TestCase):
    settings = Settings()

    def test_default_numbers_are_the_ones_chosen_in_e9(self):
        self.assertEqual((self.settings.drift_traffic_psi_threshold, self.settings.drift_traffic_retrain_psi_threshold,
                          self.settings.drift_warning_checks, self.settings.drift_error_growth_threshold), (1.0, 1.5, 3, .5))

    def test_every_branch_of_the_rule(self):
        for psi, checks, growth, expected in (
            (0.4, 0, None, (levels.NORMAL, None)),
            (1.0, 0, 9.0, (levels.NORMAL, None)),          # at the threshold; error alone never retrains
            (1.2, 1, None, (levels.WARNING, None)),
            (1.5, 2, .5, (levels.WARNING, None)),          # at both thresholds
            (1.51, 1, None, (levels.RETRAIN, levels.LARGE_CHANGE)),
            (1.2, 3, None, (levels.RETRAIN, levels.REPEATED_WARNING)),
            (1.2, 1, .51, (levels.RETRAIN, levels.ERROR_GROWTH)),
            (None, 0, None, (None, None)),
            (float("nan"), 0, None, (None, None)),
        ):
            with self.subTest(psi=psi, checks=checks, growth=growth):
                self.assertEqual(levels.decide(psi, checks, growth, self.settings), expected)

    def test_repeated_warnings_can_be_switched_off(self):
        self.assertEqual(levels.decide(1.2, 9, None, Settings(drift_warning_checks=0)), (levels.WARNING, None))

    def test_warnings_in_a_row(self):
        def count(*checks):
            return levels.warnings_in_a_row([(*check, None)[:3] for check in checks], "2026-03-10", 1.0)
        self.assertEqual(count(), 0)
        self.assertEqual(count(("2026-03-09", 1.2), ("2026-03-08", 1.1), ("2026-03-07", .4), ("2026-03-06", 1.3)), 2)
        self.assertEqual(count(("2026-03-09", .9), ("2026-03-08", 1.2)), 0)
        # A skipped day has no PSI: it neither counts nor resets.
        self.assertEqual(count(("2026-03-09", 1.2), ("2026-03-08", None), ("2026-03-07", 1.2)), 2)
        # Pressing Check now many times on one day counts once; the latest result of that day is used.
        self.assertEqual(count(*[("2026-03-09 05:00", 1.2)] * 5), 1)
        self.assertEqual(count(("2026-03-09 05:00", .8), ("2026-03-09 04:00", 1.2), ("2026-03-08", 1.2)), 0)
        # Older checks are pruned: the count continues from the oldest one left, unless a normal day broke it.
        self.assertEqual(count(("2026-03-09", 1.2, 12), ("2026-03-08", 1.2, 11)), 12)
        self.assertEqual(count(("2026-03-09", 1.2, 1), ("2026-03-08", .4, 0)), 1)
        # Today's own earlier checks and later days are not part of the past.
        self.assertEqual(count(("2026-03-10 01:00", 1.2), ("2026-03-12", 1.2)), 0)


class DailyCheckTests(unittest.TestCase):
    """Runs _check_region day by day and stores real drift checks in a temporary database."""

    def setUp(self):
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.db.close)
        admin = User(email="admin@example.test", password_hash="unused", role=UserRole.ADMIN)
        self.region = Region(name="A", latitude=1, longitude=1, timezone="UTC")
        self.db.add_all([admin, self.region])
        self.db.commit()
        self.admin_id, self.model_id = admin.id, uuid.uuid4()
        drift_settings.update_settings(self.db, self.region.id, True, admin.id)

    def check(self, day, psi, *, errors=(100.0, 100.0), hours=168, train_end="2026-03-01", rows=True, **settings):
        """One check of `day`; `errors` are the average errors of the model's first and last week."""
        frame = pd.DataFrame({"date_time": pd.date_range("2025-12-01", "2026-06-30", freq="h"), "traffic_volume": 1.0})
        production = frame[frame.date_time >= pd.Timestamp(train_end)]
        if not rows:
            production = production[(production.date_time < "2026-03-02") | (production.date_time > "2026-06-29")]
        measured = ({"side_effect": errors} if isinstance(errors, Exception)
                    else {"return_value": [{"mae": value, "hours": hours} for value in errors]})
        with ExitStack() as stack:
            stack.enter_context(patch.object(drift, "get_settings", return_value=Settings(**settings)))
            stack.enter_context(patch.object(drift, "_active_context", return_value=(
                SimpleNamespace(id=self.model_id), SimpleNamespace(configuration_json={"train_end_date": train_end}),
                SimpleNamespace(id=uuid.uuid4()))))
            stack.enter_context(patch.object(drift, "_download_dataset_frame", return_value=frame))
            stack.enter_context(patch.object(drift, "_production_frame", return_value=production))
            stack.enter_context(patch.object(drift, "calculate_feature_drift", return_value={
                "summary": {"drift_detected": False, "drifted_feature_count": 0, "feature_count": 13}, "features": {}}))
            stack.enter_context(patch.object(drift, "calculate_traffic_drift", return_value={
                "metric": "psi", "column": "traffic_volume", "value": psi, "threshold": 1.0, "drift": psi > 1.0}))
            self.window_errors = stack.enter_context(patch.object(model_quality, "window_errors", **measured))
            self.trigger = stack.enter_context(patch.object(drift, "_trigger_retraining",
                                                            return_value=SimpleNamespace(id=uuid.uuid4())))
            check = drift._check_region(self.db, self.region, auto_retrain=True, current_end_at=day)
        self.assertNotEqual(check.status, DriftCheckStatus.FAILED, check.error_message)
        return check, (check.feature_drift_json or {}).get("summary", {})

    def assert_level(self, result, status, level, reason=None, warning_checks=None):
        check, summary = result
        self.assertEqual((check.status, summary["drift_level"], summary["drift_level_reason"]), (status, level, reason))
        if warning_checks is not None:
            self.assertEqual(summary["warning_checks"], warning_checks)
        if status is DriftCheckStatus.RETRAIN_TRIGGERED:
            self.trigger.assert_called_once()
            self.assertEqual(self.trigger.call_args.kwargs["reason"], "traffic_drift")
        else:
            self.trigger.assert_not_called()

    def test_normal_day_does_not_load_the_model(self):
        self.assert_level(self.check("2026-03-20", 0.4), DriftCheckStatus.STABLE, "normal", None, 0)
        self.window_errors.assert_not_called()

    def test_first_warning_is_recorded_without_retraining(self):
        check, summary = self.check("2026-03-20", 1.2, errors=(100.0, 120.0))
        self.assert_level((check, summary), DriftCheckStatus.DRIFT_DETECTED, "warning", None, 1)
        self.assertTrue(check.drift_detected)
        self.assertEqual(summary["error_growth"], {"value": .2, "first_week_mae": 100.0, "last_week_mae": 120.0})
        self.assertEqual((summary["traffic_retrain_psi_threshold"], summary["warning_checks_needed"],
                          summary["error_growth_threshold"]), (1.5, 3, .5))
        self.assertNotIn("retrain_skip_reason", check.feature_drift_json)

    def test_very_large_change_retrains_at_once_without_measuring_the_error(self):
        self.assert_level(self.check("2026-03-20", 1.7), DriftCheckStatus.RETRAIN_TRIGGERED, "retrain", "large_change", 1)
        self.window_errors.assert_not_called()

    def test_third_warning_in_a_row_retrains(self):
        for day, expected in (("2026-03-20", 1), ("2026-03-21", 2)):
            self.assert_level(self.check(day, 1.2), DriftCheckStatus.DRIFT_DETECTED, "warning", None, expected)
        self.assert_level(self.check("2026-03-22", 1.2), DriftCheckStatus.RETRAIN_TRIGGERED, "retrain", "repeated_warning", 3)

    def test_a_normal_day_resets_and_a_skipped_day_does_not(self):
        self.check("2026-03-20", 1.2)
        self.check("2026-03-21", 0.5)
        self.assert_level(self.check("2026-03-22", 1.2), DriftCheckStatus.DRIFT_DETECTED, "warning", None, 1)
        skipped, _ = self.check("2026-03-23", 1.2, rows=False)
        self.assertEqual(skipped.status, DriftCheckStatus.SKIPPED)
        self.assert_level(self.check("2026-03-24", 1.2), DriftCheckStatus.DRIFT_DETECTED, "warning", None, 2)

    def test_checking_the_same_day_again_is_not_another_warning(self):
        for _ in range(4):
            self.assert_level(self.check("2026-03-20", 1.2), DriftCheckStatus.DRIFT_DETECTED, "warning", None, 1)

    def test_days_in_a_row_go_on_after_old_checks_are_pruned(self):
        # SQLite keeps whole seconds, so give each check its own creation time as PostgreSQL does.
        drift_settings.update_settings(self.db, self.region.id, False, self.admin_id)
        for day in range(1, 14):
            check, summary = self.check(f"2026-04-{day:02d}", 1.2)
            self.assertEqual(summary["warning_checks"], day)
            check.created_at = datetime(2020, 1, 1) + timedelta(days=day)
            self.db.commit()
        self.assertLessEqual(self.db.query(DriftCheck).count(), 11)

    def test_warnings_of_the_previous_model_do_not_count(self):
        self.check("2026-03-20", 1.2)
        self.check("2026-03-21", 1.2)
        self.model_id = uuid.uuid4()
        self.assert_level(self.check("2026-03-22", 1.2), DriftCheckStatus.DRIFT_DETECTED, "warning", None, 1)

    def test_warning_with_a_much_larger_error_retrains(self):
        result = self.check("2026-03-20", 1.2, errors=(100.0, 151.0))
        self.assert_level(result, DriftCheckStatus.RETRAIN_TRIGGERED, "retrain", "error_growth", 1)
        starts = self.window_errors.call_args.args[2]
        self.assertEqual(starts, [pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-13")])
        self.assertEqual(self.window_errors.call_args.kwargs["hours"], 168)
        self.assertEqual(self.window_errors.call_args.kwargs["expected_model_id"], self.model_id)

    def test_error_that_cannot_be_measured_leaves_the_warning(self):
        busy = ApplicationError("quality_busy", "busy", 503)
        for errors, hours, day, reason in (
            (busy, 168, "2026-03-20", "quality_busy"),
            (RuntimeError("model file"), 168, "2026-03-20", "quality_unavailable"),
            ((100.0, 900.0), 134, "2026-03-20", "quality_coverage_insufficient"),   # 80% of 168 is 134.4
            ((None, 900.0), 168, "2026-03-20", "quality_coverage_insufficient"),
            ((100.0, 900.0), 168, "2026-03-14", "model_too_new"),                   # 13 days after training
        ):
            with self.subTest(reason=reason):
                result = self.check(day, 1.2, errors=errors, hours=hours)
                self.assert_level(result, DriftCheckStatus.DRIFT_DETECTED, "warning")
                self.assertEqual((result[1]["error_growth"]["value"], result[1]["error_growth"]["reason"]), (None, reason))

    def test_schedule_still_retrains_during_a_warning(self):
        check, summary = self.check("2026-03-30", 1.2, drift_scheduled_retrain_days=28)   # 29 days after training
        self.assertEqual(check.status, DriftCheckStatus.RETRAIN_TRIGGERED)
        self.assertEqual(summary["drift_level"], "warning")
        self.assertEqual(check.feature_drift_json["retrain_reason"], "scheduled")

    def test_region_switch_off_shows_the_level_but_never_retrains(self):
        drift_settings.update_settings(self.db, self.region.id, False, self.admin_id)
        self.assert_level(self.check("2026-03-20", 1.7), DriftCheckStatus.DRIFT_DETECTED, "retrain", "large_change")

    def test_history_counts_checks_saved_before_the_levels_existed(self):
        for day in ("2026-03-20", "2026-03-21"):
            check, _ = self.check(day, 1.2)
            report = dict(check.feature_drift_json)
            report["summary"] = {"traffic_psi": 1.2, "drift_detected": True}
            check.feature_drift_json = report
            self.db.commit()
        self.assert_level(self.check("2026-03-22", 1.2), DriftCheckStatus.RETRAIN_TRIGGERED, "retrain", "repeated_warning", 3)


if __name__ == "__main__":
    unittest.main()
