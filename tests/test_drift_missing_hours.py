"""Drift checks with a few missing hours (K2 block 3, question 1.4; experiment E3).

Before: one missing hour in the 7-day window skipped the whole check, so 21% (Glasgow) and
43% (I-94) of daily checks were skipped and an abrupt drop was often caught late. A check now
runs when at least 75% of the window's hours exist (126 of 168; 151 = 90% until E7, 16/12/2026)
and says how many are missing when it skips.
"""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import pandas as pd

from backend.app.core.config import Settings
from backend.app.db.models import DriftCheckStatus
from backend.app.services import drift_monitoring as drift


def hourly(start, end, level=1000.0):
    times = pd.date_range(start, end, freq="h", inclusive="left")
    profile = 1 + 0.5 * np.sin(np.arange(len(times)) * 2 * np.pi / 24)
    return pd.DataFrame({"date_time": times, "traffic_volume": level * profile, "temperature": 280.0})


class MissingHoursTests(unittest.TestCase):
    train_end = pd.Timestamp("2026-03-01")
    current_end = pd.Timestamp("2026-03-20")

    def run_check(self, drop_hours):
        frame = hourly("2026-01-15", "2026-04-01")
        window_start = self.current_end - pd.Timedelta(days=7)
        current = frame[(frame.date_time > window_start) & (frame.date_time <= self.current_end)]
        frame = frame.drop(current.index[:drop_hours])
        source = SimpleNamespace(configuration_json={"train_end_date": str(self.train_end.date())})
        model = SimpleNamespace(id=uuid.uuid4())
        region = SimpleNamespace(id=uuid.uuid4())
        with ExitStack() as stack:
            stack.enter_context(patch.object(drift, "get_settings", return_value=Settings()))
            stack.enter_context(patch.object(drift, "_active_context",
                                             return_value=(model, source, SimpleNamespace(id=uuid.uuid4()))))
            stack.enter_context(patch.object(drift, "_download_dataset_frame", return_value=frame))
            stack.enter_context(patch.object(drift, "_production_frame",
                                             return_value=frame[frame.date_time >= self.train_end]))
            stack.enter_context(patch.object(drift, "_create_check", side_effect=lambda db, **kwargs: kwargs))
            return drift._check_region(None, region, auto_retrain=False, current_end_at=self.current_end,
                                       check_method="manual")

    def test_default_allows_up_to_a_quarter_missing(self):
        self.assertEqual(Settings().drift_min_window_rows, 126)

    def test_full_week_runs(self):
        self.assertEqual(self.run_check(0)["status"], DriftCheckStatus.STABLE)

    def test_week_missing_a_few_hours_still_runs(self):
        result = self.run_check(42)   # 126 of 168 hours
        self.assertEqual(result["status"], DriftCheckStatus.STABLE)
        self.assertEqual(result["drift_report"]["summary"]["current_row_count"], 126)

    def test_week_missing_too_many_hours_is_skipped_with_counts(self):
        result = self.run_check(43)   # 125 of 168 hours
        self.assertEqual(result["status"], DriftCheckStatus.SKIPPED)
        self.assertEqual(result["error_message"],
                         "The current 7-day window has 125 of 168 hours with data; at least 126 are needed.")


if __name__ == "__main__":
    unittest.main()
