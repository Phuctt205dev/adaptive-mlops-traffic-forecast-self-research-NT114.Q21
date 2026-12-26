"""The daily run asks for no number of regions, so it must check every region every day."""
from datetime import UTC, datetime, timedelta
import unittest
from unittest.mock import patch
import uuid

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.app.core.config import Settings
from backend.app.db.models import Base, DriftCheck, DriftCheckStatus, Region
from backend.app.services import drift_monitoring as drift


class DailyRunTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        self.db = Session(engine)
        self.addCleanup(engine.dispose)
        self.addCleanup(self.db.close)
        # Last check: A today, B a week ago, C never. Off and Empty can never be checked.
        for name, days in (("A", 0), ("B", 7), ("C", None), ("Off", 9), ("Empty", 9)):
            region = Region(name=name, latitude=1, longitude=1, timezone="UTC", is_active=name != "Off",
                            active_model_version_id=None if name == "Empty" else uuid.uuid4())
            self.db.add(region)
            self.db.flush()
            if days is not None:
                self.save_check(region, datetime.now(UTC) - timedelta(days=days))
        self.db.commit()

    def save_check(self, region, at):
        self.db.add(DriftCheck(region_id=region.id, status=DriftCheckStatus.STABLE, created_at=at))
        self.db.flush()

    def run_once(self, **options):
        """The names of the regions checked by one run, in order."""
        names = []

        def check(_db, region, **_options):
            names.append(region.name)
            self.save_check(region, datetime.now(UTC))
            return DriftCheck(id=uuid.uuid4(), region_id=region.id, status=DriftCheckStatus.STABLE, drift_detected=False)

        with patch.object(drift, "_check_region", side_effect=check), \
                patch.object(drift, "get_settings", return_value=options.pop("settings", Settings())):
            result = drift.check_drift_for_regions(self.db, **options)
        self.assertEqual(result["checked_regions"], len(names))
        return names

    def test_every_region_is_checked_every_day_longest_unchecked_first(self):
        self.assertEqual(self.run_once(), ["C", "B", "A"])
        self.assertEqual(sorted(self.run_once()), ["A", "B", "C"])

    def test_a_request_or_a_setting_can_still_limit_one_run(self):
        self.assertEqual(self.run_once(max_regions=1), ["C"])
        self.assertEqual(self.run_once(settings=Settings(drift_max_regions_per_run=2)), ["B", "A"])


if __name__ == "__main__":
    unittest.main()
