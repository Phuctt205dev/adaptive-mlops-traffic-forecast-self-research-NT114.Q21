"""Check-then-save dataset upload (rules U1-U3, approved 13/12/2026).

U1: "Check" scans the file with the system's own functions and stores nothing;
    "Save" checks again, merges duplicate hours and stores the merged file
    (every later reader sees the same rows) while the original is kept apart.
U2: a dataset needs at least 90 days of distinct hours.
U3: the check reports duplicates, conflicts and missing hours, with warnings.
Nothing here touches MinIO or a real database.
"""
import hashlib
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import pandas as pd

from backend.app.core.errors import ApplicationError
from backend.app.services import datasets as dataset_service
from backend.app.services.datasets import validate_training_csv
from src.time_series_preprocess import aggregate_duplicate_hours


HOURS_90_DAYS = 90 * 24


def build_frame(timestamps) -> pd.DataFrame:
    rows = len(timestamps)
    return pd.DataFrame(
        {
            "date_time": timestamps,
            "is_holiday": ["None"] * rows,
            "air_pollution_index": [42] * rows,
            "humidity": [85] * rows,
            "wind_speed": [3] * rows,
            "wind_direction": [180] * rows,
            "visibility_in_miles": [10] * rows,
            "dew_point": [12] * rows,
            "temperature": [18.5] * rows,
            "rain_p_h": [0.0] * rows,
            "snow_p_h": [0.0] * rows,
            "clouds_all": [20] * rows,
            "weather_type": ["Clear"] * rows,
            "weather_description": ["clear sky"] * rows,
            "traffic_volume": [820] * rows,
        }
    )


def to_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def hourly(start: str, hours: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=hours, freq="h")


def with_duplicates() -> pd.DataFrame:
    """100 days of hours; two hours appear twice, one with a different traffic count."""
    frame = build_frame(hourly("2025-01-01", 100 * 24))
    extra = frame.iloc[[10, 20]].copy()
    extra.loc[extra.index[0], "temperature"] = 20.5
    extra.loc[extra.index[0], "weather_type"] = "Clear"
    extra.loc[extra.index[1], "traffic_volume"] = 900
    return pd.concat([frame, extra]).sort_values("date_time", kind="stable").reset_index(drop=True)


class MinimumLengthTests(unittest.TestCase):
    def test_ninety_days_of_hours_is_accepted(self):
        result = validate_training_csv(to_csv(build_frame(hourly("2025-01-01", HOURS_90_DAYS))))
        self.assertEqual(result.report["observed_hours"], HOURS_90_DAYS)

    def test_fewer_than_ninety_days_is_rejected_with_the_count(self):
        with self.assertRaises(ApplicationError) as caught:
            validate_training_csv(to_csv(build_frame(hourly("2025-01-01", HOURS_90_DAYS - 1))))
        self.assertEqual(caught.exception.code, "dataset_too_short")
        self.assertIn("90 days", caught.exception.message)
        self.assertIn(f"{HOURS_90_DAYS - 1:,}", caught.exception.message)

    def test_a_long_calendar_span_with_too_few_real_hours_is_rejected(self):
        # 200 calendar days but only 80 days of hours: the length rule counts real hours.
        timestamps = hourly("2025-01-01", 40 * 24).append(hourly("2025-06-01", 40 * 24))
        with self.assertRaises(ApplicationError) as caught:
            validate_training_csv(to_csv(build_frame(timestamps)))
        self.assertEqual(caught.exception.code, "dataset_too_short")

    def test_a_missing_share_alone_is_not_a_reason_to_reject(self):
        # 40% of hours missing, but 90+ days of real hours remain.
        keep = [hour for index, hour in enumerate(hourly("2025-01-01", 160 * 24)) if index % 5 not in (1, 3)]
        result = validate_training_csv(to_csv(build_frame(keep)))
        self.assertGreaterEqual(result.report["observed_hours"], HOURS_90_DAYS)
        self.assertAlmostEqual(result.report["missing_percent"], 40.0, places=1)


class DuplicateHourTests(unittest.TestCase):
    def test_duplicate_hours_are_merged_instead_of_rejected(self):
        result = validate_training_csv(to_csv(with_duplicates()))
        report = result.report
        self.assertEqual(report["rows_raw"], 100 * 24 + 2)
        self.assertEqual(report["duplicate_extra_rows"], 2)
        self.assertEqual(report["duplicate_hour_groups"], 2)
        self.assertEqual(report["duplicate_hours_with_target_conflict"], 1)
        self.assertEqual(report["rows_after_merge"], 100 * 24)
        self.assertEqual(result.row_count, 100 * 24)
        self.assertTrue(result.merged)

    def test_the_stored_file_has_one_row_per_hour_with_the_system_merge_values(self):
        raw = with_duplicates()
        result = validate_training_csv(to_csv(raw))
        stored = pd.read_csv(BytesIO(result.content))
        stored["date_time"] = pd.to_datetime(stored["date_time"])
        self.assertTrue(stored["date_time"].is_unique)
        self.assertEqual(list(stored.columns), list(dataset_service.REQUIRED_COLUMNS))

        parsed = pd.read_csv(BytesIO(to_csv(raw)))
        parsed["date_time"] = pd.to_datetime(parsed["date_time"])
        expected = aggregate_duplicate_hours(parsed.sort_values("date_time"))
        merged_hour = parsed["date_time"].iloc[10]
        conflict_hour = parsed["date_time"].iloc[21]
        row = stored.set_index("date_time")
        self.assertAlmostEqual(row.at[merged_hour, "temperature"], expected.at[merged_hour, "temperature"], places=2)
        self.assertEqual(row.at[conflict_hour, "traffic_volume"], round(expected.at[conflict_hour, "traffic_volume"]))
        # Untouched hours keep their values.
        self.assertEqual(row["traffic_volume"].iloc[500], 820)

    def test_merging_twice_gives_the_same_bytes(self):
        content = to_csv(with_duplicates())
        self.assertEqual(validate_training_csv(content).content, validate_training_csv(content).content)

    def test_a_file_without_duplicates_is_stored_byte_for_byte(self):
        content = to_csv(build_frame(hourly("2025-01-01", HOURS_90_DAYS)))
        result = validate_training_csv(content)
        self.assertFalse(result.merged)
        self.assertEqual(result.content, content)


class ReportTests(unittest.TestCase):
    def test_missing_hours_and_gaps_are_counted(self):
        timestamps = hourly("2025-01-01", 120 * 24)
        # One 3-hour gap and one 10-day gap.
        keep = timestamps.delete(list(range(100, 103)) + list(range(1000, 1240)))
        report = validate_training_csv(to_csv(build_frame(keep))).report
        self.assertEqual(report["expected_hours"], 120 * 24)
        self.assertEqual(report["missing_hours"], 243)
        self.assertEqual(report["gap_count"], 2)
        self.assertEqual(report["longest_gap_hours"], 240)
        self.assertEqual(report["longest_gap_start"], str(timestamps[1000]))
        self.assertEqual(report["observed_hours"], 120 * 24 - 243)
        codes = [warning["code"] for warning in report["warnings"]]
        self.assertIn("long_gap", codes)
        self.assertNotIn("many_missing_hours", codes)

    def test_more_than_twenty_percent_missing_is_a_warning(self):
        keep = [hour for index, hour in enumerate(hourly("2025-01-01", 150 * 24)) if index % 4 != 0]
        report = validate_training_csv(to_csv(build_frame(keep))).report
        self.assertEqual([warning["code"] for warning in report["warnings"]], ["many_missing_hours"])

    def test_duplicates_and_conflicts_are_reported_as_warnings(self):
        report = validate_training_csv(to_csv(with_duplicates())).report
        codes = [warning["code"] for warning in report["warnings"]]
        self.assertIn("duplicate_hours_merged", codes)
        self.assertIn("duplicate_traffic_conflict", codes)

    def test_a_clean_file_has_no_warnings(self):
        report = validate_training_csv(to_csv(build_frame(hourly("2025-01-01", HOURS_90_DAYS)))).report
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["missing_hours"], 0)
        self.assertEqual(report["gap_count"], 0)


def database(duplicate=None):
    db = Mock()
    db.get.return_value = SimpleNamespace(id=uuid.uuid4())
    db.scalar.return_value = duplicate
    return db


class CheckThenSaveTests(unittest.TestCase):
    def setUp(self):
        # Preparing hours in the background (rule S1) has its own tests in test_progress_survives_refresh.
        patcher = patch.object(dataset_service.prepared_data, "submit", return_value=True)
        self.prepared = patcher.start()
        self.addCleanup(patcher.stop)

    def test_check_stores_nothing_and_says_the_file_can_be_saved(self):
        db = database()
        with patch.object(dataset_service.storage, "put_object") as put:
            result = dataset_service.check_region_dataset(db, uuid.uuid4(), "a.csv", to_csv(with_duplicates()))
        put.assert_not_called()
        db.add.assert_not_called()
        self.prepared.assert_not_called()
        db.commit.assert_not_called()
        self.assertTrue(result["can_save"])
        self.assertIsNone(result["error"])
        self.assertEqual(result["quality_report"]["duplicate_extra_rows"], 2)

    def test_check_explains_why_a_file_cannot_be_saved(self):
        db = database()
        short = to_csv(build_frame(hourly("2025-01-01", 30 * 24)))
        with patch.object(dataset_service.storage, "put_object") as put:
            result = dataset_service.check_region_dataset(db, uuid.uuid4(), "a.csv", short)
        put.assert_not_called()
        self.assertFalse(result["can_save"])
        self.assertEqual(result["error"]["code"], "dataset_too_short")

    def test_check_reports_a_file_that_was_already_saved(self):
        db = database(duplicate=SimpleNamespace(id=uuid.uuid4()))
        result = dataset_service.check_region_dataset(db, uuid.uuid4(), "a.csv", to_csv(with_duplicates()))
        self.assertFalse(result["can_save"])
        self.assertEqual(result["error"]["code"], "dataset_duplicate")

    def test_check_still_needs_a_known_region(self):
        db = database()
        db.get.return_value = None
        with self.assertRaises(ApplicationError) as caught:
            dataset_service.check_region_dataset(db, uuid.uuid4(), "a.csv", to_csv(with_duplicates()))
        self.assertEqual(caught.exception.status_code, 404)

    def test_save_of_a_failing_file_stores_nothing(self):
        db = database()
        short = to_csv(build_frame(hourly("2025-01-01", 30 * 24)))
        with patch.object(dataset_service.storage, "put_object") as put, self.assertRaises(ApplicationError) as caught:
            dataset_service.upload_region_dataset(db, uuid.uuid4(), SimpleNamespace(id=uuid.uuid4()), "a.csv", short, "text/csv")
        self.assertEqual(caught.exception.code, "dataset_too_short")
        put.assert_not_called()
        db.add.assert_not_called()
        self.prepared.assert_not_called()

    def test_save_stores_the_merged_file_and_keeps_the_original_apart(self):
        db = database()
        region_id = uuid.uuid4()
        original = to_csv(with_duplicates())
        merged = validate_training_csv(original).content
        stored = {}

        def put_object(bucket, key, content, content_type):
            stored[key] = content
            return f"s3://{bucket}/{key}"

        with patch.object(dataset_service.storage, "put_object", side_effect=put_object):
            dataset, report = dataset_service.upload_region_dataset(
                db, region_id, SimpleNamespace(id=uuid.uuid4()), "glasgow.csv", original, "text/csv")

        digest = hashlib.sha256(merged).hexdigest()
        main_key = f"regions/{region_id}/datasets/{digest}/glasgow.csv"
        original_key = f"regions/{region_id}/datasets/{digest}/original/glasgow.csv"
        self.assertEqual(stored[main_key], merged)
        self.assertEqual(stored[original_key], original)
        # Training compares the stored file with this hash, so it must be the merged file's.
        self.assertEqual(dataset.sha256, digest)
        self.assertTrue(dataset.storage_uri.endswith(main_key))
        self.assertEqual(dataset.row_count, 100 * 24)
        self.assertEqual(dataset.original_filename, "glasgow.csv")
        self.assertEqual(report["original_sha256"], hashlib.sha256(original).hexdigest())
        self.assertTrue(report["original_uri"].endswith(original_key))
        self.assertEqual(dataset.status.value, "valid")

    def test_save_of_a_clean_file_writes_only_that_file_as_before(self):
        db = database()
        region_id = uuid.uuid4()
        content = to_csv(build_frame(hourly("2025-01-01", HOURS_90_DAYS)))
        with patch.object(dataset_service.storage, "put_object", side_effect=lambda b, k, c, t: f"s3://{b}/{k}") as put:
            dataset, report = dataset_service.upload_region_dataset(
                db, region_id, SimpleNamespace(id=uuid.uuid4()), "hcm.csv", content, "text/csv")
        keys = [call.args[1] for call in put.call_args_list]
        digest = hashlib.sha256(content).hexdigest()
        self.assertEqual(keys, [f"regions/{region_id}/datasets/{digest}/hcm.csv",
                                f"regions/{region_id}/datasets/{digest}/quality-report.json"])
        self.assertEqual(dataset.sha256, digest)
        self.assertNotIn("original_uri", report)
        self.assertEqual(self.prepared.call_args.args[2], content)


if __name__ == "__main__":
    unittest.main()


class AllReasonsTests(unittest.TestCase):
    """The check lists every reason a file cannot be saved, in plain words, with spreadsheet row numbers."""

    def check(self, content: bytes, duplicate=None) -> dict:
        db = Mock()
        db.get.return_value = SimpleNamespace(id=uuid.uuid4())
        db.query.return_value.filter.return_value.first.return_value = duplicate
        with patch.object(dataset_service, "_find_duplicate", return_value=duplicate):
            return dataset_service.check_region_dataset(db, uuid.uuid4(), "a.csv", content)

    def test_a_passing_file_has_no_problems(self):
        result = self.check(to_csv(build_frame(hourly("2025-01-01", HOURS_90_DAYS))))
        self.assertTrue(result["can_save"])
        self.assertEqual(result["problems"], [])

    def test_every_reason_is_listed_at_once(self):
        frame = build_frame(hourly("2025-01-01", 30 * 24)).drop(columns=["wind_speed"])
        frame.loc[4, "humidity"] = 120
        frame.loc[9, "humidity"] = -1
        frame["clouds_all"] = frame["clouds_all"].astype(object)
        frame.loc[6, "clouds_all"] = "cloudy"
        result = self.check(to_csv(frame))
        self.assertFalse(result["can_save"])
        codes = [problem["code"] for problem in result["problems"]]
        self.assertEqual(
            codes,
            ["dataset_schema_invalid", "dataset_range_invalid", "dataset_numeric_invalid", "dataset_too_short"],
        )
        messages = {problem["code"]: problem["message"] for problem in result["problems"]}
        self.assertIn("wind_speed", messages["dataset_schema_invalid"])
        # Spreadsheet rows: the header is row 1, so frame row 4 is row 6.
        self.assertIn("between 0 and 100", messages["dataset_range_invalid"])
        self.assertIn("2 rows (first at row 6) are outside", messages["dataset_range_invalid"])
        self.assertIn("1 row (first at row 8)", messages["dataset_numeric_invalid"])
        self.assertIn("30.0 days", messages["dataset_too_short"])
        self.assertEqual(result["error"], {"code": codes[0], "message": messages[codes[0]]})
        # The details still describe the file, so the admin sees what it covers.
        self.assertEqual(result["quality_report"]["observed_hours"], 30 * 24)

    def test_one_row_out_of_range_reads_as_singular(self):
        # K2 question 5.3 showed "1 row (first at row 20) are outside that".
        frame = build_frame(hourly("2025-01-01", HOURS_90_DAYS))
        frame.loc[18, "humidity"] = 150
        message = self.check(to_csv(frame))["problems"][0]["message"]
        self.assertIn("1 row (first at row 20) is outside that.", message)

    def test_unreadable_dates_are_counted(self):
        frame = build_frame(hourly("2025-01-01", HOURS_90_DAYS + 24)).astype({"date_time": str})
        frame.loc[[3, 5], "date_time"] = "yesterday"
        result = self.check(to_csv(frame))
        self.assertEqual([problem["code"] for problem in result["problems"]], ["dataset_timestamp_invalid"])
        self.assertIn("2 rows (first at row 5)", result["problems"][0]["message"])

    def test_a_file_already_saved_is_one_reason(self):
        result = self.check(to_csv(build_frame(hourly("2025-01-01", HOURS_90_DAYS))), duplicate=SimpleNamespace(id=1))
        self.assertEqual([problem["code"] for problem in result["problems"]], ["dataset_duplicate"])

    def test_a_file_that_is_not_a_table_stops_there(self):
        result = self.check(b"\x00\x01not,a\ncsv\x00file,,,\n\"")
        self.assertFalse(result["can_save"])
        self.assertEqual(len(result["problems"]), 1)

    def test_save_still_refuses_with_the_first_reason(self):
        frame = build_frame(hourly("2025-01-01", 30 * 24))
        frame.loc[4, "humidity"] = 120
        with self.assertRaises(ApplicationError) as caught:
            validate_training_csv(to_csv(frame))
        self.assertEqual(caught.exception.code, "dataset_range_invalid")
