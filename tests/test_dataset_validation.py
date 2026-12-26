import unittest
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from backend.app.core.errors import ApplicationError
from backend.app.services.datasets import scan_training_csv, validate_training_csv
from src import problem_profiles


def build_csv(rows: int = 4380, **overrides) -> bytes:
    frame = pd.DataFrame(
        {
            "date_time": pd.date_range("2025-01-01", periods=rows, freq="h"),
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
    for column, value in overrides.items():
        frame[column] = value
    return frame.to_csv(index=False).encode("utf-8")


class DatasetValidationTests(unittest.TestCase):
    def test_valid_training_csv_returns_metadata(self):
        result = validate_training_csv(build_csv())

        self.assertEqual(result.row_count, 4380)
        self.assertEqual(result.report["rows_raw"], 4380)
        self.assertEqual(result.report["duplicate_timestamps"], 0)

    def test_missing_required_column_is_rejected(self):
        frame = pd.read_csv(BytesIO(build_csv()))
        content = frame.drop(columns=["traffic_volume"]).to_csv(index=False).encode("utf-8")

        with self.assertRaises(ApplicationError) as context:
            validate_training_csv(content)

        self.assertEqual(context.exception.code, "dataset_schema_invalid")

    def test_invalid_numeric_range_is_rejected(self):
        with self.assertRaises(ApplicationError) as context:
            validate_training_csv(build_csv(humidity=[101] * 4380))

        self.assertEqual(context.exception.code, "dataset_range_invalid")

    def test_text_that_is_not_utf8_says_how_to_save_it_again(self):
        content = build_csv(weather_description=["18 °C"] * 4380).decode("utf-8").encode("cp1252")
        problems, report, validation = scan_training_csv(content)

        self.assertEqual([problem["code"] for problem in problems], ["dataset_csv_invalid"])
        self.assertIn("not saved as UTF-8", problems[0]["message"])
        self.assertIn("CSV UTF-8", problems[0]["message"])
        self.assertEqual((report, validation), ({}, None))

    def test_excel_workbook_named_csv_is_named_as_such(self):
        workbook = BytesIO()
        with ZipFile(workbook, "w", ZIP_DEFLATED) as archive:
            archive.writestr("xl/workbook.xml", "<workbook/>" * 200)
        problems, _report, validation = scan_training_csv(workbook.getvalue())

        self.assertIsNone(validation)
        self.assertEqual(problems[0]["code"], "dataset_csv_invalid")
        self.assertIn("Excel workbook", problems[0]["message"])

    def test_unknown_columns_in_a_new_region_name_every_problem(self):
        content = b"Date,Rented Bike Count,Hour\n01/12/2017,254,0\n"
        problems, _report, validation = scan_training_csv(content)

        self.assertIsNone(validation)
        self.assertEqual([problem["code"] for problem in problems], ["dataset_problem_unknown"])
        for profile in (problem_profiles.TRAFFIC, problem_profiles.BIKE_RENTALS):
            self.assertIn(f"{profile.title} needs: ", problems[0]["message"])
            self.assertIn(profile.target_column, problems[0]["message"])

    def test_columns_shared_by_both_problems_are_not_taken_for_traffic(self):
        problems, _report, _validation = scan_training_csv(b"date_time,humidity\n2025-01-01 00:00:00,80\n")
        self.assertEqual(problems[0]["code"], "dataset_problem_unknown")

    def test_region_with_a_problem_still_lists_the_columns_of_its_own_problem(self):
        problems, _report, _validation = scan_training_csv(b"Date,Hour\n01/12/2017,0\n", problem_profiles.BIKE_RENTALS)
        self.assertEqual([problem["code"] for problem in problems], ["dataset_schema_invalid"])
        self.assertIn("rentals", problems[0]["message"])
        self.assertNotIn("traffic_volume", problems[0]["message"])


if __name__ == "__main__":
    unittest.main()
