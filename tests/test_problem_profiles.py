"""Problem profiles (src/problem_profiles.py): the registry, traffic compatibility and the code scan.

Framework goal (21/12/2026): adding an hourly forecasting problem needs one profile, not core
changes. The scan below keeps the core free of traffic column names; the compatibility tests
keep traffic models, caches and website text exactly as they were before profiles.
"""
from pathlib import Path
import re
import unittest

from src import problem_profiles
from src.problem_profiles import NumericColumn, ProblemProfile, TRAFFIC

ROOT = Path(__file__).resolve().parents[1]
TRAFFIC_NAMES = ("traffic_volume", "weather_type", "weather_description", "air_pollution_index",
                 "temperature", "humidity", "wind_speed", "wind_direction", "visibility_in_miles",
                 "dew_point", "rain_p_h", "snow_p_h", "clouds_all", "traffic_history_value",
                 "traffic_history_observed")
QUOTED = re.compile(r"""["'](%s)["']""" % "|".join(TRAFFIC_NAMES))
# Files that may name traffic columns, and why.
ALLOWED = {
    "src/problem_profiles.py": "the traffic profile itself",
}


def profile(**changes):
    values = dict(key="toy", contract_version="toy/v1", target=NumericColumn("sales", minimum=0),
                  numeric_features=(NumericColumn("price"),), categorical_features=("shop",),
                  encoded_categorical="shop", title="Toy", target_label="Sales", unit="sales/hour",
                  unit_short="sales", history_prefix="sales")
    values.update(changes)
    return ProblemProfile(**values)


class CoreScanTests(unittest.TestCase):
    def test_core_code_names_no_traffic_column(self):
        found = []
        for folder in ("src", "backend/app"):
            for path in sorted((ROOT / folder).rglob("*.py")):
                relative = path.relative_to(ROOT).as_posix()
                if relative in ALLOWED:
                    continue
                for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    if QUOTED.search(line.split("#", 1)[0]):
                        found.append(f"{relative}:{number}: {line.strip()}")
        self.assertEqual(found, [], "Use the problem profile instead of traffic column names")


class TrafficCompatibilityTests(unittest.TestCase):
    def test_traffic_columns_are_the_ones_before_profiles(self):
        self.assertEqual(TRAFFIC.required_columns, [
            "date_time", "is_holiday", "air_pollution_index", "humidity", "wind_speed", "wind_direction",
            "visibility_in_miles", "dew_point", "temperature", "rain_p_h", "snow_p_h", "clouds_all",
            "weather_type", "weather_description", "traffic_volume"])
        self.assertEqual(TRAFFIC.lag_column(168), "traffic_volume_lag_168h")
        self.assertEqual(TRAFFIC.history_value_column, "traffic_history_value")

    def test_stored_traffic_profile_is_the_same_profile(self):
        stored = ProblemProfile.from_dict(TRAFFIC.to_dict())
        self.assertEqual(stored, TRAFFIC)
        self.assertEqual(hash(stored), hash(TRAFFIC))
        from backend.app.services import prepared_data
        self.assertEqual(prepared_data.fingerprint(stored), prepared_data.FINGERPRINT)

    def test_prepared_hours_saved_before_profiles_stay_valid_for_traffic_only(self):
        from backend.app.services import prepared_data
        old = next(iter(prepared_data.COMPATIBLE_TRAFFIC_FINGERPRINTS))
        record = {"fingerprint": old, "dataset_sha256": "abc"}
        self.assertTrue(prepared_data._matches(record, "abc"))
        self.assertTrue(prepared_data._matches(record, "abc", TRAFFIC))
        self.assertFalse(prepared_data._matches(record, "abc", profile()))
        self.assertFalse(prepared_data._matches(record, "other"))

    def test_settings_contract_is_the_traffic_contract(self):
        from backend.app.core.config import Settings
        self.assertEqual(Settings.model_fields["dataset_contract_version"].default, TRAFFIC.contract_version)

    def test_feature_importance_labels_are_unchanged(self):
        from backend.app.services.feature_importance import LABELS, grouped_features
        self.assertEqual(LABELS, {
            "hour": "Time of day", "hour_sin": "Time of day", "hour_cos": "Time of day",
            "day": "Day of week", "is_weekend": "Day of week", "dayofweek": "Day of week",
            "month": "Month", "is_holiday": "Holiday", "temperature": "Temperature",
            "humidity": "Humidity", "air_pollution_index": "Air pollution",
            "wind_speed": "Wind speed", "wind_direction": "Wind direction",
            "visibility_in_miles": "Visibility", "dew_point": "Dew point",
            "rain_p_h": "Rainfall", "snow_p_h": "Snowfall", "clouds_all": "Cloud cover",
            "day_of_week_sin": "Day of week", "day_of_week_cos": "Day of week",
            "month_sin": "Month", "month_cos": "Month", "is_holiday_binary": "Holiday",
            "traffic_history_value": "Past traffic volume",
            "traffic_history_observed": "Past traffic availability",
        })
        rows = [{"feature": name, "mean_abs_shap": 1.0} for name in (
            "weather_type_Rain", "weather_description_light rain", "is_holiday_None", "odd_input")]
        self.assertEqual({group["label"] for group in grouped_features(rows)},
                         {"Weather conditions", "Weather description", "Holiday", "Odd input"})


class RegistryTests(unittest.TestCase):
    def test_invalid_profiles_are_refused(self):
        with self.assertRaises(ValueError):
            profile(numeric_features=(NumericColumn("sales"),))
        with self.assertRaises(ValueError):
            profile(encoded_categorical="price")
        with self.assertRaises(ValueError):
            profile(categorical_features=(), encoded_categorical="")

    def test_registry_finds_profiles_by_contract_and_columns(self):
        toy = problem_profiles.register(profile())
        self.addCleanup(problem_profiles.unregister, toy.key)
        self.assertIs(problem_profiles.for_contract("toy/v1"), toy)
        self.assertIs(problem_profiles.for_contract(None), TRAFFIC)
        self.assertIs(problem_profiles.match_columns(toy.required_columns), toy)
        self.assertIs(problem_profiles.match_columns([*TRAFFIC.required_columns, "extra"]), TRAFFIC)
        self.assertIsNone(problem_profiles.match_columns(["date_time", "sales"]))
        self.assertIs(problem_profiles.closest(["date_time", "is_holiday", "sales", "shop"]), toy)
        with self.assertRaises(ValueError):
            problem_profiles.for_contract("unknown/v9")
        with self.assertRaises(ValueError):
            problem_profiles.register(profile(key="other"))  # Same contract as "toy".
        with self.assertRaises(ValueError):
            problem_profiles.unregister(TRAFFIC.key)

    def test_runs_without_a_stored_profile_are_traffic(self):
        self.assertIs(problem_profiles.resolve({}, None), TRAFFIC)
        self.assertIs(problem_profiles.resolve(None, TRAFFIC.contract_version), TRAFFIC)
        self.assertEqual(problem_profiles.resolve({"problem_profile": profile().to_dict()}), profile())


if __name__ == "__main__":
    unittest.main()
