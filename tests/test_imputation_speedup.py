"""Rule P3 (13/12/2026): faster missing-hour filling must give exactly the same result.

tests/reference/time_series_preprocess_fdcc448.py is the filling code as it was
before the speed-up (master fdcc448), kept unchanged. Both versions run here on
the same pandas, so the comparison is exact on any pandas the project uses
(pandas 2.3.3 in CI and production, newer on a developer machine).
"""
import unittest

import numpy as np
import pandas as pd

import src.time_series_preprocess as new
import tests.reference.time_series_preprocess_fdcc448 as old


def gapped_frame(days, gaps) -> pd.DataFrame:
    rng = np.random.default_rng(20261213)
    times = pd.date_range("2024-01-01", periods=days * 24, freq="h")
    hour = times.hour.to_numpy()
    weekday = times.dayofweek.to_numpy()
    daily = 1 + 0.8 * np.sin((hour - 6) * 2 * np.pi / 24)
    weekly = np.where(weekday >= 5, 0.7, 1.0)
    weather = rng.choice(["Clear", "Clouds", "Rain", "Mist"], len(times), p=[0.4, 0.3, 0.2, 0.1])
    descriptions = {"Clear": "sky is clear", "Clouds": "broken clouds", "Rain": "light rain", "Mist": "mist"}
    frame = pd.DataFrame({
        "date_time": times,
        "is_holiday": np.where((times.month == 1) & (times.day == 1), "New Years Day", None),
        "air_pollution_index": rng.integers(10, 300, len(times)),
        "humidity": rng.integers(20, 100, len(times)),
        "wind_speed": rng.integers(0, 15, len(times)),
        "wind_direction": rng.integers(0, 360, len(times)),
        "visibility_in_miles": rng.integers(1, 10, len(times)),
        "dew_point": rng.integers(-5, 20, len(times)),
        "temperature": np.round(rng.normal(285, 8, len(times)), 2),
        "rain_p_h": np.round(np.where(weather == "Rain", rng.gamma(1.5, 1.0, len(times)), 0.0), 2),
        "snow_p_h": 0.0,
        "clouds_all": rng.integers(0, 100, len(times)),
        "weather_type": weather,
        "weather_description": [descriptions[item] for item in weather],
        "traffic_volume": np.round(3000 * daily * weekly + rng.normal(0, 150, len(times))).astype(int),
    })
    drop = np.concatenate([np.arange(start, start + length) for start, length in gaps])
    return frame.drop(index=drop).reset_index(drop=True)


def completed(module, frame):
    return module.insert_missing_hours(module.aggregate_duplicate_hours(frame))


class WholeFillingTests(unittest.TestCase):
    # Short gaps (linear), a day, three days and ten days (same hour and weekday).
    GAPS = ((30, 1), (100, 3), (200, 6), (260, 7), (500, 24), (900, 72), (1400, 240), (2600, 5))

    def test_every_filled_value_and_label_matches_the_previous_code(self):
        frame = gapped_frame(150, self.GAPS)
        expected = old.impute_missing_hours(completed(old, frame))
        actual = new.impute_missing_hours(completed(new, frame))
        self.assertEqual(int((~actual["is_observed_hour"]).sum()), sum(length for _start, length in self.GAPS))
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    def test_the_whole_preparation_matches_the_previous_code(self):
        frame = gapped_frame(150, self.GAPS)
        for got, wanted in zip(new.prepare_hourly_time_series(frame, include_quality_report=False)[:2],
                               old.prepare_hourly_time_series(frame, include_quality_report=False)[:2]):
            pd.testing.assert_frame_equal(got, wanted, check_exact=True)


class BatchedFillingAndBacktestTests(unittest.TestCase):
    """Array lookups, batched writes and the cached backtest give the same output
    as the reference, including the quality report's imputation backtest. The
    long-gap fallbacks are compared estimate by estimate in LongGapEstimateTests
    (the reference needs minutes to fill a 72-day gap as a whole frame)."""

    @classmethod
    def setUpClass(cls):
        cls.frame = gapped_frame(150, WholeFillingTests.GAPS)
        # The reference is slow: run it once for every comparison below.
        cls.expected = old.prepare_hourly_time_series(cls.frame)
        cls.actual = new.prepare_hourly_time_series(cls.frame)

    def test_filled_frames_match_the_reference(self):
        for got, wanted in zip(self.actual[:2], self.expected[:2]):
            pd.testing.assert_frame_equal(got, wanted, check_exact=True)
        audit = self.actual[1]
        methods = set(audit["feature_imputation_method"].str.split("+").explode())
        self.assertTrue({"short_gap_linear", "seasonal_same_hour_weekday"} <= methods, methods)

    def test_backtest_and_quality_report_match_the_reference(self):
        got = {key: value for key, value in self.actual[2].items() if key != "created_at"}
        wanted = {key: value for key, value in self.expected[2].items() if key != "created_at"}
        self.assertEqual(got, wanted)
        self.assertEqual(got["target_imputation_backtest"]["status"], "ok")
        self.assertGreater(got["target_imputation_backtest"]["sample_size"], 400)

    def test_excluding_a_timestamp_equals_dropping_it(self):
        filled = new.round_to_source_format(new.impute_missing_hours(completed(new, self.frame)))
        observed = filled[filled["target_observed"]].copy()
        self.assertEqual(str(observed["traffic_volume"].dtype), "Int64")
        cache = new._build_seasonal_candidate_cache(observed)
        for timestamp in observed.index[np.linspace(0, len(observed) - 1, 40, dtype=int)]:
            lookup = new._CandidateLookup(observed, timestamp, cache, exclude=timestamp)
            got = new._estimate_target(filled, observed, timestamp, cache, lookup=lookup)
            wanted = old._estimate_target(filled, observed.drop(index=timestamp), timestamp)
            self.assertEqual(got, wanted, timestamp)

    def test_weather_pair_ties_pick_the_same_pair_as_series_mode(self):
        pairs = np.array(["Rain | light rain", "Clear | sky is clear", "Rain | light rain",
                          "Clear | sky is clear", "Mist | mist"], dtype=object)
        self.assertEqual(new._most_common_pair(pairs), pd.Series(pairs).mode().iloc[0])


class LongGapEstimateTests(unittest.TestCase):
    """Hours inside a 75-day gap: the middle has few or no hours within the 35-day
    look-around, so the estimates fall back to the same hour on any weekday and to
    the same month in the other year. Each estimate is compared directly."""

    def setUp(self):
        frame = gapped_frame(420, ((400, 75 * 24),))
        self.completed = completed(new, frame)
        self.observed = self.completed[self.completed["is_observed_hour"]].copy()
        self.cache = new._build_seasonal_candidate_cache(self.observed)
        missing = self.completed.index[~self.completed["is_observed_hour"]]
        self.hours = missing[np.linspace(0, len(missing) - 1, 60, dtype=int)]

    def test_numeric_weather_and_traffic_estimates_match(self):
        methods = set()
        for timestamp in self.hours:
            lookup = new._CandidateLookup(self.observed, timestamp, self.cache)
            for column in new.NUMERIC_FEATURE_COLUMNS:
                got = new._estimate_numeric_from_seasonality(self.observed, timestamp, column, self.cache, lookup=lookup)
                wanted = old._estimate_numeric_from_seasonality(self.observed, timestamp, column, candidate_cache=self.cache)
                self.assertEqual(got, wanted, (timestamp, column))
            got = new._estimate_weather_pair(self.observed, timestamp, self.cache, lookup=lookup)
            self.assertEqual(got, old._estimate_weather_pair(self.observed, timestamp, candidate_cache=self.cache))
            got = new._estimate_target(self.completed, self.observed, timestamp, self.cache, lookup=lookup)
            wanted = old._estimate_target(self.completed, self.observed, timestamp, candidate_cache=self.cache)
            self.assertEqual(got, wanted, timestamp)
            methods.add(got[1])
        # The comparison covered the fallbacks, not only the common case.
        self.assertTrue({"seasonal_same_hour", "climatology_month_hour_weekday"} <= methods, methods)


if __name__ == "__main__":
    unittest.main()
