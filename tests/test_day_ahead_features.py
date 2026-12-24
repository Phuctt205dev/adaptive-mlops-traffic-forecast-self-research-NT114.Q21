"""Inputs of the day-ahead trees: only what is known at 00:00 of the forecast day (E10, 24/12/2026).

The trees used to read the actual weather of the hour they forecast, which nobody has in
advance, and no traffic at all. The rule tested here is the opposite: nothing recorded from
00:00 of a day on may change what the model sees for that day, and training, forecasts and
Model Quality see the same numbers.
"""
import unittest

import numpy as np
import pandas as pd

from src import day_ahead_features as day_ahead
from src.day_ahead_features import DayAheadHistory, NotEnoughHistoryError, input_columns
from src.problem_profiles import BIKE_RENTALS, TRAFFIC

DAY = pd.Timedelta(days=1)


def dataset(days=40, start="2026-01-01", seed=3):
    """Hourly rows with a daily cycle, a quieter weekend, noise and weather that changes every hour."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=days * 24, freq="h")
    cycle = 400 + 300 * np.sin((times.hour.to_numpy() - 6) * np.pi / 12) - 120 * (times.dayofweek.to_numpy() >= 5)
    frame = pd.DataFrame({"date_time": times.strftime("%Y-%m-%d %H:%M:%S"), "is_holiday": "None"})
    for name in TRAFFIC.numeric_feature_columns:
        frame[name] = rng.integers(0, 90, len(times)).astype(float)
    frame["weather_type"], frame["weather_description"] = "Clear", "clear sky"
    frame["traffic_volume"] = np.round(cycle + rng.normal(0, 20, len(times))).clip(0)
    frame["is_holiday"] = None
    return frame


def at(frame, time):
    return frame.index[pd.to_datetime(frame["date_time"]) == pd.Timestamp(time)][0]


class SameHourYesterday:
    """Forecasts exactly the value of the same hour one day earlier."""
    feature_names_in_ = np.array(["traffic_volume_lag_24h"])

    def predict(self, rows):
        return rows["traffic_volume_lag_24h"].to_numpy()


class InputsAreKnownAtMidnightTests(unittest.TestCase):
    def test_nothing_recorded_from_midnight_on_changes_the_inputs(self):
        frame, day = dataset(), pd.Timestamp("2026-01-25")
        reference = DayAheadHistory.from_rows(frame).inputs([day])
        later = pd.to_datetime(frame["date_time"]) >= day
        changed = frame.copy()
        changed.loc[later, [*TRAFFIC.numeric_feature_columns, "traffic_volume"]] = 9999.0
        cut = frame[~later]
        for label, other in {"other values": changed, "no rows at all": cut}.items():
            with self.subTest(label):
                pd.testing.assert_frame_equal(DayAheadHistory.from_rows(other).inputs([day]), reference)
        # The day before does count: the check above is not passing on constant inputs.
        moved = frame.copy()
        moved.loc[at(frame, "2026-01-24 23:00"), ["temperature", "traffic_volume"]] = [77.0, 5000.0]
        after = DayAheadHistory.from_rows(moved).inputs([day])
        self.assertEqual(set(after["traffic_volume_1h_before_day"]), {5000.0})
        self.assertEqual(set(after["temperature_last_before_day"]), {77.0})

    def test_every_input_matches_a_calculation_by_hand(self):
        frame = dataset()
        frame.loc[at(frame, "2026-01-26 00:00"), "is_holiday"] = "Australia Day"
        traffic = pd.Series(frame["traffic_volume"].to_numpy(), index=pd.to_datetime(frame["date_time"]))
        weather = frame.set_index(pd.to_datetime(frame["date_time"]))
        day = pd.Timestamp("2026-01-26")   # a Monday
        inputs = DayAheadHistory.from_rows(frame).inputs([day])
        self.assertEqual(list(inputs.columns), input_columns())
        self.assertEqual(list(inputs.index), list(pd.date_range(day, periods=24, freq="h")))
        for hour in (0, 7, 23):
            row, when = inputs.loc[day + pd.Timedelta(hours=hour)], day + pd.Timedelta(hours=hour)
            expected = {"hour": hour, "day": 0, "month": 1, "is_weekend": 0, "is_holiday": 1}
            for back in (1, 2, 3, 7, 14):
                expected[f"traffic_volume_lag_{24 * back}h"] = traffic[when - back * DAY]
            expected["traffic_volume_same_hour_mean_7d"] = np.mean([traffic[when - back * DAY] for back in range(1, 8)])
            for hours in (1, 2, 3):
                expected[f"traffic_volume_{hours}h_before_day"] = traffic[day - pd.Timedelta(hours=hours)]
            expected["traffic_volume_mean_24h_before_day"] = traffic[day - DAY:day - pd.Timedelta(hours=1)].mean()
            expected["traffic_volume_mean_168h_before_day"] = traffic[day - 7 * DAY:day - pd.Timedelta(hours=1)].mean()
            for name in TRAFFIC.numeric_feature_columns:
                expected[f"{name}_last_before_day"] = weather.loc[day - pd.Timedelta(hours=1), name]
                expected[f"{name}_mean_24h_before_day"] = weather.loc[day - DAY:day - pd.Timedelta(hours=1), name].mean()
            self.assertEqual(set(expected), set(inputs.columns))
            for name, value in expected.items():
                self.assertAlmostEqual(row[name], value, places=9, msg=f"{name} at {when}")

    def test_the_names_follow_the_problem(self):
        names = input_columns(BIKE_RENTALS)
        self.assertIn("rentals_lag_168h", names)
        self.assertIn("feels_like_temperature_last_before_day", names)
        self.assertFalse([name for name in names if name.startswith("traffic")])
        self.assertEqual(len(names), 16 + 2 * len(BIKE_RENTALS.numeric_feature_columns))
        self.assertEqual(day_ahead.source_column("feels_like_temperature_mean_24h_before_day", BIKE_RENTALS),
                         "feels_like_temperature")
        self.assertEqual(day_ahead.source_column("rentals_mean_24h_before_day", BIKE_RENTALS),
                         "rentals_mean_24h_before_day")
        self.assertTrue(day_ahead.is_past_target("rentals_mean_24h_before_day", BIKE_RENTALS))
        self.assertFalse(day_ahead.is_past_target("feels_like_temperature_last_before_day", BIKE_RENTALS))
        self.assertFalse(day_ahead.is_past_target("rentals_lag_24h", TRAFFIC))


class TrainingAndServingTests(unittest.TestCase):
    def test_training_rows_are_the_rows_a_forecast_is_made_from(self):
        frame = dataset()
        history = DayAheadHistory.from_rows(frame)
        rows = history.training_rows().set_index("date_time")
        self.assertEqual(list(rows.columns), ["traffic_volume", *input_columns()])
        self.assertEqual(rows.index[0], pd.Timestamp("2026-01-15"))   # 14 days of history come first
        self.assertEqual(len(rows), 26 * 24)
        for day in ("2026-01-15", "2026-02-09"):
            forecast = history.forecast(SameHourYesterday(), day)
            replay = history.replay(SameHourYesterday(), [day])
            pd.testing.assert_frame_equal(forecast, replay)
            trained_on = rows.loc[forecast.index, input_columns()]
            pd.testing.assert_frame_equal(trained_on, forecast[input_columns()], check_names=False, check_freq=False)

    def test_later_days_look_back_on_the_forecast_not_on_the_recorded_traffic(self):
        frame, origin = dataset(), pd.Timestamp("2026-01-25")
        history = DayAheadHistory.from_rows(frame)
        week = history.forecast(SameHourYesterday(), origin, days=7)
        self.assertEqual(len(week), 7 * 24)
        yesterday = history.target[(origin - history.days[0]).days - 1]
        # "Same hour yesterday" repeated: every day forecasts the last recorded day again.
        np.testing.assert_allclose(week["forecast"].to_numpy().reshape(7, 24), np.tile(yesterday, (7, 1)))
        last = week.loc["2026-01-31"]
        self.assertEqual(last["traffic_volume_lag_168h"].tolist(), history.target[(origin - history.days[0]).days - 1].tolist())
        for name in TRAFFIC.numeric_feature_columns:   # tomorrow's weather is not known either
            self.assertEqual(week[f"{name}_last_before_day"].nunique(), 1)
        self.assertEqual(week["day"].iloc[::24].tolist(), [6, 0, 1, 2, 3, 4, 5])
        # The same week with nothing recorded after its start.
        cut = DayAheadHistory.from_rows(frame[pd.to_datetime(frame["date_time"]) < origin])
        pd.testing.assert_frame_equal(cut.forecast(SameHourYesterday(), origin, days=7), week, check_freq=False)

    def test_after_a_week_each_weekday_looks_back_on_the_first_week_again(self):
        frame, origin = dataset(), pd.Timestamp("2026-01-25")
        frame.loc[at(frame, "2026-02-03 00:00"), "is_holiday"] = "Holiday"   # the tenth day
        history = DayAheadHistory.from_rows(frame)
        month = history.forecast(SameHourYesterday(), origin, days=30)
        self.assertEqual(len(month), 30 * 24)
        past = [name for name in input_columns() if day_ahead.is_past_target(name)]
        for ahead in range(7, 30):
            day, same_weekday = (month.iloc[24 * k:24 * (k + 1)] for k in (ahead, ahead % 7))
            np.testing.assert_array_equal(day[past].to_numpy(), same_weekday[past].to_numpy())
            self.assertEqual(set(day["day"]), set(same_weekday["day"]))
            np.testing.assert_array_equal(day["forecast"].to_numpy(), same_weekday["forecast"].to_numpy())
        # The calendar is the day's own.
        self.assertEqual(month["month"].iloc[::24].tolist(), [1] * 7 + [2] * 23)
        self.assertEqual([str(when.date()) for when in month.index[month["is_holiday"] == 1].normalize().unique()],
                         ["2026-02-03"])
        pd.testing.assert_frame_equal(month.iloc[:7 * 24], history.forecast(SameHourYesterday(), origin, days=7))

    def test_replay_starts_every_day_again_from_the_recorded_traffic(self):
        history = DayAheadHistory.from_rows(dataset())
        days = pd.to_datetime(["2026-01-25 05:00", "2026-01-25 18:00", "2026-01-27 01:00"])
        replay = history.replay(SameHourYesterday(), days)
        self.assertEqual(sorted({str(when.date()) for when in replay.index}), ["2026-01-25", "2026-01-27"])
        first = (pd.Timestamp("2026-01-27") - history.days[0]).days
        self.assertEqual(replay.loc["2026-01-27", "forecast"].tolist(), history.target[first - 1].tolist())

    def test_forecasts_stay_within_the_limits_of_the_target(self):
        class Negative(SameHourYesterday):
            def predict(self, rows):
                return np.full((len(rows), 1), -5.0)   # some libraries return a column
        history = DayAheadHistory.from_rows(dataset())
        self.assertEqual(set(history.forecast(Negative(), "2026-01-20", days=2)["forecast"]), {0.0})

    def test_a_model_with_other_inputs_is_refused(self):
        class Other(SameHourYesterday):
            feature_names_in_ = np.array(["hour", "temperature"])
        with self.assertRaisesRegex(ValueError, "temperature"):
            DayAheadHistory.from_rows(dataset()).forecast(Other(), "2026-01-20")


class IncompleteDataTests(unittest.TestCase):
    def test_a_missing_hour_is_filled_from_the_past_and_never_trained_on(self):
        frame = dataset()
        gap = at(frame, "2026-01-24 10:00")
        history = DayAheadHistory.from_rows(frame.drop(index=[gap, gap + 1]))
        inputs = history.inputs(["2026-01-25"])
        self.assertFalse(inputs.isna().any().any())
        rows = history.training_rows()
        self.assertNotIn(pd.Timestamp("2026-01-24 10:00"), set(rows["date_time"]))
        self.assertIn(pd.Timestamp("2026-01-24 12:00"), set(rows["date_time"]))
        # The filled value does not depend on what is recorded afterwards.
        later = frame.drop(index=[gap, gap + 1]).copy()
        later.loc[later.index > gap, "traffic_volume"] = 1.0
        position = (pd.Timestamp("2026-01-24") - history.days[0]).days
        self.assertEqual(DayAheadHistory.from_rows(later).target[position, 10], history.target[position, 10])

    def test_repeated_hours_count_once_with_their_mean(self):
        frame = dataset()
        row = at(frame, "2026-01-24 23:00")
        twice = pd.concat([frame, frame.loc[[row]].assign(traffic_volume=frame.loc[row, "traffic_volume"] + 10)])
        inputs = DayAheadHistory.from_rows(twice).inputs(["2026-01-25"])
        self.assertEqual(inputs["traffic_volume_1h_before_day"].iloc[0], frame.loc[row, "traffic_volume"] + 5)
        self.assertEqual(len(DayAheadHistory.from_rows(twice).training_rows()), 26 * 24)

    def test_rows_in_any_order_give_the_same_inputs(self):
        frame = dataset()
        pd.testing.assert_frame_equal(DayAheadHistory.from_rows(frame.iloc[::-1]).inputs(["2026-02-01"]),
                                      DayAheadHistory.from_rows(frame).inputs(["2026-02-01"]))

    def test_a_holiday_is_the_day_whose_first_hour_is_named(self):
        frame = dataset()
        # One dataset names every hour of the day, another only 00:00. Glasgow is recorded in UTC:
        # in summer the evening before (23:00) already carries the name of the next local day.
        frame.loc[at(frame, "2026-01-26 00:00"), "is_holiday"] = "Holiday"
        frame.loc[at(frame, "2026-01-28 23:00"), "is_holiday"] = "Next day"
        inputs = DayAheadHistory.from_rows(frame).inputs(pd.date_range("2026-01-25", "2026-01-29"))
        flagged = inputs[inputs["is_holiday"] == 1]
        self.assertEqual({str(when.date()) for when in flagged.index}, {"2026-01-26"})
        self.assertEqual(len(flagged), 24)

    def test_the_day_after_the_data_can_be_forecast_and_the_next_one_cannot(self):
        history = DayAheadHistory.from_rows(dataset(days=40))   # ends 2026-02-09 23:00
        self.assertEqual(len(history.forecast(SameHourYesterday(), "2026-02-10", days=3)), 72)
        for day in ("2026-02-11", "2026-01-14", "2025-06-01"):
            with self.subTest(day), self.assertRaisesRegex(NotEnoughHistoryError, "14 days before it"):
                history.forecast(SameHourYesterday(), day)

    def test_history_starts_with_the_first_recorded_target(self):
        frame = dataset()
        frame.loc[:at(frame, "2026-01-05 12:00"), "traffic_volume"] = np.nan
        history = DayAheadHistory.from_rows(frame)
        # The first complete day with a target is 06/01, so forecasts start 14 days later.
        with self.assertRaises(NotEnoughHistoryError):
            history.inputs(["2026-01-19"])
        self.assertFalse(history.inputs(["2026-01-20"]).isna().any().any())
        self.assertEqual(history.training_rows()["date_time"].min(), pd.Timestamp("2026-01-20"))
        frame["traffic_volume"] = np.nan
        with self.assertRaisesRegex(NotEnoughHistoryError, "no recorded traffic_volume"):
            DayAheadHistory.from_rows(frame)


if __name__ == "__main__":
    unittest.main()
