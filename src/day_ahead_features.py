"""Inputs of every model: what is known at 00:00 of the day being forecast (experiments E10 and E11).

A day is forecast in one go, from its own 00:00. Each row describes one hour of that day with

  - its calendar, known in advance: hour, weekday, month, weekend, holiday;
  - past values of the target: the same hour 1, 2, 3, 7 and 14 days earlier, its mean over
    the last 7 days, the last three hours before 00:00, and the means of the last 24 hours
    and of the last 7 days.

Nothing measured on the day itself is an input, because nobody has it when the forecast is
made. ``_rows`` is the only place that computes inputs and it only receives the days before.
The weather of the day before was measured too and left out: it did not lower the error.

Training, forecasts and Model Quality all build their rows here, so a model always meets the
inputs it was trained on. Later days are forecast one after the other: the forecast of a day
takes the place of the traffic nobody has seen yet. This stops after a week, because forecasts
made from forecasts drift away: a later day looks back on the same days as its weekday in the
first week.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from src.problem_profiles import DEFAULT_PROFILE, HOLIDAY_COLUMN, TIME_COLUMN, ProblemProfile
from src.time_series_features import build_causal_target_series

HOURS = 24
HISTORY_DAYS = 14             # the oldest day an input reads
LAG_DAYS = (1, 2, 3, 7, 14)
LAST_HOURS = (1, 2, 3)


class NotEnoughHistoryError(ValueError):
    """The data starts less than HISTORY_DAYS days before the day to forecast."""


def input_columns(profile: ProblemProfile | None = None) -> list[str]:
    """Every input, in the order the model is trained on."""
    profile = profile or DEFAULT_PROFILE
    return list(_rows(profile, pd.DatetimeIndex(["2000-01-01"]), [0], np.zeros((1, HISTORY_DAYS, HOURS))).columns)


def is_past_target(name: str, profile: ProblemProfile | None = None) -> bool:
    """Whether an input is a past value of the target, or a mean of past values."""
    return name in _past_target_columns(profile or DEFAULT_PROFILE)


@lru_cache(maxsize=16)
def _past_target_columns(profile: ProblemProfile) -> frozenset[str]:
    return frozenset(name for name in input_columns(profile) if name.startswith(profile.target_column + "_"))


def _rows(profile, days, holiday, past) -> pd.DataFrame:
    """The 24 rows of each day.

    ``past`` (days, HISTORY_DAYS, 24) is the target on the days before each day, latest day
    last. No argument holds a value measured on the days themselves.
    """
    def every_hour(per_day):
        return np.repeat(np.asarray(per_day), HOURS)

    target, week = profile.target_column, past[:, -7:, :]
    columns = {
        "hour": np.tile(np.arange(HOURS), len(days)),
        "day": every_hour(days.dayofweek),
        "month": every_hour(days.month),
        "is_weekend": every_hour((days.dayofweek >= 5).astype(int)),
        HOLIDAY_COLUMN: every_hour(holiday),
    }
    for back in LAG_DAYS:
        columns[profile.lag_column(HOURS * back)] = past[:, -back, :].reshape(-1)
    columns[f"{target}_same_hour_mean_7d"] = week.mean(axis=1).reshape(-1)
    for hours in LAST_HOURS:
        columns[f"{target}_{hours}h_before_day"] = every_hour(past[:, -1, HOURS - hours])
    columns[f"{target}_mean_24h_before_day"] = every_hour(past[:, -1, :].mean(axis=1))
    columns[f"{target}_mean_168h_before_day"] = every_hour(week.mean(axis=(1, 2)))
    return pd.DataFrame(columns, dtype="float64")


@dataclass(frozen=True)
class DayAheadHistory:
    """A dataset as one row per day and one column per hour.

    ``target`` has no holes after the first recorded hour: a missing hour is filled from
    earlier hours only, so the days before a forecast are the same whether or not later data
    exists. ``actual`` keeps the target as recorded (NaN when it is missing).
    """

    profile: ProblemProfile
    days: pd.DatetimeIndex
    actual: np.ndarray      # (days, 24)
    target: np.ndarray      # (days, 24)
    holiday: np.ndarray     # (days,) 1 when the day's first recorded hour names a holiday

    @classmethod
    def from_rows(cls, rows: pd.DataFrame, profile: ProblemProfile | None = None) -> "DayAheadHistory":
        profile = profile or DEFAULT_PROFILE
        frame = pd.DataFrame({
            profile.target_column: pd.to_numeric(rows[profile.target_column], errors="coerce").astype("float64"),
            HOLIDAY_COLUMN: rows[HOLIDAY_COLUMN].notna().astype(int),
        })
        # Repeated hours become one hour with their mean, as everywhere else in the system.
        hour = pd.to_datetime(rows[TIME_COLUMN], errors="raise").dt.floor("h")
        recorded = frame.groupby(hour.to_numpy()).mean()
        known = recorded.index[recorded[profile.target_column].notna()]
        if known.empty:
            raise NotEnoughHistoryError(f"The data has no recorded {profile.target_column}.")

        grid = pd.date_range(recorded.index[0].normalize(), recorded.index[-1].normalize() + pd.Timedelta(hours=23),
                             freq="h", name=TIME_COLUMN)
        hourly = recorded.reindex(grid)
        actual = hourly[profile.target_column]
        filled = pd.Series(np.nan, index=grid)
        since = hourly.loc[known[0]:, [profile.target_column]]
        filled.loc[known[0]:] = build_causal_target_series(
            since.assign(target_observed=since[profile.target_column].notna()), profile)

        days = grid[::HOURS]
        # A holiday names its first hour in every dataset, some name only that one.
        named = recorded[HOLIDAY_COLUMN].groupby(recorded.index.normalize()).first() > 0
        return cls(
            profile=profile, days=days,
            actual=actual.to_numpy().reshape(-1, HOURS),
            target=filled.to_numpy().reshape(-1, HOURS),
            holiday=named.reindex(days, fill_value=False).to_numpy(dtype=int),
        )

    @property
    def _first(self) -> int:
        """Row of the first day with HISTORY_DAYS complete days before it (only the oldest rows have holes)."""
        return int(np.isnan(self.target).any(axis=1).sum()) + HISTORY_DAYS

    def _position(self, day) -> int:
        """Row of a day. The day right after the data counts too: a forecast needs only the days before."""
        position = (pd.Timestamp(day).normalize() - self.days[0]).days
        if not self._first <= position <= len(self.days):
            raise NotEnoughHistoryError(
                f"Forecasting {pd.Timestamp(day).date()} needs the {HISTORY_DAYS} days before it; "
                f"the data covers {self.days[0].date()} to {self.days[-1].date()}.")
        return position

    def inputs(self, days) -> pd.DataFrame:
        """The inputs of every hour of ``days``, each day seen from its own 00:00; indexed by hour."""
        days = pd.DatetimeIndex(days).normalize().unique()
        return self._inputs_at(np.array([self._position(day) for day in days], dtype=int), days)

    def _inputs_at(self, positions, days) -> pd.DataFrame:
        before = positions[:, None] - np.arange(HISTORY_DAYS, 0, -1)
        holiday = np.append(self.holiday, 0)[positions]   # no holiday name exists for the day after the data
        return _rows(self.profile, days, holiday, self.target[before]).set_index(_hours_of(days))

    def training_days(self) -> pd.DataFrame:
        """Every hour of every day with complete inputs, by time: the time, the target (NaN when nothing
        was recorded), then the inputs. LSTM and GRU read whole days."""
        positions = np.arange(self._first, len(self.days))
        rows = self._inputs_at(positions, self.days[positions])
        rows.insert(0, self.profile.target_column, self.actual[positions].reshape(-1))
        return rows.rename_axis(TIME_COLUMN).reset_index()

    def training_rows(self) -> pd.DataFrame:
        """The recorded hours of ``training_days``: what the trees learn, and what every model is scored on."""
        return self.training_days().dropna().reset_index(drop=True)

    def replay(self, model, days) -> pd.DataFrame:
        """The inputs and the ``forecast`` of every hour of ``days``, each day forecast at its own 00:00."""
        return self._predict(model, self.inputs(days))

    def forecast(self, model, origin, days: int = 1) -> pd.DataFrame:
        """Inputs and ``forecast`` of ``days`` days in a row, all forecast at 00:00 of ``origin``.

        Nothing from that moment on is read, except which of those days are holidays.
        """
        position = self._position(origin)
        dates = pd.date_range(pd.Timestamp(origin).normalize(), periods=days, freq="D")
        holiday = np.append(self.holiday, np.zeros(days, dtype=int))[position:position + days]

        def predict(ahead, past):
            rows = _rows(self.profile, dates[ahead], holiday[ahead], np.stack(past))
            return self._predict(model, rows.set_index(_hours_of(dates[ahead])))

        # What each weekday of the first week looks back on: the day before it is a forecast.
        past, forecasts = [self.target[position - HISTORY_DAYS:position]], []
        for ahead in range(min(days, 7)):
            forecasts.append(predict([ahead], [past[ahead]]))
            past.append(np.vstack([past[ahead][1:], forecasts[-1]["forecast"].to_numpy()]))
        if days > 7:
            later = np.arange(7, days)
            forecasts.append(predict(later, [past[ahead % 7] for ahead in later]))
        return pd.concat(forecasts)

    def _predict(self, model, rows) -> pd.DataFrame:
        expected = list(model.feature_names_in_)
        unknown = [name for name in expected if name not in rows]
        if unknown:
            raise ValueError(f"The model expects inputs that are not computed here: {', '.join(unknown)}.")
        values = np.asarray(model.predict(rows[expected]), dtype=float).reshape(-1)
        return rows.assign(forecast=[self.profile.bound_target(value) for value in values])


def _hours_of(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return days.repeat(HOURS) + pd.to_timedelta(np.tile(np.arange(HOURS), len(days)), unit="h")
