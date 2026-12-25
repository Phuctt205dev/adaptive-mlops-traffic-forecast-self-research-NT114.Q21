"""LSTM and GRU that forecast a whole day at its 00:00, like the trees (experiment E12).

A network gets the rows of src/day_ahead_features.py: the same inputs, known at the same
moment, as the trees. It reads the 24 rows of a day as one sequence, one step per hour, and
answers with the 24 forecasts of that day.

``DayAheadNetwork`` puts a saved network behind the interface of a saved tree: rows in,
forecasts out. Forecasts, Model Quality and the check after training all use it, so a network
always meets the numbers it was trained on. Nothing here imports TensorFlow, because the API
loads this module at startup; the caller brings the loaded network. The training is in
src/day_ahead_network_training.py.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from src.day_ahead_features import HOURS, input_columns
from src.problem_profiles import HOLIDAY_COLUMN

ONE_HOT = {"hour": 24, "day": 7}     # one switch per hour of the day and per weekday
CALENDAR = (*ONE_HOT, "month", "is_weekend", HOLIDAY_COLUMN)
SMALLEST_LEVEL = 0.05                # of the usual level: a closed road must not divide by zero
FAR_ABOVE_LEVEL = 3                  # times: a road that just reopened, see ordinary_days
BATCH_DAYS = 256


def level_column(profile=None) -> str:
    """The mean of the last 7 days: how busy the place is at the moment."""
    return input_columns(profile)[-1]


def day_values(rows: pd.DataFrame, inputs) -> tuple[np.ndarray, list[str]]:
    """The numbers of whole days before scaling, (days, 24, numbers), and the input behind each number."""
    if len(rows) == 0 or len(rows) % HOURS or (
            "hour" in rows and (rows["hour"].to_numpy().reshape(-1, HOURS) != np.arange(HOURS)).any()):
        raise ValueError("A network forecasts whole days: 24 rows each, from hour 0 to hour 23.")
    columns = []
    for name in inputs:
        values = rows[name].to_numpy(dtype=float)
        if name in ONE_HOT:
            columns += [(name, values == option) for option in range(ONE_HOT[name])]
        elif name == "month":
            angle = 2 * np.pi * (values - 1) / 12
            columns += [(name, np.sin(angle)), (name, np.cos(angle))]
        else:
            columns.append((name, values))
    values = np.stack([column for _name, column in columns], axis=-1).astype(float)
    if not np.isfinite(values).all():
        raise ValueError("The inputs of the network have holes.")
    return values.reshape(-1, HOURS, len(columns)), [name for name, _column in columns]


def ordinary_days(rows: pd.DataFrame, target: np.ndarray, level: str) -> np.ndarray:
    """Which training days can teach the shape of a day; False for the first days after a closure.

    The target is divided by the level of the last 7 days. When a road reopens, or a dead sensor
    that wrote zeros comes back, that level is close to nothing and those days look many times
    too busy. A few of them stretch the scale of the target so far that all other days look alike:
    after 14 days of zeros in a window of 6 months the error was 18.5% instead of 14.0% (E12).
    Each day is compared with what is usual for its weekday, because a road that is only busy on
    Sundays is ordinary.
    """
    mean = np.nanmean(target, axis=1)
    before = np.maximum(rows[level].to_numpy(dtype=float)[::HOURS], _lowest_level(target))
    size = pd.Series(mean / before)
    usual = size.groupby(rows["day"].to_numpy()[::HOURS]).transform("median").clip(lower=1)
    return (size <= FAR_ABOVE_LEVEL * usual).to_numpy()


def _lowest_level(target) -> float:
    return SMALLEST_LEVEL * (float(np.nanmean(target)) or 1.0)


def learn_scales(values: np.ndarray, names: list[str], target: np.ndarray, inputs, level: str) -> dict:
    """What the training days say about size. Plain numbers: the server needs no class of ours to read them.

    Past values and the target are divided by the level of the last 7 days (``level``, always one of
    the inputs). The network only learns the shape of a day: when a road becomes twice as busy, its
    forecasts double, whether or not it has ever been that busy.

    What a network answers to a number far from all it has learned is a matter of luck, so each
    number is also kept between its smallest and largest value of the training days. Trees do that by
    themselves. Without these two rules the error in the first months of the 2020 lockdown was 14% or
    26%, depending on the seed (E12).
    """
    scales = {"inputs": list(inputs), "names": list(names), "level": level,
              "lowest_level": _lowest_level(target),
              "mean": [0.0] * len(names), "spread": [1.0] * len(names),
              "smallest": [-np.inf] * len(names), "largest": [np.inf] * len(names)}
    steps, size = scaled_steps(values, scales)
    for position, name in enumerate(names):
        if name not in CALENDAR:
            scales["mean"][position], scales["spread"][position] = _mean_and_spread(steps[..., position])
    steps, _size = scaled_steps(values, scales)
    scales["smallest"], scales["largest"] = (edge(steps, axis=(0, 1)).tolist() for edge in (np.min, np.max))
    scales["target_mean"], scales["target_spread"] = _mean_and_spread(target / size[..., 0])
    return scales


def _mean_and_spread(values):
    spread = float(np.nanstd(values))
    return float(np.nanmean(values)), spread if spread > 1e-9 else 1.0


def scaled_steps(values, scales, ops=np):
    """The numbers the network reads, and the level each step was divided by.

    ``ops`` is numpy for training and forecasts, and keras.ops when SHAP explains a forecast, so
    the explained calculation is the served one.
    """
    names = scales["names"]
    calendar = np.array([name in CALENDAR for name in names], dtype=np.float32)
    mean, spread, smallest, largest = (np.array(scales[key], dtype=np.float32) for key in ("mean", "spread", "smallest", "largest"))
    level = ops.maximum(values[..., names.index(scales["level"])][..., None], scales["lowest_level"])
    steps = (values * calendar + values / level * (1 - calendar) - mean) / spread
    return ops.minimum(ops.maximum(steps, smallest), largest), level


def forecasts(answers, level, scales):
    """The answers of the network in the units of the target."""
    return (answers * scales["target_spread"] + scales["target_mean"]) * level


class DayAheadNetwork:
    """A loaded LSTM or GRU and its scales, used like a tree: 24 rows per day in, 24 forecasts out."""

    def __init__(self, model, scales: dict, forward=None):
        """``forward`` runs the network on one batch, when the caller has a faster way than calling it."""
        self.model, self.scales = model, scales
        # training=False keeps dropout off.
        self.forward = forward or partial(model, training=False)

    @property
    def feature_names_in_(self) -> list[str]:
        return self.scales["inputs"]

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        values, _names = day_values(rows, self.scales["inputs"])
        steps, level = scaled_steps(values, self.scales)
        # The batches bound the memory of a long replay.
        answers = [np.asarray(self.forward(steps[start:start + BATCH_DAYS].astype(np.float32)))
                   for start in range(0, len(steps), BATCH_DAYS)]
        return forecasts(np.concatenate(answers), level, self.scales).reshape(-1)
