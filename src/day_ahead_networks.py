"""LSTM and GRU that forecast a whole day at its 00:00, like the trees (experiment E11).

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

import numpy as np
import pandas as pd

from src.day_ahead_features import HOURS, input_columns
from src.problem_profiles import HOLIDAY_COLUMN

ONE_HOT = {"hour": 24, "day": 7}     # one switch per hour of the day and per weekday
CALENDAR = (*ONE_HOT, "month", "is_weekend", HOLIDAY_COLUMN)
SMALLEST_LEVEL = 0.05                # of the usual level: a closed road must not divide by zero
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


def learn_scales(values: np.ndarray, names: list[str], target: np.ndarray, inputs, level: str) -> dict:
    """What the training days say about size. Plain numbers: the server needs no class of ours to read them.

    Past values and the target are divided by the level of the last 7 days (``level``, always one of
    the inputs). The network then learns the shape of a day, and when a road becomes busier or quieter
    than anything it has learned, its forecasts move along.
    """
    scales = {"inputs": list(inputs), "names": list(names), "level": level,
              "usual_level": float(np.nanmean(target)) or 1.0,
              "mean": [0.0] * len(names), "spread": [1.0] * len(names)}
    steps, size = scaled_steps(values, scales)
    for position, name in enumerate(names):
        if name not in CALENDAR:
            scales["mean"][position], scales["spread"][position] = _mean_and_spread(steps[..., position])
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
    is_level = np.array([name == scales["level"] for name in names], dtype=np.float32)
    level = ops.maximum(values[..., names.index(scales["level"])][..., None], SMALLEST_LEVEL * scales["usual_level"])
    steps = (values * calendar + values / level * (1 - calendar - is_level)
             + ops.log(level / scales["usual_level"]) * is_level)
    return (steps - np.array(scales["mean"], dtype=np.float32)) / np.array(scales["spread"], dtype=np.float32), level


def forecasts(answers, level, scales):
    """The answers of the network in the units of the target."""
    return (answers * scales["target_spread"] + scales["target_mean"]) * level


class DayAheadNetwork:
    """A loaded LSTM or GRU and its scales, used like a tree: 24 rows per day in, 24 forecasts out."""

    def __init__(self, model, scales: dict):
        self.model, self.scales = model, scales

    @property
    def feature_names_in_(self) -> list[str]:
        return self.scales["inputs"]

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        values, _names = day_values(rows, self.scales["inputs"])
        steps, level = scaled_steps(values, self.scales)
        # training=False keeps dropout off; the batches bound the memory of a long replay.
        answers = [np.asarray(self.model(steps[start:start + BATCH_DAYS].astype(np.float32), training=False))
                   for start in range(0, len(steps), BATCH_DAYS)]
        return forecasts(np.concatenate(answers), level, self.scales).reshape(-1)
