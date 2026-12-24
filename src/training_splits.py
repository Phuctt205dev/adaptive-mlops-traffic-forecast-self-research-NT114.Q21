"""Which hours a model learns and which hours score it: one rule for the trees, LSTM and GRU."""
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.preprocess import split_data


def split_window(rows, final_test_ratio, day_ahead):
    """The development hours, the final test and both together, by time.

    A day-ahead model forecasts a whole day at its 00:00, when the hours of that day are not
    known yet. The first test day therefore starts the gap: its earlier hours are not learned.
    """
    train, validation, test = split_data(rows, final_test_ratio=final_test_ratio)
    development = pd.concat([train, validation], ignore_index=True).sort_values("date_time")
    window = pd.concat([development, test])
    if day_ahead:
        development = development[development["date_time"] < test["date_time"].min().normalize()]
    return development, test, window


def cv_folds(times, cv_splits, day_ahead):
    """Expanding folds as (training rows, validation rows) positions, with the same gap before a validation day."""
    times = pd.Series(times).reset_index(drop=True)
    folds = []
    for train, validation in TimeSeriesSplit(n_splits=cv_splits).split(times):
        if day_ahead:
            train = train[(times[train] < times[validation[0]].normalize()).to_numpy()]
        folds.append((train, validation))
    if not all(len(train) for train, _validation in folds):
        raise ValueError("The training window is too short for this many cross-validation folds.")
    return folds
