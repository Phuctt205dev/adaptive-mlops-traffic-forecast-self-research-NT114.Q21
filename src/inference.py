# src/inference.py
"""Serving-side feature preparation for legacy (non-lag) tabular models.

The encoding must match training exactly. ``preprocess`` one-hot encodes ``weather_type``
with ``drop_first=True`` on the *training set*, so the model knows one indicator column
per category except the training baseline. Encoding a serving batch with
``drop_first=True`` would drop whichever category happens to sort first *in the batch*,
so a batch without the baseline loses a real category (its column silently became 0).

Serving therefore encodes every category (``drop_first=False``) and aligns to the
model's trained columns: the baseline indicator is not a model feature and is dropped by
the alignment, every other category keeps its real value, and categories the batch does
not contain are 0, exactly as in training.
"""
import re

import pandas as pd

from src.preprocess import preprocess
from src.problem_profiles import DEFAULT_PROFILE, TIME_COLUMN


class MissingFeatureError(ValueError):
    """A serving row lacks a value the model needs (it used to be dropped silently)."""

    def __init__(self, columns, rows):
        self.columns = list(columns)
        self.rows = list(rows)
        super().__init__(
            "Missing model input values in "
            + ", ".join(self.columns)
            + f" for {len(self.rows)} row(s)."
        )


def stored_name(column: str) -> str:
    """The name LightGBM keeps for an input column: it replaces whitespace with "_".

    One-hot columns carry category names, and bike rentals has categories with spaces
    ("Heavy rain or snow", 21/12/2026). A LightGBM model trained on
    ``weather_situation_Heavy rain or snow`` lists ``weather_situation_Heavy_rain_or_snow``
    in ``feature_names_in_``.
    """
    return re.sub(r"\s", "_", str(column))


def match_model_names(columns, model_columns) -> dict:
    """Renames that give encoded columns the names a model stored for them.

    Only a column the model does not know, whose stored form the model does know, is
    renamed. Names without whitespace (every traffic column) are never touched.
    Without this, reindexing to the model's columns filled such a column with 0, so a
    LightGBM bike model would have seen every rainy hour as dry.
    """
    wanted = set(model_columns)
    return {column: stored_name(column) for column in columns
            if column not in wanted and stored_name(column) != column and stored_name(column) in wanted}


def _model_columns(model):
    columns = getattr(model, "feature_names_in_", None)
    if columns is None:
        raise ValueError("Model does not expose feature_names_in_.")
    return list(columns)


def prepare_frame(raw_rows, model, profile=None) -> pd.DataFrame:
    """Encode serving rows like training and align them to the model's features.

    Returns one feature row per input row, in input order. Raises
    :class:`MissingFeatureError` when a model feature is missing instead of dropping
    the row.
    """
    profile = DEFAULT_PROFILE if profile is None else profile
    df = pd.DataFrame(list(raw_rows))
    # preprocess() expects the target column; it is dropped again below.
    df[profile.target_column] = 0
    df = preprocess(df, drop_first=False, dropna=False, profile=profile)
    features = df.drop([profile.target_column, TIME_COLUMN], axis=1)
    model_columns = _model_columns(model)
    features = features.rename(columns=match_model_names(features.columns, model_columns))
    features = features.reindex(columns=model_columns, fill_value=0)
    missing = features.isna()
    if missing.to_numpy().any():
        raise MissingFeatureError(
            [column for column in features.columns if missing[column].any()],
            [int(position) for position in missing.any(axis=1).to_numpy().nonzero()[0]],
        )
    return features


def prepare_input(raw_input, model, profile=None) -> pd.DataFrame:
    """One serving row, encoded and aligned to the model's trained features."""
    return prepare_frame([raw_input], model, profile)
