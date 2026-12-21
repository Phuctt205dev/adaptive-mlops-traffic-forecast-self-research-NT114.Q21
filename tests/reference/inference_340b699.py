# Frozen copy of src/inference.py at master 340b699, before problem profiles (21/12/2026).
# Do not edit: tests/test_problem_profile_equivalence.py compares the new code with it.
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
import pandas as pd

from tests.reference.preprocess_340b699 import preprocess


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


def _model_columns(model):
    columns = getattr(model, "feature_names_in_", None)
    if columns is None:
        raise ValueError("Model does not expose feature_names_in_.")
    return list(columns)


def prepare_frame(raw_rows, model) -> pd.DataFrame:
    """Encode serving rows like training and align them to the model's features.

    Returns one feature row per input row, in input order. Raises
    :class:`MissingFeatureError` when a model feature is missing instead of dropping
    the row.
    """
    df = pd.DataFrame(list(raw_rows))
    # preprocess() expects the target column; it is dropped again below.
    df["traffic_volume"] = 0
    df = preprocess(df, drop_first=False, dropna=False)
    features = df.drop(["traffic_volume", "date_time"], axis=1)
    features = features.reindex(columns=_model_columns(model), fill_value=0)
    missing = features.isna()
    if missing.to_numpy().any():
        raise MissingFeatureError(
            [column for column in features.columns if missing[column].any()],
            [int(position) for position in missing.any(axis=1).to_numpy().nonzero()[0]],
        )
    return features


def prepare_input(raw_input, model) -> pd.DataFrame:
    """One serving row, encoded and aligned to the model's trained features."""
    return prepare_frame([raw_input], model)
