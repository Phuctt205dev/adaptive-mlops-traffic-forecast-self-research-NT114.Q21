"""Transform saved neural preprocessors; never fit or write artifacts."""
import numpy as np
from src.problem_profiles import DEFAULT_PROFILE
from src.time_series_features import add_calendar_features,build_causal_target_series,merge_hourly_with_audit

_CALENDAR_SEQUENCE_COLUMNS = [
    "is_holiday_binary",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
]


def _resolve(profile):
    return DEFAULT_PROFILE if profile is None else profile


def sequence_numeric_columns(profile=None):
    """Numeric inputs of every hour in an LSTM/GRU window, in the order the scaler learns them."""
    profile = _resolve(profile)
    return [
        *profile.numeric_feature_columns,
        profile.history_value_column,
        profile.history_observed_column,
        *_CALENDAR_SEQUENCE_COLUMNS,
    ]


# The traffic profile's values, kept for callers written before profiles.
SEQUENCE_NUMERIC_COLUMNS = sequence_numeric_columns()

SEQUENCE_CATEGORICAL_COLUMN = DEFAULT_PROFILE.encoded_categorical


def prepare_sequence_source(hourly_df, audit_df, profile=None):
    """Tạo bảng liên tục, causal và chỉ gồm feature biết được theo thời gian."""
    profile = _resolve(profile)
    merged = merge_hourly_with_audit(hourly_df, audit_df, profile)
    source = add_calendar_features(merged)

    # Không dùng target suy luận offline làm lịch sử cho LSTM.
    source[profile.history_value_column] = build_causal_target_series(
        source,
        profile,
    )
    source[profile.history_observed_column] = (
        source["target_observed"].astype(int)
    )
    categorical = profile.encoded_categorical
    source[categorical] = (
        source[categorical]
        .fillna("Unknown")
        .astype(str)
    )
    return source


def transform_sequence_source(source_df, preprocessors):
    """Áp dụng đúng scaler/encoder đã học từ train cho toàn bộ timeline.

    The column names come from the saved preprocessors; preprocessors saved before
    problem profiles lack them and are traffic.
    """
    numeric_columns = preprocessors.get("numeric_feature_names") or SEQUENCE_NUMERIC_COLUMNS
    categorical = preprocessors.get("categorical_column") or SEQUENCE_CATEGORICAL_COLUMN
    numeric_values = preprocessors["feature_scaler"].transform(
        source_df[
            numeric_columns
        ].to_numpy(dtype=float)
    ).astype(np.float32)
    # "weather_encoder" is the saved key of the encoder of profile.encoded_categorical.
    weather_values = preprocessors["weather_encoder"].transform(
        source_df[[categorical]]
    ).astype(np.float32)
    values = np.concatenate(
        [numeric_values, weather_values],
        axis=1,
    )
    indices = preprocessors.get("selected_feature_indices")
    if indices is not None:
        if (not isinstance(indices, list) or not indices or len(indices) != len(set(indices))
                or any(type(i) is not int or i < 0 or i >= values.shape[1] for i in indices)
                or len(indices) != len(preprocessors["sequence_feature_names"])):
            raise ValueError("Invalid saved sequence feature selection.")
        values = values[:, indices]
    return values
