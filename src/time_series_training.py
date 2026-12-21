from src.regression_metrics import calculate_regression_metrics
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models import build_autoregressive_model
from src.problem_profiles import DEFAULT_PROFILE, HOLIDAY_COLUMN
from src.time_series_preprocess import TIME_COLUMN


DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VALIDATION_RATIO = 0.15
DEFAULT_RANDOM_STATE = 42

def _resolve(problem):
    return DEFAULT_PROFILE if problem is None else problem


def categorical_columns(problem=None):
    """Text inputs of the lag trees: the holiday name and every text input of the profile."""
    return [HOLIDAY_COLUMN, *_resolve(problem).categorical_features]


def baseline_columns(problem=None):
    problem = _resolve(problem)
    return {
        "NaiveLag1Hour": problem.lag_column(1),
        "NaiveLag24Hours": problem.lag_column(24),
        "NaiveLag168Hours": problem.lag_column(168),
    }


# The traffic profile's values, kept for callers written before profiles.
CATEGORICAL_COLUMNS = categorical_columns()

BASELINE_COLUMNS = baseline_columns()


def validate_feature_data(dataframe, problem=None):
    """Kiểm tra các cột tối thiểu của bảng feature time series."""
    required_columns = {
        TIME_COLUMN,
        _resolve(problem).target_column,
        *categorical_columns(problem),
        *baseline_columns(problem).values(),
    }
    missing_columns = sorted(required_columns - set(dataframe.columns))
    if missing_columns:
        raise ValueError(
            "Dữ liệu feature thiếu các cột: "
            + ", ".join(missing_columns)
        )
    if dataframe.empty:
        raise ValueError("Dữ liệu feature đang rỗng.")


def prepare_feature_data(dataframe, problem=None):
    """Parse thời gian, sắp xếp và loại lỗi dữ liệu nghiêm trọng."""
    target_column = _resolve(problem).target_column
    validate_feature_data(dataframe, problem)
    result = dataframe.copy()
    result[TIME_COLUMN] = pd.to_datetime(
        result[TIME_COLUMN],
        errors="raise",
    )
    result = result.replace({pd.NA: np.nan})
    result = result.sort_values(TIME_COLUMN).reset_index(drop=True)

    if result[TIME_COLUMN].duplicated().any():
        raise ValueError("Dữ liệu feature có date_time bị trùng.")
    if result[target_column].isna().any():
        raise ValueError(f"Target {target_column} có giá trị thiếu.")
    return result


def split_time_series_data(
    dataframe,
    train_ratio=DEFAULT_TRAIN_RATIO,
    validation_ratio=DEFAULT_VALIDATION_RATIO,
):
    """
    Hàm chia tỷ lệ cũ, chỉ giữ để tương thích với test/module tiện ích.

    Pipeline chính hiện dùng các mốc ngày cố định trong time_series_splits.py.
    """
    if train_ratio <= 0 or validation_ratio <= 0:
        raise ValueError("Tỉ lệ train và validation phải lớn hơn 0.")
    if train_ratio + validation_ratio >= 1:
        raise ValueError(
            "Tổng tỉ lệ train và validation phải nhỏ hơn 1."
        )

    ordered = prepare_feature_data(dataframe)
    row_count = len(ordered)
    train_end = int(row_count * train_ratio)
    validation_end = train_end + int(
        row_count * validation_ratio
    )
    if train_end < 2 or validation_end >= row_count:
        raise ValueError("Dữ liệu quá ít để chia thành ba tập.")

    train_df = ordered.iloc[:train_end].copy()
    validation_df = ordered.iloc[
        train_end:validation_end
    ].copy()
    test_df = ordered.iloc[validation_end:].copy()
    if validation_df.empty or test_df.empty:
        raise ValueError("Validation hoặc test đang rỗng.")
    return train_df, validation_df, test_df


def split_features_and_target(dataframe, problem=None):
    """Tách timestamp, feature X và target y."""
    target_column = _resolve(problem).target_column
    timestamps = dataframe[TIME_COLUMN].copy()
    target = dataframe[target_column].astype(float).copy()
    features = dataframe.drop(
        columns=[TIME_COLUMN, target_column]
    ).copy()
    return features, target, timestamps


def build_preprocessor(feature_columns, problem=None):
    """Tạo encoder/scaler; chúng chỉ được fit khi pipeline.fit(train)."""
    text_columns = [
        column
        for column in categorical_columns(problem)
        if column in feature_columns
    ]
    numeric_columns = [
        column
        for column in feature_columns
        if column not in text_columns
    ]

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="None",
                ),
            ),
            (
                "one_hot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                categorical_pipeline,
                text_columns,
            ),
            ("numeric", numeric_pipeline, numeric_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")


def build_training_pipeline(
    model_name,
    feature_columns,
    random_state=DEFAULT_RANDOM_STATE,
    problem=None,
):
    """Đóng gói preprocessing và model autoregressive trong một artifact."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_columns, problem)),
            (
                "model",
                build_autoregressive_model(
                    model_name,
                    random_state,
                ),
            ),
        ]
    )




def evaluate_baselines(dataframe, problem=None):
    """Đo các quy tắc lag đơn giản để kiểm tra model có thực sự tốt hơn."""
    return {
        baseline_name: calculate_regression_metrics(
            dataframe[_resolve(problem).target_column],
            dataframe[column],
        )
        for baseline_name, column in baseline_columns(problem).items()
    }
