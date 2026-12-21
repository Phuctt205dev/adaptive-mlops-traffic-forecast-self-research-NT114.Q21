# src/preprocess.py
import os

import pandas as pd
import numpy as np

from src.problem_profiles import DEFAULT_PROFILE, HOLIDAY_COLUMN
from src.training_configuration import final_test_size


DEFAULT_AUDIT_PATH = (
    "data/processed/TrafficVolumeData_hourly_audit.csv"
)


def load_data(path):
    df = pd.read_csv(path)
    return df


def load_observed_target_data(
    path,
    audit_path=DEFAULT_AUDIT_PATH,
):
    """
    Đọc dữ liệu huấn luyện nhưng không dùng traffic được suy luận làm nhãn thật.

    File chính vẫn giữ đúng schema gốc. Thông tin giờ thật/giờ suy luận được
    đặt ở file audit riêng. Dòng mới chưa xuất hiện trong audit được xem là dữ
    liệu production thật và vẫn được giữ lại.
    """
    df = load_data(path)
    if not audit_path or not os.path.exists(audit_path):
        return df

    audit_df = pd.read_csv(
        audit_path,
        usecols=["date_time", "target_observed"],
    )
    audit_df["date_time"] = pd.to_datetime(
        audit_df["date_time"],
        errors="raise",
    )
    audit_df["target_observed"] = (
        audit_df["target_observed"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
    )

    if audit_df["target_observed"].isna().any():
        raise ValueError(
            "Audit contains an invalid target_observed value."
        )
    if audit_df["date_time"].duplicated().any():
        raise ValueError(
            "Audit contains duplicate date_time values."
        )

    timestamps = pd.to_datetime(
        df["date_time"],
        errors="raise",
    )
    inferred_timestamps = set(
        audit_df.loc[
            ~audit_df["target_observed"],
            "date_time",
        ]
    )
    return df.loc[
        ~timestamps.isin(inferred_timestamps)
    ].copy()


def preprocess(df, *, drop_first=True, dropna=True, profile=None):
    """Feature engineering shared by training and legacy (non-lag) serving.

    Training keeps the defaults: ``drop_first=True`` drops the alphabetically first
    ``weather_type`` of the *training set* and ``dropna=True`` removes incomplete rows.

    Serving must NOT use those defaults on a small batch. A batch that lacks the training
    baseline category would drop a different category, whose real column then silently
    becomes 0 after aligning to the model, and ``dropna`` would silently remove the very
    rows that were asked for. Serving therefore calls ``drop_first=False, dropna=False``
    and aligns to the model's trained columns (see ``src.inference.prepare_input``), which
    reproduces the training encoding exactly: the baseline column is not a model feature,
    every other category gets its own indicator.
    """
    # =========================
    # 1. FIX HOLIDAY
    # =========================
    profile = DEFAULT_PROFILE if profile is None else profile
    df[HOLIDAY_COLUMN] = df[HOLIDAY_COLUMN].notna().astype(int)

    # =========================
    # 2. CONVERT TIME
    # =========================
    df["date_time"] = pd.to_datetime(df["date_time"])

    df["hour"] = df["date_time"].dt.hour
    df["day"] = df["date_time"].dt.dayofweek
    df["month"] = df["date_time"].dt.month

    # =========================
    # 🔥 CYCLICAL TIME
    # =========================
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # =========================
    # 3. WEEKEND FEATURE
    # =========================
    df["is_weekend"] = df["day"].isin([5, 6]).astype(int)

    # =========================
    # 4. ENCODE CATEGORICAL
    # =========================
    df = pd.get_dummies(
        df,
        columns=[profile.encoded_categorical],
        drop_first=drop_first
    )

    # =========================
    # ❗ CHỈ DROP DESCRIPTION (the other text inputs of the profile)
    # =========================
    df = df.drop(
        [column for column in profile.categorical_features if column != profile.encoded_categorical],
        axis=1,
        errors="ignore"
    )

    # =========================
    # 5. DROP NA
    # =========================
    if dropna:
        df = df.dropna()

    return df


def split_data(df, final_test_ratio=0.15):
    """Reserve the latest rows for test, using the same rounding as neural CV.

    The first two slices are joined as Development by the CV pipeline. Their
    historical 70:15 proportions are retained within that development window.
    """
    df = df.sort_values("date_time")
    val_end = len(df) - final_test_size(len(df), final_test_ratio)
    train_end = int(val_end * 70 / 85)

    train_df = df[
        :train_end
    ]

    val_df = df[
        train_end:val_end
    ]

    test_df = df[
        val_end:
    ]

    return train_df, val_df, test_df
