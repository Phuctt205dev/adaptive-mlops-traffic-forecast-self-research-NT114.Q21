import json
import os
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

from src.problem_profiles import DEFAULT_PROFILE, HOLIDAY_COLUMN


# Hourly preparation reads every column from a problem profile (src/problem_profiles.py).
# The names below are the traffic profile's, kept for callers written before profiles.
TIME_COLUMN = DEFAULT_PROFILE.time_column
TARGET_COLUMN = DEFAULT_PROFILE.target_column

NUMERIC_FEATURE_COLUMNS = DEFAULT_PROFILE.numeric_feature_columns

CATEGORICAL_COLUMNS = list(DEFAULT_PROFILE.categorical_features)

ORIGINAL_COLUMN_ORDER = DEFAULT_PROFILE.required_columns

METADATA_COLUMNS = [
    "source_row_count",
    "is_observed_hour",
    "feature_is_imputed",
    "feature_imputation_method",
    "target_observed",
    "target_is_imputed",
    "target_imputation_method",
    "imputation_confidence",
    "gap_length_hours",
]

# Integer metadata written next to every profile's integer columns.
_INTEGER_METADATA_COLUMNS = ["source_row_count", "gap_length_hours"]

REQUIRED_COLUMNS = ORIGINAL_COLUMN_ORDER

# Làm tròn theo cách dữ liệu gốc thường được ghi.
ROUNDING_RULES = DEFAULT_PROFILE.rounding_rules

INTEGER_OUTPUT_COLUMNS = [*DEFAULT_PROFILE.integer_columns, *_INTEGER_METADATA_COLUMNS]

# Text inputs of one hour are joined like this to be counted as one combination.
CATEGORY_SEPARATOR = " | "


def _resolve(profile):
    return DEFAULT_PROFILE if profile is None else profile


def integer_output_columns(profile=None):
    return [*_resolve(profile).integer_columns, *_INTEGER_METADATA_COLUMNS]


SHORT_GAP_HOURS = 6
SEASONAL_LOOKAROUND_DAYS = 35


def validate_input_columns(df, profile=None):
    """Kiểm tra file đầu vào có đủ các cột bắt buộc hay không."""
    missing_columns = [
        column
        for column in _resolve(profile).required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Dữ liệu thiếu các cột bắt buộc: "
            + ", ".join(missing_columns)
        )


def most_common_value(series):
    """Lấy giá trị xuất hiện nhiều nhất trong một nhóm."""
    values = series.dropna()
    if values.empty:
        return pd.NA
    return values.mode().iloc[0]


def aggregate_duplicate_hours(df, profile=None):
    """
    Gộp các dòng cùng giờ thành một dòng.

    Các feature số lấy trung bình, đặc trưng chữ (traffic: thời tiết) lấy mode và
    target lấy trung bình. CSV hiện tại không có target mâu thuẫn trong cùng một giờ.
    """
    profile = _resolve(profile)
    numeric_columns = profile.numeric_feature_columns
    target_column = profile.target_column
    aggregations = {
        column: "mean"
        for column in numeric_columns
    }
    aggregations.update(
        {
            # Giữ tên ngày lễ như CSV gốc, ví dụ "Christmas Day".
            HOLIDAY_COLUMN: most_common_value,
            **{column: most_common_value for column in profile.categorical_features},
            target_column: "mean",
        }
    )

    source_counts = (
        df.groupby(TIME_COLUMN)
        .size()
        .rename("source_row_count")
    )
    if df[TIME_COLUMN].is_unique:
        # Already-hourly datasets have one row per group. Calling mode() on
        # each single-row category adds tens of thousands of Python calls.
        # Keep pandas' numeric mean/dtypes and the same null-category policy.
        numeric = df.groupby(TIME_COLUMN)[[*numeric_columns, target_column]].mean()
        categories = df.set_index(TIME_COLUMN)[[HOLIDAY_COLUMN, *profile.categorical_features]]
        categories = categories.astype({name: object for name in categories
            if not isinstance(categories[name].dtype, pd.api.extensions.ExtensionDtype)})
        categories = categories.where(categories.notna(), pd.NA).infer_objects()
        hourly = numeric.join(categories).reindex(columns=list(aggregations)).join(source_counts)
    else:
        hourly = (
            df.groupby(TIME_COLUMN, as_index=True)
            .agg(aggregations)
            .sort_index()
            .join(source_counts)
        )
    hourly["is_observed_hour"] = True
    hourly["target_observed"] = hourly[target_column].notna()
    return hourly


def insert_missing_hours(hourly_df):
    """Chèn các giờ bị thiếu và tính độ dài đoạn thiếu chứa từng giờ."""
    complete_index = pd.date_range(
        start=hourly_df.index.min(),
        end=hourly_df.index.max(),
        freq="h",
        name=TIME_COLUMN,
    )
    complete = hourly_df.reindex(complete_index)
    complete["is_observed_hour"] = complete[
        "is_observed_hour"
    ].eq(True)
    complete["target_observed"] = complete[
        "target_observed"
    ].eq(True)
    complete["source_row_count"] = (
        complete["source_row_count"]
        .fillna(0)
        .astype(int)
    )

    missing_mask = ~complete["is_observed_hour"]
    group_ids = missing_mask.ne(missing_mask.shift()).cumsum()
    gap_lengths = (
        missing_mask[missing_mask]
        .groupby(group_ids[missing_mask])
        .transform("size")
    )
    complete["gap_length_hours"] = 0
    complete.loc[missing_mask, "gap_length_hours"] = gap_lengths
    complete["gap_length_hours"] = complete[
        "gap_length_hours"
    ].astype(int)
    return complete


def _weighted_average(values, distances):
    """Tính trung bình có trọng số, mốc gần hơn có trọng số lớn hơn."""
    weights = 1.0 / (distances.astype(float) + 1.0)
    return float(np.average(values.astype(float), weights=weights))


def _build_seasonal_candidate_cache(observed_df, profile=None):
    """
    Lập chỉ mục theo giờ và thứ để không quét toàn bộ dữ liệu cho mỗi ô thiếu.

    Hai nhóm được giữ riêng vì thuật toán ưu tiên cùng giờ + cùng thứ, sau đó
    mới fallback sang chỉ cùng giờ. The cache remembers the problem profile, so
    every lookup built on it reads the same columns.
    """
    by_hour = {
        int(hour): group.sort_index()
        for hour, group in observed_df.groupby(
            observed_df.index.hour,
            sort=False,
        )
    }
    by_hour_weekday = {
        (int(hour), int(weekday)): group.sort_index()
        for (hour, weekday), group in observed_df.groupby(
            [
                observed_df.index.hour,
                observed_df.index.dayofweek,
            ],
            sort=False,
        )
    }
    by_month_hour = {
        (int(month), int(hour)): group.sort_index()
        for (month, hour), group in observed_df.groupby(
            [
                observed_df.index.month,
                observed_df.index.hour,
            ],
            sort=False,
        )
    }
    by_month_hour_weekday = {
        (int(month), int(hour), int(weekday)): group.sort_index()
        for (month, hour, weekday), group in observed_df.groupby(
            [
                observed_df.index.month,
                observed_df.index.hour,
                observed_df.index.dayofweek,
            ],
            sort=False,
        )
    }
    return {
        "by_hour": by_hour,
        "by_hour_weekday": by_hour_weekday,
        "by_month_hour": by_month_hour,
        "by_month_hour_weekday": by_month_hour_weekday,
        # NumPy views of the groups above, filled on first use (_group_arrays).
        "arrays": {},
        "profile": _resolve(profile),
    }


def _seasonal_candidates(
    observed_df,
    timestamp,
    require_same_weekday=True,
    candidate_cache=None,
):
    """
    Tìm dữ liệu ở cùng giờ trong các ngày hoặc tuần lân cận.

    Cùng thứ được ưu tiên vì giao thông thứ Hai thường khác Chủ nhật.
    """
    if candidate_cache is None:
        source = observed_df
        hour_mask = source.index.hour == timestamp.hour
        if require_same_weekday:
            hour_mask &= (
                source.index.dayofweek == timestamp.dayofweek
            )
        source = source.loc[hour_mask]
    elif require_same_weekday:
        source = candidate_cache["by_hour_weekday"].get(
            (int(timestamp.hour), int(timestamp.dayofweek)),
        )
    else:
        source = candidate_cache["by_hour"].get(int(timestamp.hour))

    if source is None or source.empty:
        return observed_df.iloc[0:0].copy()

    start = timestamp - pd.Timedelta(
        days=SEASONAL_LOOKAROUND_DAYS
    )
    end = timestamp + pd.Timedelta(
        days=SEASONAL_LOOKAROUND_DAYS
    )
    candidates = source.loc[start:end].copy()
    if candidates.empty:
        return candidates

    candidates["_day_distance"] = np.abs(
        (
            candidates.index.normalize()
            - timestamp.normalize()
        ).days
    )
    return candidates


def _climatology_candidates(
    observed_df,
    timestamp,
    require_same_weekday=True,
    candidate_cache=None,
):
    """Lấy mẫu cùng tháng/giờ ở các năm khác cho khoảng trống rất dài."""
    if candidate_cache is None:
        mask = (
            (observed_df.index.month == timestamp.month)
            & (observed_df.index.hour == timestamp.hour)
        )
        if require_same_weekday:
            mask &= (
                observed_df.index.dayofweek == timestamp.dayofweek
            )
        candidates = observed_df.loc[mask].copy()
    elif require_same_weekday:
        candidates = candidate_cache[
            "by_month_hour_weekday"
        ].get(
            (
                int(timestamp.month),
                int(timestamp.hour),
                int(timestamp.dayofweek),
            )
        )
    else:
        candidates = candidate_cache["by_month_hour"].get(
            (int(timestamp.month), int(timestamp.hour))
        )

    if candidates is None or candidates.empty:
        return observed_df.iloc[0:0].copy()

    candidates = candidates.copy()
    candidates["_day_distance"] = np.abs(
        (
            candidates.index.normalize()
            - timestamp.normalize()
        ).days
    )
    return candidates


_DAY_NS = 86_400_000_000_000
_LOOKAROUND_NS = SEASONAL_LOOKAROUND_DAYS * _DAY_NS


def _estimated_columns(profile):
    return (*profile.numeric_feature_columns, profile.target_column)


def _cache_profile(candidate_cache):
    return _resolve(None if candidate_cache is None else candidate_cache.get("profile"))


def _join_categories(categories, columns):
    """'a | b | ...' for every row: one string per combination of text inputs."""
    joined = categories[columns[0]].astype(str)
    for column in columns[1:]:
        joined = joined + CATEGORY_SEPARATOR + categories[column].astype(str)
    return joined
_CACHE_GROUPS = {
    # (kind, require_same_weekday) -> group dictionary in the candidate cache
    ("seasonal", True): "by_hour_weekday",
    ("seasonal", False): "by_hour",
    ("climatology", True): "by_month_hour_weekday",
    ("climatology", False): "by_month_hour",
}


def _cache_key(kind, require_same_weekday, timestamp):
    hour, weekday, month = int(timestamp.hour), int(timestamp.dayofweek), int(timestamp.month)
    if kind == "seasonal":
        return (hour, weekday) if require_same_weekday else hour
    return (month, hour, weekday) if require_same_weekday else (month, hour)


def _group_arrays(candidate_cache, group_name, key):
    """
    NumPy view of one cached group, built once per group and reused (quy tắc P3).

    times/day are int64 nanoseconds and floor days, so the +/-35-day window is a
    binary search instead of a DataFrame slice and copy for every missing hour.
    Numbers become float64 exactly as _weighted_average converts them anyway.
    """
    memo = candidate_cache["arrays"]
    if (group_name, key) in memo:
        return memo[(group_name, key)]
    group = candidate_cache[group_name].get(key)
    profile = _cache_profile(candidate_cache)
    category_columns = list(profile.categorical_features)
    arrays = None
    if group is not None and not group.empty:
        times = group.index.as_unit("ns").asi8
        numbers = {}
        for name in _estimated_columns(profile):
            if name in group.columns:
                try:
                    numbers[name] = group[name].to_numpy(dtype=np.float64, na_value=np.nan)
                except (TypeError, ValueError):
                    pass  # Non-numeric column: _CandidateLookup uses the frame path.
        if set(category_columns) <= set(group.columns):
            categories = group[category_columns]
            pairs = _join_categories(categories, category_columns).to_numpy(dtype=object)
            pair_known = categories.notna().all(axis=1).to_numpy()
        else:
            pairs = pair_known = None
        arrays = {
            "times": times,
            "day": times // _DAY_NS,
            "numbers": numbers,
            "pairs": pairs,
            "pair_known": pair_known,
        }
    memo[(group_name, key)] = arrays
    return arrays


class _CandidateLookup:
    """
    Giữ các mốc lân cận của một giờ thiếu để mọi cột dùng chung (quy tắc P3).

    Trước đây mỗi cột số, cặp thời tiết và target đều tìm lại cùng các mốc này.
    Kết quả mỗi lần tìm chỉ phụ thuộc giờ thiếu và loại tìm, nên dùng lại cho
    ra đúng các giá trị cũ. Các hàm ước lượng không sửa frame được trả về.

    With a candidate cache from _build_seasonal_candidate_cache the mốc are read
    from per-group NumPy arrays: the same rows, in the same order, with the same
    day distances as the DataFrame path, so every estimate is bit-identical.
    ``exclude`` leaves one observed timestamp out, which equals looking it up in
    observed_df.drop(index=exclude) without copying the frame.
    """

    def __init__(self, observed_df, timestamp, candidate_cache, exclude=None, profile=None):
        self._observed_df = observed_df
        self._timestamp = timestamp
        self._candidate_cache = candidate_cache
        self._profile = _cache_profile(candidate_cache) if profile is None else profile
        self._found = {}
        index = observed_df.index
        self._fast = (
            candidate_cache is not None
            and "arrays" in candidate_cache
            and isinstance(index, pd.DatetimeIndex)
            and index.tz is None
        )
        if exclude is not None and not self._fast:
            # Slow path: same rows as the fast path, at the cost of a copy.
            self._observed_df = observed_df.drop(index=exclude)
            self._candidate_cache = None
        self._exclude = (
            None if exclude is None else int(pd.Timestamp(exclude).as_unit("ns").value)
        )
        self._moment = int(pd.Timestamp(timestamp).as_unit("ns").value) if self._fast else None

    def __call__(self, kind, require_same_weekday):
        key = (kind, require_same_weekday)
        if key not in self._found:
            if self._fast:
                self._found[key] = self._frame_from_arrays(kind, require_same_weekday)
            else:
                finder = (
                    _seasonal_candidates
                    if kind == "seasonal"
                    else _climatology_candidates
                )
                self._found[key] = finder(
                    self._observed_df,
                    self._timestamp,
                    require_same_weekday=require_same_weekday,
                    candidate_cache=self._candidate_cache,
                )
        return self._found[key]

    def _selection(self, kind, require_same_weekday):
        """(arrays, positions, day distances) of the mốc, or None when there are none."""
        key = ("positions", kind, require_same_weekday)
        if key in self._found:
            return self._found[key]
        group_name = _CACHE_GROUPS[(kind, require_same_weekday)]
        arrays = _group_arrays(
            self._candidate_cache,
            group_name,
            _cache_key(kind, require_same_weekday, self._timestamp),
        )
        selection = None
        if arrays is not None:
            times = arrays["times"]
            moment = self._moment
            if kind == "seasonal":
                # Same rows as source.loc[start:end] (both ends included).
                positions = np.arange(
                    np.searchsorted(times, moment - _LOOKAROUND_NS, side="left"),
                    np.searchsorted(times, moment + _LOOKAROUND_NS, side="right"),
                )
            else:
                positions = np.arange(len(times))
            if self._exclude is not None:
                positions = positions[times[positions] != self._exclude]
            if len(positions):
                distances = np.abs(arrays["day"][positions] - moment // _DAY_NS)
                selection = (arrays, positions, distances)
        self._found[key] = selection
        return selection

    def _frame_from_arrays(self, kind, require_same_weekday):
        """DataFrame of the mốc for callers that need one (rarely used)."""
        selection = self._selection(kind, require_same_weekday)
        if selection is None:
            return self._observed_df.iloc[0:0].copy()
        arrays, positions, distances = selection
        group = self._candidate_cache[_CACHE_GROUPS[(kind, require_same_weekday)]][
            _cache_key(kind, require_same_weekday, self._timestamp)
        ]
        candidates = group.iloc[positions].copy()
        candidates["_day_distance"] = distances
        return candidates

    def count(self, kind, require_same_weekday):
        """Number of mốc found, observed or not (len(candidates))."""
        if self._fast:
            selection = self._selection(kind, require_same_weekday)
            return 0 if selection is None else len(selection[1])
        return len(self(kind, require_same_weekday))

    def weather_pairs(self, kind, require_same_weekday):
        """'a | b' strings of mốc whose text inputs are all known (traffic: type | description)."""
        if self._fast:
            selection = self._selection(kind, require_same_weekday)
            if selection is not None and selection[0]["pairs"] is not None:
                arrays, positions, _distances = selection
                known = positions[arrays["pair_known"][positions]]
                return arrays["pairs"][known]
            if selection is None:
                return np.empty(0, dtype=object)
        columns = list(self._profile.categorical_features)
        candidates = self(kind, require_same_weekday).dropna(subset=columns)
        if candidates.empty:
            return np.empty(0, dtype=object)
        return _join_categories(candidates, columns).to_numpy(dtype=object)

    def observed(self, kind, require_same_weekday, column):
        """Giá trị có thật của một cột trong nhóm mốc, tách mảng một lần cho mọi cột."""
        if self._fast:
            selection = self._selection(kind, require_same_weekday)
            if selection is None:
                return np.empty(0), np.empty(0)
            arrays, positions, distances = selection
            if column in arrays["numbers"]:
                column_values = arrays["numbers"][column][positions]
                keep = ~np.isnan(column_values)
                return column_values[keep], distances[keep]
            return _observed_values(self(kind, require_same_weekday), column)
        key = ("arrays", kind, require_same_weekday)
        if key not in self._found:
            candidates = self(kind, require_same_weekday)
            if candidates.empty:
                self._found[key] = None
            else:
                dtypes = candidates.dtypes
                columns = [
                    name
                    for name in _estimated_columns(self._profile)
                    if dtypes.get(name) == np.float64
                ]
                matrix = candidates[columns].to_numpy(dtype=np.float64)
                self._found[key] = (
                    {name: matrix[:, index] for index, name in enumerate(columns)},
                    candidates["_day_distance"].to_numpy(),
                )
        arrays = self._found[key]
        if arrays is None:
            return np.empty(0), np.empty(0)
        values, distances = arrays
        if column not in values:
            return _observed_values(self(kind, require_same_weekday), column)
        column_values = values[column]
        keep = ~np.isnan(column_values)
        return column_values[keep], distances[keep]


def _candidate_finder(observed_df, timestamp, candidate_cache, lookup, profile=None):
    """Trả về hàm tìm mốc: dùng lookup đã có, hoặc tìm mới như trước."""
    if lookup is not None:
        return lookup
    return _CandidateLookup(observed_df, timestamp, candidate_cache, profile=profile)


def _observed_values(candidates, column):
    """
    Giá trị có thật của một cột và khoảng cách ngày tương ứng, giữ nguyên thứ tự.

    Cho cùng kết quả với candidates.dropna(subset=[column]) nhưng không chép cả
    bảng cho mỗi cột (quy tắc P3).
    """
    if candidates.empty:
        return np.empty(0), np.empty(0)
    values = candidates[column]
    keep = values.notna().to_numpy()
    return (
        values.to_numpy()[keep],
        candidates["_day_distance"].to_numpy()[keep],
    )


def _estimate_numeric_from_seasonality(
    observed_df,
    timestamp,
    column,
    candidate_cache=None,
    lookup=None,
    profile=None,
):
    """Ước lượng feature số bằng cùng giờ, ưu tiên cùng thứ."""
    find = _candidate_finder(observed_df, timestamp, candidate_cache, lookup, profile)
    values, distances = find.observed("seasonal", True, column)
    method = "seasonal_same_hour_weekday"

    if len(values) < 2:
        values, distances = find.observed("seasonal", False, column)
        method = "seasonal_same_hour"

    if len(values) == 0:
        values, distances = find.observed("climatology", True, column)
        method = "climatology_month_hour_weekday"

    if len(values) == 0:
        values, distances = find.observed("climatology", False, column)
        method = "climatology_month_hour"

    if len(values) == 0:
        return np.nan, "unavailable", 0.0

    value = _weighted_average(values, distances)
    confidence_cap = (
        0.6 if method.startswith("climatology_") else 0.85
    )
    confidence = min(
        confidence_cap,
        0.35 + len(values) * 0.05,
    )
    return value, method, confidence


def _estimate_target(
    completed_df,
    observed_df,
    timestamp,
    candidate_cache=None,
    lookup=None,
    profile=None,
):
    """
    Ước lượng target (traffic: số xe) theo nhịp ngày/tuần.

    Ưu tiên dữ liệu cùng giờ, cùng thứ ở các tuần lân cận. Nếu không đủ dữ liệu,
    khoảng thiếu ngắn mới dùng nội suy giữa hai target quan sát gần nhất.
    """
    if profile is None:
        profile = lookup._profile if lookup is not None else _cache_profile(candidate_cache)
    target_column = profile.target_column
    find = _candidate_finder(observed_df, timestamp, candidate_cache, lookup, profile)
    values, distances = find.observed("seasonal", True, target_column)

    if len(values) >= 2:
        value = _weighted_average(values, distances)
        confidence = min(0.9, 0.55 + len(values) * 0.05)
        return (
            value,
            "seasonal_same_hour_weekday",
            confidence,
        )

    values, distances = find.observed("seasonal", False, target_column)

    if len(values) >= 2:
        value = _weighted_average(values, distances)
        confidence = min(0.75, 0.4 + len(values) * 0.04)
        return value, "seasonal_same_hour", confidence

    values, distances = find.observed("climatology", True, target_column)

    if len(values) >= 2:
        value = _weighted_average(values, distances)
        confidence = min(0.6, 0.3 + len(values) * 0.03)
        return (
            value,
            "climatology_month_hour_weekday",
            confidence,
        )

    values, distances = find.observed("climatology", False, target_column)

    if len(values) >= 2:
        value = _weighted_average(values, distances)
        confidence = min(0.5, 0.25 + len(values) * 0.02)
        return value, "climatology_month_hour", confidence

    gap_length = int(
        completed_df.at[timestamp, "gap_length_hours"]
    )
    if gap_length <= SHORT_GAP_HOURS:
        before = observed_df.loc[
            observed_df.index < timestamp,
            target_column,
        ].dropna()
        after = observed_df.loc[
            observed_df.index > timestamp,
            target_column,
        ].dropna()

        if not before.empty and not after.empty:
            before_time = before.index[-1]
            after_time = after.index[0]
            total_seconds = (
                after_time - before_time
            ).total_seconds()
            elapsed_seconds = (
                timestamp - before_time
            ).total_seconds()
            ratio = elapsed_seconds / total_seconds
            value = (
                before.iloc[-1]
                + ratio * (after.iloc[0] - before.iloc[-1])
            )
            return value, "short_gap_linear", 0.45

    return np.nan, "unavailable", 0.0


def _most_common_pair(pairs):
    """
    pd.Series(pairs).mode().iloc[0] without building a Series for every hour.

    Series.mode returns the most frequent values sorted, so the first one is the
    smallest string among the ties; min() over the ties gives the same string.
    """
    counts = Counter(pairs)
    highest = max(counts.values())
    return min(pair for pair, count in counts.items() if count == highest)


def _estimate_categories(
    observed_df,
    timestamp,
    candidate_cache=None,
    lookup=None,
    profile=None,
):
    """
    Ước lượng cả tổ hợp đặc trưng chữ (traffic: weather type + description) theo
    cùng giờ lân cận. Returns (values, method, confidence); values follow
    profile.categorical_features.
    """
    if profile is None:
        profile = lookup._profile if lookup is not None else _cache_profile(candidate_cache)
    width = len(profile.categorical_features)
    find = _candidate_finder(observed_df, timestamp, candidate_cache, lookup, profile)
    kind, same_weekday = "seasonal", True
    method = "seasonal_same_hour_weekday"

    if find.count(kind, same_weekday) < 2:
        kind, same_weekday = "seasonal", False
        method = "seasonal_same_hour"

    if find.count(kind, same_weekday) == 0:
        kind, same_weekday = "climatology", True
        method = "climatology_month_hour_weekday"

    if find.count(kind, same_weekday) == 0:
        kind, same_weekday = "climatology", False
        method = "climatology_month_hour"

    # Cùng chuỗi "a | b" như agg(" | ".join), nhưng ghép theo cột, chỉ với các
    # mốc biết mọi giá trị (dropna(subset=profile.categorical_features)).
    pairs = find.weather_pairs(kind, same_weekday)
    if len(pairs) == 0:
        return ("Unknown",) * width, "unavailable", 0.0

    selected_pair = _most_common_pair(pairs)
    values = tuple(selected_pair.split(CATEGORY_SEPARATOR, maxsplit=width - 1))
    confidence_cap = (
        0.55 if method.startswith("climatology_") else 0.8
    )
    confidence = min(
        confidence_cap,
        0.3 + len(pairs) * 0.05,
    )
    return values, method, confidence


def _estimate_weather_pair(
    observed_df,
    timestamp,
    candidate_cache=None,
    lookup=None,
):
    """Traffic form of _estimate_categories: (weather_type, description, method, confidence)."""
    (weather_type, description), method, confidence = _estimate_categories(
        observed_df, timestamp, candidate_cache=candidate_cache, lookup=lookup)
    return weather_type, description, method, confidence


def _fill_holiday_from_observed_dates(completed_df):
    """Dùng trạng thái ngày lễ của các giờ quan sát trong cùng ngày."""
    result = completed_df.copy()
    observed = result[result["is_observed_hour"]]
    holiday_by_date = observed.groupby(
        observed.index.date
    )[HOLIDAY_COLUMN].agg(most_common_value)

    missing_mask = ~result["is_observed_hour"]
    missing_dates = pd.Series(
        result.index.date,
        index=result.index,
    )
    inferred = missing_dates.map(holiday_by_date)
    result.loc[missing_mask, HOLIDAY_COLUMN] = inferred[missing_mask]
    return result


def impute_missing_hours(hourly_df, profile=None):
    """
    Ước lượng các giờ thiếu bằng ngữ cảnh thời gian xung quanh.

    - Đoạn ngắn: feature số có thể nội suy tuyến tính.
    - Đoạn dài: dùng cùng giờ và cùng thứ ở các tuần lân cận.
    - Target được điền để chuỗi dễ sử dụng, nhưng luôn có target_observed=False.

    Leakage review (time-series CV): this runs once on the whole series, before
    any split, and its estimates may use observed hours up to 35 days later and
    the same month in other years, i.e. hours that can fall in a later CV fold,
    the Final Test or the production period. That is acceptable gap filling, not
    leakage into CV scores, because:
    - filled traffic is never a label (labels need target_observed=True) and
      never a lag/rolling/sequence input (build_causal_target_series uses only
      observed traffic from the past; tests/test_training_leakage_guards.py);
    - filled hours are exactly the hours with no source row, so they are never
      label rows; their filled weather (built only from other hours' weather,
      never from traffic) reaches a model only as context inside a neural input
      window and in the train-period feature scaler;
    - training and serving read the same prepared rows (backend prepared_data),
      so the model is evaluated on the inputs it is served.
    Filling per fold from past data only would change every prepared dataset
    and the serving cache, so it is not done here.
    """
    profile = _resolve(profile)
    numeric_columns = profile.numeric_feature_columns
    category_columns = list(profile.categorical_features)
    result = _fill_holiday_from_observed_dates(hourly_df)
    observed_df = result[result["is_observed_hour"]].copy()
    candidate_cache = _build_seasonal_candidate_cache(observed_df, profile)
    missing_index = result.index[~result["is_observed_hour"]]

    result["feature_is_imputed"] = ~result["is_observed_hour"]
    result["feature_imputation_method"] = "observed"
    result["target_is_imputed"] = False
    result["target_imputation_method"] = "observed"
    result["imputation_confidence"] = 1.0

    # Nội suy tuyến tính chỉ được tạo cho đoạn ngắn. Đoạn dài không dùng các số
    # nằm giữa hai mốc cách nhau nhiều ngày vì chúng tạo cảm giác chính xác giả.
    short_gap_mask = (
        ~result["is_observed_hour"]
        & (result["gap_length_hours"] <= SHORT_GAP_HOURS)
    )
    short_linear = result[numeric_columns].interpolate(
        method="time",
        limit=SHORT_GAP_HOURS,
        limit_area="inside",
    )

    # Estimates are collected per column and written once at the end instead of
    # one result.at[...] per cell (quy tắc P3). No estimate reads a value written
    # here: candidates come from observed_df, and _estimate_target only reads
    # gap_length_hours from result, which this loop never changes.
    is_short_gap = short_gap_mask.loc[missing_index].to_numpy(dtype=bool)
    short_values = short_linear.loc[missing_index, numeric_columns]
    short_known = short_values.notna().to_numpy()
    short_values = short_values.to_numpy()
    numeric_estimates = {
        column: [] for column in numeric_columns
    }
    category_estimates = {column: [] for column in category_columns}
    target_values = []
    target_methods = []
    feature_methods = []
    overall_confidences = []

    for position, timestamp in enumerate(missing_index):
        methods = []
        confidences = []
        # Tìm mốc lân cận một lần cho giờ này, mọi cột dùng chung (quy tắc P3).
        lookup = _CandidateLookup(observed_df, timestamp, candidate_cache)

        for column_index, column in enumerate(numeric_columns):
            if is_short_gap[position] and short_known[position, column_index]:
                value = short_values[position, column_index]
                method = "short_gap_linear"
                confidence = 0.9
            else:
                value, method, confidence = (
                    _estimate_numeric_from_seasonality(
                        observed_df,
                        timestamp,
                        column,
                        candidate_cache=candidate_cache,
                        lookup=lookup,
                        profile=profile,
                    )
                )

            numeric_estimates[column].append(value)
            methods.append(method)
            confidences.append(confidence)

        (
            category_values,
            weather_method,
            weather_confidence,
        ) = _estimate_categories(
            observed_df,
            timestamp,
            candidate_cache=candidate_cache,
            lookup=lookup,
            profile=profile,
        )
        for column, value in zip(category_columns, category_values):
            category_estimates[column].append(value)
        methods.append(weather_method)
        confidences.append(weather_confidence)

        (
            target_value,
            target_method,
            target_confidence,
        ) = _estimate_target(
            result,
            observed_df,
            timestamp,
            candidate_cache=candidate_cache,
            lookup=lookup,
            profile=profile,
        )
        target_values.append(target_value)
        target_methods.append(target_method)
        confidences.append(target_confidence)

        feature_methods.append("+".join(sorted(set(methods))))
        overall_confidences.append(
            round(float(np.mean(confidences)), 3)
        )

    if len(missing_index):
        for column, values in numeric_estimates.items():
            result.loc[missing_index, column] = np.asarray(values, dtype=np.float64)
        for column, values in category_estimates.items():
            result.loc[missing_index, column] = values
        target_array = np.asarray(target_values, dtype=np.float64)
        result.loc[missing_index, profile.target_column] = target_array
        result.loc[missing_index, "target_is_imputed"] = ~np.isnan(target_array)
        result.loc[missing_index, "target_imputation_method"] = target_methods
        result.loc[missing_index, "feature_imputation_method"] = feature_methods
        result.loc[missing_index, "imputation_confidence"] = overall_confidences

    return result


def round_to_source_format(hourly_df, profile=None):
    """
    Làm tròn để dữ liệu giống định dạng CSV gốc hơn.

    Các cột vốn là số đếm/chỉ số nguyên được làm tròn 0 chữ số. Nhiệt độ, mưa
    và tuyết giữ tối đa 2 chữ số thập phân.
    """
    result = hourly_df.copy()
    for column, decimals in _resolve(profile).rounding_rules.items():
        result[column] = result[column].round(decimals)

    # Nullable Int64 vẫn cho phép giữ pd.NA nếu một giá trị không thể suy luận.
    for column in integer_output_columns(profile):
        result[column] = result[column].astype("Int64")

    return result


def evaluate_target_imputation_quality(
    completed_df,
    sample_size=500,
    profile=None,
):
    """
    Che một số target thật rồi đoán lại để kiểm tra chất lượng suy luận.

    Đây là backtest offline, không phải điểm của model forecasting. Nó chỉ cho
    biết quy tắc điền target có bám dữ liệu thật ở mức nào.
    """
    observed_df = completed_df[
        completed_df["target_observed"]
    ].copy()
    safe_start = (
        observed_df.index.min()
        + pd.Timedelta(days=SEASONAL_LOOKAROUND_DAYS)
    )
    safe_end = (
        observed_df.index.max()
        - pd.Timedelta(days=SEASONAL_LOOKAROUND_DAYS)
    )
    eligible = observed_df[
        (observed_df.index >= safe_start)
        & (observed_df.index <= safe_end)
    ]

    if eligible.empty:
        return {
            "sample_size": 0,
            "status": "insufficient_data",
        }

    actual_sample_size = min(sample_size, len(eligible))
    positions = np.linspace(
        0,
        len(eligible) - 1,
        actual_sample_size,
        dtype=int,
    )
    sample = eligible.iloc[positions]

    absolute_errors = []
    percentage_errors = []
    method_counts = {}

    # One cache for the whole backtest; each lookup leaves its own timestamp out,
    # which gives the same estimates as observed_df.drop(index=timestamp)
    # without copying the frame for every sampled hour (quy tắc P3).
    profile = _resolve(profile)
    candidate_cache = _build_seasonal_candidate_cache(observed_df, profile)
    for timestamp, actual in zip(sample.index, sample[profile.target_column]):
        # Bỏ đúng thời điểm đang kiểm tra để thuật toán không nhìn đáp án.
        prediction, method, _ = _estimate_target(
            completed_df,
            observed_df,
            timestamp,
            candidate_cache=candidate_cache,
            lookup=_CandidateLookup(
                observed_df,
                timestamp,
                candidate_cache,
                exclude=timestamp,
            ),
        )
        if pd.isna(prediction):
            continue

        actual = float(actual)
        error = abs(actual - float(prediction))
        absolute_errors.append(error)
        if actual != 0:
            percentage_errors.append(error / abs(actual) * 100)
        method_counts[method] = method_counts.get(method, 0) + 1

    if not absolute_errors:
        return {
            "sample_size": 0,
            "status": "no_predictions",
        }

    return {
        "sample_size": len(absolute_errors),
        "status": "ok",
        "MAE": round(float(np.mean(absolute_errors)), 4),
        "median_absolute_error": round(
            float(np.median(absolute_errors)),
            4,
        ),
        "p90_absolute_error": round(
            float(np.percentile(absolute_errors, 90)),
            4,
        ),
        "MAPE": round(float(np.mean(percentage_errors)), 4),
        "method_counts": method_counts,
        "note": (
            "Backtest offline bằng cách che target thật; "
            "không phải metric của model forecasting"
        ),
    }


def build_quality_report(
    raw_df,
    parsed_df,
    aggregated_df,
    completed_df,
    profile=None,
):
    """Tạo báo cáo minh bạch về dữ liệu quan sát và dữ liệu suy luận."""
    profile = _resolve(profile)
    target_column = profile.target_column
    duplicate_mask = parsed_df.duplicated(
        subset=[TIME_COLUMN],
        keep=False,
    )
    duplicate_rows = parsed_df[duplicate_mask]

    if duplicate_rows.empty:
        target_conflict_hours = 0
    else:
        target_conflict_hours = int(
            (
                duplicate_rows
                .groupby(TIME_COLUMN)[target_column]
                .nunique()
                > 1
            ).sum()
        )

    synthetic_rows = completed_df[
        ~completed_df["is_observed_hour"]
    ]
    method_counts = (
        synthetic_rows["target_imputation_method"]
        .value_counts(dropna=False)
        .to_dict()
    )
    method_counts = {
        str(key): int(value)
        for key, value in method_counts.items()
    }
    imputation_backtest = evaluate_target_imputation_quality(
        completed_df,
        profile=profile,
    )

    return {
        "created_at": datetime.now().isoformat(),
        "source_rows": int(len(raw_df)),
        "source_start": parsed_df[TIME_COLUMN].min().isoformat(),
        "source_end": parsed_df[TIME_COLUMN].max().isoformat(),
        "unique_source_hours": int(parsed_df[TIME_COLUMN].nunique()),
        "duplicate_extra_rows": int(
            parsed_df.duplicated(TIME_COLUMN).sum()
        ),
        "duplicate_hour_groups": int(
            duplicate_rows[TIME_COLUMN].nunique()
        ),
        "duplicate_hours_with_target_conflict": (
            target_conflict_hours
        ),
        "rows_after_duplicate_aggregation": int(
            len(aggregated_df)
        ),
        "rows_after_hourly_reindex": int(len(completed_df)),
        "inserted_missing_hours": int(len(synthetic_rows)),
        "observed_target_rows": int(
            completed_df["target_observed"].sum()
        ),
        "imputed_target_rows": int(
            completed_df["target_is_imputed"].sum()
        ),
        "unavailable_target_rows": int(
            completed_df[target_column].isna().sum()
        ),
        "maximum_gap_hours": int(
            completed_df["gap_length_hours"].max()
        ),
        "short_gap_threshold_hours": SHORT_GAP_HOURS,
        "target_imputation_methods": method_counts,
        "target_imputation_backtest": imputation_backtest,
        "frequency": "1h",
        "training_label_policy": (
            "Chỉ dùng target_observed=True làm nhãn huấn luyện"
        ),
        "numeric_feature_policy": (
            "Đoạn <=6 giờ nội suy tuyến tính; đoạn dài dùng cùng giờ/cùng "
            "thứ; khoảng rất dài fallback cùng tháng/giờ ở các năm khác"
        ),
        "target_policy": (
            "Ưu tiên cùng giờ/cùng thứ trong +/-35 ngày; khoảng rất dài "
            "fallback cùng tháng/giờ ở các năm khác"
        ),
        "rounding_policy": profile.rounding_rules,
    }


def prepare_hourly_time_series(raw_df, *, include_quality_report=True, profile=None):
    """
    Chuẩn hóa dữ liệu thành chuỗi mỗi giờ có nguồn gốc minh bạch.

    Dữ liệu suy luận được điền để giữ định dạng liên tục, nhưng các cờ metadata
    cho phép loại chúng khỏi nhãn huấn luyện. ``profile`` names the columns
    (default: traffic).
    """
    profile = _resolve(profile)
    validate_input_columns(raw_df, profile)

    parsed_df = raw_df.copy()
    parsed_df[TIME_COLUMN] = pd.to_datetime(
        parsed_df[TIME_COLUMN],
        errors="raise",
    )
    parsed_df = parsed_df.sort_values(TIME_COLUMN)
    aggregated_df = aggregate_duplicate_hours(parsed_df, profile)
    completed_df = insert_missing_hours(aggregated_df)
    completed_df = impute_missing_hours(completed_df, profile)
    completed_df = round_to_source_format(completed_df, profile)

    # Serving needs the identical prepared rows/audit, not the offline
    # imputation backtest. Training/upload callers retain the full report.
    report = build_quality_report(
        raw_df=raw_df,
        parsed_df=parsed_df,
        aggregated_df=aggregated_df,
        completed_df=completed_df,
        profile=profile,
    ) if include_quality_report else {}

    completed_df = completed_df.reset_index()

    # CSV chính giữ đúng schema của file gốc.
    hourly_df = completed_df[profile.required_columns].copy()

    # Metadata nằm ở file riêng và có thể nối lại bằng date_time.
    audit_df = completed_df[
        [TIME_COLUMN] + METADATA_COLUMNS
    ].copy()
    return hourly_df, audit_df, report


def save_hourly_dataset(
    hourly_df,
    audit_df,
    report,
    output_csv_path,
    output_audit_path,
    output_report_path,
):
    """Lưu CSV đã chuẩn hóa và báo cáo JSON."""
    csv_directory = os.path.dirname(output_csv_path)
    audit_directory = os.path.dirname(output_audit_path)
    report_directory = os.path.dirname(output_report_path)

    if csv_directory:
        os.makedirs(csv_directory, exist_ok=True)
    if audit_directory:
        os.makedirs(audit_directory, exist_ok=True)
    if report_directory:
        os.makedirs(report_directory, exist_ok=True)

    # "None" giữ cách biểu diễn ngày thường giống CSV nguồn.
    hourly_df.to_csv(output_csv_path, index=False, na_rep="None")
    audit_df.to_csv(output_audit_path, index=False)

    temporary_report_path = f"{output_report_path}.tmp"
    with open(
        temporary_report_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )
    os.replace(temporary_report_path, output_report_path)
