"""Synthetic prepared hours and a fitted lag model for the dashboard tests and benchmark.

Also keeps the per-hour implementation that ``_predict_tree_lag`` had before 17/12/2026
(model + merged frame + history rebuilt for every target), as the numerical reference.
"""
import numpy as np
import pandas as pd

from src.time_series_inference import (
    EXOGENOUS_COLUMNS,
    TrafficHistory,
    build_next_hour_feature_row,
    predict_next_hour,
)

WEATHER = ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain", "Snow", "Thunderstorm"]


def prepared_frames(days=60, seed=7, start="2026-01-01"):
    """Hourly frame + audit frame shaped like prepare_hourly_time_series output."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=days * 24, freq="h")
    rows = len(times)
    hourly = pd.DataFrame({
        "date_time": times,
        "is_holiday": np.where(rng.random(rows) < 0.03, "Christmas Day", None),
        "air_pollution_index": rng.integers(10, 300, rows),
        "humidity": rng.integers(10, 100, rows),
        "wind_speed": rng.integers(0, 15, rows),
        "wind_direction": rng.integers(0, 360, rows),
        "visibility_in_miles": rng.integers(1, 10, rows),
        "dew_point": rng.integers(-5, 20, rows),
        "temperature": np.round(rng.normal(280, 8, rows), 2),
        "rain_p_h": np.round(rng.random(rows) * 2, 2),
        "snow_p_h": np.zeros(rows),
        "clouds_all": rng.integers(0, 100, rows),
        "weather_type": rng.choice(WEATHER, rows),
        "weather_description": rng.choice(["a", "b", "c"], rows),
        "traffic_volume": rng.integers(200, 6000, rows),
    })
    audit = pd.DataFrame({"date_time": times, "target_observed": rng.random(rows) > 0.08})
    return hourly, audit


def merged_frame(hourly, audit):
    return hourly.merge(audit[["date_time", "target_observed"]], on="date_time", how="left",
                        validate="one_to_one")


def fit_lag_model(hourly, audit, samples=240):
    """A real scikit-learn pipeline over the lag feature contract (categoricals one-hot)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    merged = merged_frame(hourly, audit)
    history = TrafficHistory.from_dataframe(merged.iloc[:200])
    rows, targets = [], []
    for record in merged.iloc[200:200 + samples].to_dict("records"):
        exogenous = {column: record[column] for column in EXOGENOUS_COLUMNS}
        rows.append(build_next_hour_feature_row(record["date_time"], exogenous, history))
        targets.append(record["traffic_volume"])
        history.append(record["date_time"], record["traffic_volume"], record["target_observed"])
    features = pd.concat(rows, ignore_index=True)
    model = Pipeline([
        ("encode", ColumnTransformer(
            [("weather", OneHotEncoder(handle_unknown="ignore"), ["weather_type"]),
             ("text", "drop", ["is_holiday", "weather_description"])],
            remainder="passthrough",
        )),
        ("forest", RandomForestRegressor(n_estimators=12, max_depth=8, random_state=0, n_jobs=1)),
    ])
    model.fit(features, targets)
    return model


def legacy_predict_tree_lag(model, hourly, audit, target_time):
    """The pre-17/12/2026 body of predictions._predict_tree_lag (one target per call)."""
    merged = hourly.merge(
        audit[["date_time", "target_observed"]],
        on="date_time",
        how="left",
        validate="one_to_one",
    )
    history_rows = merged[merged["date_time"] < target_time]
    target_rows = merged[merged["date_time"] == target_time]
    history = TrafficHistory.from_dataframe(history_rows)
    target_row = target_rows.iloc[0].to_dict()
    exogenous = {
        key: value
        for key, value in target_row.items()
        if key not in {"traffic_volume", "date_time", "target_observed"}
    }
    prediction_value, _feature_row = predict_next_hour(model, target_time, exogenous, history)
    return prediction_value
