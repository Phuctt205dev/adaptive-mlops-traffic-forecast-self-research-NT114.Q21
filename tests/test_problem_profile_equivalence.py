"""Problem profiles (21/12/2026) must not change a single traffic number.

tests/reference/*_340b699.py are the data-handling modules as they were on master
340b699, before the code read its columns from a problem profile, kept unchanged.
Both versions run here on the same pandas, so the comparison is exact on any pandas
the project uses (pandas 2.3.3 in CI and production, newer on a developer machine).

The real files are the Glasgow GD0801 sensor and I-94 Minneapolis datasets that the
production regions were trained on (data/real/). A synthetic frame adds what those
files lack: repeated hours with disagreeing values and long gaps.
"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import src.feature_selection as new_selection
import src.inference as new_inference
import src.lstm_sequences as new_lstm
import src.preprocess as new_preprocess
import src.sequence_serving as new_sequence
import src.time_series_features as new_features
import src.time_series_inference as new_ts_inference
import src.time_series_preprocess as new_hourly
import src.time_series_training as new_training
import tests.reference.feature_selection_340b699 as old_selection
import tests.reference.inference_340b699 as old_inference
import tests.reference.lstm_sequences_340b699 as old_lstm
import tests.reference.preprocess_340b699 as old_preprocess
import tests.reference.sequence_serving_340b699 as old_sequence
import tests.reference.time_series_features_340b699 as old_features
import tests.reference.time_series_inference_340b699 as old_ts_inference
import tests.reference.time_series_preprocess_340b699 as old_hourly
import tests.reference.time_series_training_340b699 as old_training

ROOT = Path(__file__).resolve().parents[1]
REAL_FILES = {
    "glasgow_gd0801": ROOT / "data/real/glasgow/TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv",
    "i94_minneapolis": ROOT / "data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv",
}


def synthetic_frame() -> pd.DataFrame:
    """Weather-like hourly rows with repeated hours (disagreeing values) and long gaps."""
    rng = np.random.default_rng(20261221)
    times = pd.date_range("2024-01-01", periods=120 * 24, freq="h")
    hour = times.hour.to_numpy()
    weather = rng.choice(["Clear", "Clouds", "Rain", "Mist"], len(times), p=[0.4, 0.3, 0.2, 0.1])
    descriptions = {"Clear": "sky is clear", "Clouds": "broken clouds", "Rain": "light rain", "Mist": "mist"}
    frame = pd.DataFrame({
        "date_time": times,
        "is_holiday": np.where((times.month == 1) & (times.day == 1), "New Years Day", "None"),
        "air_pollution_index": rng.integers(10, 300, len(times)),
        "humidity": rng.integers(20, 100, len(times)),
        "wind_speed": rng.integers(0, 15, len(times)),
        "wind_direction": rng.integers(0, 360, len(times)),
        "visibility_in_miles": rng.integers(1, 10, len(times)),
        "dew_point": rng.integers(-5, 20, len(times)),
        "temperature": np.round(rng.normal(285, 8, len(times)), 2),
        "rain_p_h": np.round(np.where(weather == "Rain", rng.gamma(1.5, 1.0, len(times)), 0.0), 2),
        "snow_p_h": 0.0,
        "clouds_all": rng.integers(0, 100, len(times)),
        "weather_type": weather,
        "weather_description": [descriptions[item] for item in weather],
        "traffic_volume": np.round(3000 * (1 + 0.8 * np.sin((hour - 6) * 2 * np.pi / 24))
                                   + rng.normal(0, 150, len(times))).astype(int),
    })
    gaps = ((30, 1), (100, 3), (200, 6), (500, 24), (900, 72), (1400, 240))
    drop = np.concatenate([np.arange(start, start + length) for start, length in gaps])
    frame = frame.drop(index=drop)
    repeated = frame.sample(60, random_state=7).copy()
    repeated["weather_type"] = "Snow"
    repeated["weather_description"] = "light snow"
    repeated["humidity"] = repeated["humidity"] + 3
    frame = pd.concat([frame, repeated]).sort_values("date_time", kind="stable")
    frame["date_time"] = frame["date_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return frame.reset_index(drop=True)


def without_clock(report: dict) -> dict:
    return {key: value for key, value in report.items() if key != "created_at"}


class _Prepared:
    """Run each version once per dataset; every test reuses the results."""

    cache: dict = {}

    @classmethod
    def get(cls, name):
        if name not in cls.cache:
            raw = synthetic_frame() if name == "synthetic" else pd.read_csv(REAL_FILES[name])
            results = {"raw": raw}
            for label, hourly_module, features_module in (("old", old_hourly, old_features),
                                                          ("new", new_hourly, new_features)):
                hourly, audit, report = hourly_module.prepare_hourly_time_series(raw.copy())
                features, feature_report = features_module.create_time_series_features(hourly, audit)
                results[label] = {"hourly": hourly, "audit": audit, "report": report,
                                  "features": features, "feature_report": feature_report}
            cls.cache[name] = results
        return cls.cache[name]


DATASETS = ("glasgow_gd0801", "i94_minneapolis", "synthetic")


class ProblemProfileEquivalenceTests(unittest.TestCase):
    def each(self):
        for name in DATASETS:
            with self.subTest(dataset=name):
                yield name, _Prepared.get(name)

    def test_hourly_rows_audit_and_quality_report_match_the_previous_code(self):
        for _name, data in self.each():
            pd.testing.assert_frame_equal(data["new"]["hourly"], data["old"]["hourly"], check_exact=True)
            pd.testing.assert_frame_equal(data["new"]["audit"], data["old"]["audit"], check_exact=True)
            self.assertEqual(without_clock(data["new"]["report"]), without_clock(data["old"]["report"]))

    def test_lag_and_rolling_feature_table_matches_the_previous_code(self):
        for _name, data in self.each():
            pd.testing.assert_frame_equal(data["new"]["features"], data["old"]["features"], check_exact=True)
            self.assertEqual(without_clock(data["new"]["feature_report"]),
                             without_clock(data["old"]["feature_report"]))

    def test_legacy_tree_training_rows_match_the_previous_code(self):
        for _name, data in self.each():
            for options in ({}, {"drop_first": False, "dropna": False}):
                expected = old_preprocess.preprocess(data["raw"].copy(), **options)
                actual = new_preprocess.preprocess(data["raw"].copy(), **options)
                pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    def test_legacy_tree_serving_rows_match_the_previous_code(self):
        for _name, data in self.each():
            trained = old_preprocess.preprocess(data["raw"].copy())

            class Model:
                feature_names_in_ = np.array(trained.drop(columns=["traffic_volume", "date_time"]).columns)

            rows = data["raw"].tail(72).drop(columns=["traffic_volume"]).to_dict("records")
            pd.testing.assert_frame_equal(new_inference.prepare_frame(rows, Model()),
                                          old_inference.prepare_frame(rows, Model()), check_exact=True)

    def test_tree_time_series_matrix_matches_the_previous_code(self):
        self.assertEqual(new_training.BASELINE_COLUMNS, old_training.BASELINE_COLUMNS)
        for _name, data in self.each():
            outputs = []
            for module, label in ((old_training, "old"), (new_training, "new")):
                prepared = module.prepare_feature_data(data[label]["features"])
                features, target, timestamps = module.split_features_and_target(prepared)
                matrix = module.build_preprocessor(list(features.columns)).fit_transform(features)
                outputs.append((matrix, target, timestamps))
            np.testing.assert_array_equal(outputs[1][0], outputs[0][0])
            pd.testing.assert_series_equal(outputs[1][1], outputs[0][1], check_exact=True)
            pd.testing.assert_series_equal(outputs[1][2], outputs[0][2], check_exact=True)

    def test_neural_sequence_inputs_match_the_previous_code(self):
        self.assertEqual(new_sequence.SEQUENCE_NUMERIC_COLUMNS, old_sequence.SEQUENCE_NUMERIC_COLUMNS)
        for _name, data in self.each():
            old_source = old_sequence.prepare_sequence_source(data["old"]["hourly"], data["old"]["audit"])
            new_source = new_sequence.prepare_sequence_source(data["new"]["hourly"], data["new"]["audit"])
            pd.testing.assert_frame_equal(new_source, old_source, check_exact=True)
            indices = old_lstm.get_eligible_target_indices(old_source, sequence_length=168)
            train = indices[: int(len(indices) * 0.7)]
            old_fit = old_lstm.fit_sequence_preprocessors(old_source, train)
            new_fit = new_lstm.fit_sequence_preprocessors(new_source, train)
            for key in ("numeric_feature_names", "weather_feature_names", "sequence_feature_names",
                        "last_train_history_time"):
                self.assertEqual(new_fit[key], old_fit[key])
            np.testing.assert_array_equal(new_fit["feature_scaler"].mean_, old_fit["feature_scaler"].mean_)
            np.testing.assert_array_equal(new_fit["target_scaler"].scale_, old_fit["target_scaler"].scale_)
            np.testing.assert_array_equal(new_sequence.transform_sequence_source(new_source, new_fit),
                                          old_sequence.transform_sequence_source(old_source, old_fit))

    def test_next_hour_forecast_row_matches_the_previous_code(self):
        for _name, data in self.each():
            merged = data["old"]["hourly"].merge(data["old"]["audit"], on="date_time")
            history_rows, upcoming = merged.iloc[-600:-24], merged.iloc[-24:]
            rows = []
            for module in (old_ts_inference, new_ts_inference):
                history = module.TrafficHistory.from_dataframe(history_rows)
                built = []
                for record in upcoming.to_dict("records"):
                    exogenous = {key: record[key] for key in module.EXOGENOUS_COLUMNS}
                    built.append(module.build_next_hour_feature_row(record["date_time"], exogenous, history))
                    history.append(record["date_time"], record["traffic_volume"], record["target_observed"])
                rows.append(pd.concat(built, ignore_index=True))
            pd.testing.assert_frame_equal(rows[1], rows[0], check_exact=True)

    def test_feature_groups_match_the_previous_code(self):
        names = set()
        for _name, data in self.each():
            names.update(old_preprocess.preprocess(data["raw"].copy()).columns)
            names.update(data["old"]["features"].columns)
        for name in sorted(names):
            self.assertEqual(new_selection.feature_group(name), old_selection.feature_group(name), name)
        self.assertEqual(tuple(new_selection.ALWAYS_KEEP_GROUPS), tuple(old_selection.ALWAYS_KEEP_GROUPS))

    def test_traffic_column_declarations_match_the_previous_code(self):
        for constant in ("TIME_COLUMN", "TARGET_COLUMN", "NUMERIC_FEATURE_COLUMNS", "CATEGORICAL_COLUMNS",
                         "ORIGINAL_COLUMN_ORDER", "METADATA_COLUMNS", "REQUIRED_COLUMNS", "ROUNDING_RULES",
                         "INTEGER_OUTPUT_COLUMNS"):
            self.assertEqual(getattr(new_hourly, constant), getattr(old_hourly, constant), constant)
        self.assertEqual(new_ts_inference.EXOGENOUS_COLUMNS, old_ts_inference.EXOGENOUS_COLUMNS)
        self.assertEqual(new_training.CATEGORICAL_COLUMNS, old_training.CATEGORICAL_COLUMNS)


if __name__ == "__main__":
    unittest.main()
