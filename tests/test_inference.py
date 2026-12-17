import unittest

import numpy as np
import pandas as pd

from src.inference import MissingFeatureError, prepare_frame, prepare_input
from src.preprocess import preprocess


class DummyModel:
    """Model giả chỉ cung cấp danh sách feature mà inference cần căn chỉnh."""

    feature_names_in_ = np.array(
        [
            "air_pollution_index",
            "humidity",
            "hour",
            "weather_type_Clouds",
        ]
    )


class InferencePreparationTests(unittest.TestCase):
    def test_prepare_input_aligns_columns_with_model(self):
        raw_input = {
            "date_time": "2013-12-01 08:00:00",
            "is_holiday": None,
            "air_pollution_index": 121,
            "humidity": 89,
            "wind_speed": 2,
            "wind_direction": 329,
            "visibility_in_miles": 1,
            "dew_point": 1,
            "temperature": 40,
            "rain_p_h": 0,
            "snow_p_h": 0,
            "clouds_all": 40,
            "weather_type": "Clouds",
            "weather_description": "scattered clouds",
        }

        prepared = prepare_input(raw_input, DummyModel())

        self.assertEqual(
            list(prepared.columns),
            list(DummyModel.feature_names_in_),
        )
        self.assertEqual(prepared.iloc[0]["hour"], 8)
        # Before 17/12/2026 a single row dropped its own category (drop_first on the
        # batch), so a real "Clouds" hour reached the model as weather_type_Clouds = 0.
        self.assertEqual(
            prepared.iloc[0]["weather_type_Clouds"],
            1,
        )


def raw_row(hour, weather_type, **changes):
    row = {
        "date_time": f"2013-12-01 {hour:02d}:00:00", "is_holiday": None, "air_pollution_index": 121,
        "humidity": 89, "wind_speed": 2, "wind_direction": 329, "visibility_in_miles": 1, "dew_point": 1,
        "temperature": 40, "rain_p_h": 0, "snow_p_h": 0, "clouds_all": 40, "weather_type": weather_type,
        "weather_description": "x",
    }
    row.update(changes)
    return row


class TrainedEncodingModel:
    """Columns exactly as training made them: "Clear" is the training baseline (dropped)."""

    def __init__(self):
        training = pd.DataFrame([raw_row(h, w) for h, w in enumerate(["Clear", "Clouds", "Rain", "Snow"])])
        training["traffic_volume"] = 1
        encoded = preprocess(training)            # the training defaults: drop_first=True
        self.feature_names_in_ = np.array(encoded.drop(columns=["traffic_volume", "date_time"]).columns)


class ServingEncodingMatchesTrainingTests(unittest.TestCase):
    def setUp(self):
        self.model = TrainedEncodingModel()
        self.assertNotIn("weather_type_Clear", self.model.feature_names_in_)

    def test_a_batch_without_the_training_baseline_keeps_every_real_category(self):
        # No "Clear" (the training baseline) here: drop_first on this batch used to drop
        # "Clouds" instead, so the Clouds hour looked like the baseline to the model.
        features = prepare_frame([raw_row(1, "Clouds"), raw_row(2, "Rain")], self.model)
        self.assertEqual(features["weather_type_Clouds"].tolist(), [1, 0])
        self.assertEqual(features["weather_type_Rain"].tolist(), [0, 1])
        self.assertEqual(features["weather_type_Snow"].tolist(), [0, 0])

    def test_serving_reproduces_the_training_encoding_row_by_row(self):
        rows = [raw_row(h, w) for h, w in enumerate(["Clear", "Clouds", "Rain", "Snow"])]
        training = pd.DataFrame(rows)
        training["traffic_volume"] = 1
        expected = preprocess(training).drop(columns=["traffic_volume", "date_time"])
        for position, row in enumerate(rows):
            with self.subTest(weather=row["weather_type"]):
                got = prepare_input(row, self.model)
                self.assertEqual(got.iloc[0].astype(float).tolist(),
                                 expected.iloc[position][got.columns].astype(float).tolist())

    def test_a_missing_model_input_raises_instead_of_dropping_the_row(self):
        with self.assertRaises(MissingFeatureError) as caught:
            prepare_frame([raw_row(1, "Rain"), raw_row(2, "Rain", humidity=None)], self.model)
        self.assertEqual(caught.exception.columns, ["humidity"])
        self.assertEqual(caught.exception.rows, [1])

    def test_training_defaults_are_unchanged(self):
        frame = pd.DataFrame([raw_row(1, "Clear"), raw_row(2, "Rain", humidity=None)])
        frame["traffic_volume"] = 1
        encoded = preprocess(frame)
        self.assertNotIn("weather_type_Clear", encoded.columns)
        self.assertEqual(len(encoded), 1)   # dropna still applies to training


if __name__ == "__main__":
    unittest.main()
