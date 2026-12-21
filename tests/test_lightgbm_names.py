"""LightGBM models with category names that contain spaces (21/12/2026).

Bike rentals has weather categories such as "Heavy rain or snow". LightGBM stores the
one-hot column ``weather_situation_Heavy rain or snow`` as
``weather_situation_Heavy_rain_or_snow``. Before this fix:
- serving reindexed to the stored names and filled the rain columns with 0, so every
  rainy hour was forecast as a dry one;
- the SHAP report failed ("SHAP feature order differs from the saved model"), which is
  what the first bike training run showed for LightGBM.
"""
import json
import os
import tempfile
import unittest

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src import shap_reporting
from src.inference import match_model_names, prepare_frame, stored_name
from src.preprocess import preprocess
from src.problem_profiles import BIKE_RENTALS, TRAFFIC

SITUATIONS = ["Clear", "Mist", "Light rain or snow", "Heavy rain or snow"]


def bike_rows(count=600, seed=0):
    rng = np.random.default_rng(seed)
    situation = rng.choice(SITUATIONS, size=count)
    frame = pd.DataFrame({
        "date_time": pd.date_range("2012-01-01", periods=count, freq="h"),
        "is_holiday": "None",
        "temperature": rng.normal(15, 8, count).round(2),
        "feels_like_temperature": rng.normal(15, 9, count).round(2),
        "humidity": rng.integers(20, 100, count),
        "wind_speed": rng.uniform(0, 30, count).round(1),
        "weather_situation": situation,
    })
    # Rain lowers rentals a lot, so a model that cannot see rain is clearly wrong.
    rain = np.isin(situation, ["Light rain or snow", "Heavy rain or snow"])
    frame["rentals"] = (300 - 250 * rain + rng.normal(0, 5, count)).round()
    return frame


class LightGBMNameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = bike_rows()
        encoded = preprocess(cls.rows.copy(), profile=BIKE_RENTALS)  # training encoding (drop_first)
        cls.features = encoded.drop(columns=["rentals", "date_time"])
        cls.model = lgb.LGBMRegressor(n_estimators=60, min_child_samples=5, verbose=-1, random_state=0)
        cls.model.fit(cls.features, encoded["rentals"])

    def test_lightgbm_stores_the_names_with_underscores(self):
        self.assertIn("weather_situation_Heavy rain or snow", self.features.columns)
        self.assertIn("weather_situation_Heavy_rain_or_snow", list(self.model.feature_names_in_))

    def test_serving_sees_rain_and_forecasts_like_training(self):
        rainy = self.rows[self.rows["weather_situation"] == "Heavy rain or snow"].head(5)
        served = prepare_frame(rainy.drop(columns=["rentals"]).to_dict("records"), self.model, BIKE_RENTALS)
        self.assertTrue((served["weather_situation_Heavy_rain_or_snow"] == 1).all())
        trained = self.features.loc[rainy.index].rename(columns=stored_name)
        np.testing.assert_array_equal(self.model.predict(served), self.model.predict(trained))
        self.assertLess(self.model.predict(served).mean(), 150)  # rainy hours, not dry ones

    def test_traffic_names_are_never_renamed(self):
        traffic_columns = ["temperature", "weather_type_Clouds", "weather_type_Rain", "is_holiday", "hour_sin"]
        self.assertEqual(match_model_names(traffic_columns, traffic_columns), {})
        self.assertEqual(match_model_names(["a b"], ["a b"]), {})  # known as is: kept
        self.assertEqual(TRAFFIC.categorical_features, ("weather_type", "weather_description"))

    def test_shap_report_completes_for_spaced_names(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pkl")
            joblib.dump(self.model, path)
            report = shap_reporting.explain_saved_model(
                self.model, self.features, model_name="LightGBM", model_path=path,
                output_path=os.path.join(directory, "shap.json"), output_units="rentals")
            with open(os.path.join(directory, "shap.json"), encoding="utf-8") as handle:
                saved = json.load(handle)
        self.assertEqual(report["status"], "completed", report)
        self.assertIn("weather_situation_Heavy_rain_or_snow", saved["feature_names"])
        self.assertEqual(len(saved["importance"]), len(self.features.columns))

    def test_shap_still_refuses_a_real_column_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pkl")
            joblib.dump(self.model, path)
            shuffled = self.features[list(reversed(self.features.columns))]
            report = shap_reporting.explain_saved_model(
                self.model, shuffled, model_name="LightGBM", model_path=path,
                output_path=os.path.join(directory, "shap.json"), output_units="rentals")
        self.assertEqual(report["status"], "failed")


if __name__ == "__main__":
    unittest.main()
