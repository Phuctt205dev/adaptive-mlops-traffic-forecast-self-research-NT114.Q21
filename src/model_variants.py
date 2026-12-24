"""Shared model selection names; no fitting, framework or storage imports."""

TREE_LAG_VARIANTS = {
    "random_forest_lag": "RandomForest",
    "xgboost_lag": "XGBoost",
    "lightgbm_lag": "LightGBM",
}
RECURRENT_VARIANTS = {"lstm": "LSTM", "gru": "GRU"}
PRODUCTION_MODEL_VARIANTS = (*TREE_LAG_VARIANTS, *RECURRENT_VARIANTS)
DEFAULT_PRODUCTION_MODEL_VARIANTS = tuple(PRODUCTION_MODEL_VARIANTS)

# ``model_family`` of the trees: what they see, and so how the backend serves them.
DAY_AHEAD_TREES = "tree_day_ahead"          # what is known at 00:00 of the day they forecast (E10)
WEATHER_CALENDAR_TREES = "legacy_sklearn"   # the calendar and the actual weather of the forecast hour


def normalize_selected_models(selected_models):
    if not selected_models:
        return list(DEFAULT_PRODUCTION_MODEL_VARIANTS)
    normalized = []
    for model in selected_models:
        value = str(model).strip().lower()
        if value not in PRODUCTION_MODEL_VARIANTS:
            raise ValueError(f"Unsupported training model variant: {model}.")
        if value not in normalized:
            normalized.append(value)
    return normalized
