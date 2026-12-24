"""Shared model selection names; no fitting, framework or storage imports."""

TREE_LAG_VARIANTS = {
    "random_forest_lag": "RandomForest",
    "xgboost_lag": "XGBoost",
    "lightgbm_lag": "LightGBM",
}
RECURRENT_VARIANTS = {"lstm": "LSTM", "gru": "GRU"}
PRODUCTION_MODEL_VARIANTS = (*TREE_LAG_VARIANTS, *RECURRENT_VARIANTS)
DEFAULT_PRODUCTION_MODEL_VARIANTS = tuple(PRODUCTION_MODEL_VARIANTS)

# ``model_family``: what a model sees, and so how the backend serves it.
DAY_AHEAD_TREES = "tree_day_ahead"          # what is known at 00:00 of the day they forecast (E10)
DAY_AHEAD_NETWORKS = "neural_day_ahead"     # LSTM and GRU with the same inputs and the same task (E11)
DAY_AHEAD_FAMILIES = (DAY_AHEAD_TREES, DAY_AHEAD_NETWORKS)
WEATHER_CALENDAR_TREES = "legacy_sklearn"   # trees before E10: the calendar and the actual weather of the forecast hour
HOURLY_NETWORKS = "neural_sequence"         # LSTM and GRU before E11: one hour ahead, knowing every hour before it
NETWORK_FAMILIES = (HOURLY_NETWORKS, DAY_AHEAD_NETWORKS)   # a .keras file and its preprocessor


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
