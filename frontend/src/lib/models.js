// Model names and comparison helpers shared by the Datasets, Models and Drift pages.

export const trainingModelOptions = [
  {
    id: "random_forest_lag",
    label: "Random Forest",
    group: "Tree models",
  },
  {
    id: "xgboost_lag",
    label: "XGBoost",
    group: "Tree models",
  },
  {
    id: "lightgbm_lag",
    label: "LightGBM",
    group: "Tree models",
  },
  {
    id: "lstm",
    label: "LSTM",
    group: "Deep learning",
  },
  {
    id: "gru",
    label: "GRU",
    group: "Deep learning",
  },
];

export const defaultTrainingModels = trainingModelOptions.map((option) => option.id);

export function modelComparisonRows(model) {
  const rows = model.model_comparison || model.training_configuration?.model_comparison || [];
  return rows.length
    ? rows
    : [{
      model_name: model.variant,
      validation_MAE: model.cv_mean_mae,
      validation_MAE_std: model.cv_std_mae,
      test_MAE: model.final_test_mae,
      inference_supported: true,
    }];
}

export function metricText(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(2) : "-";
}

export function modelDisplayName(value) {
  const normalized = String(value || "").toLowerCase();
  const labels = {
    random_forest_lag: "Random Forest",
    random_forest: "Random Forest",
    randomforest: "Random Forest",
    xgboost_lag: "XGBoost",
    xgboost: "XGBoost",
    lightgbm_lag: "LightGBM",
    lightgbm: "LightGBM",
    lstm: "LSTM",
    gru: "GRU",
  };
  if (labels[normalized]) return labels[normalized];
  return String(value || "-").replace(/_lag$/i, "").replace(/_/g, " ");
}

export function selectedModelSummary(configuration) {
  const selected = configuration?.selected_models || configuration?.selected_from_candidates || [];
  return selected.length ? selected.map(modelDisplayName).join(", ") : "-";
}

export function comparisonRole(item, parentModel) {
  if (item.selected || item.model_name === parentModel.variant) return "Selected";
  if (item.inference_supported === false || item.benchmark_only) return "Benchmark";
  return "Candidate";
}

export function isDriftRetrainedModel(model) {
  return model.training_configuration?.trigger_source === "feature_drift";
}
