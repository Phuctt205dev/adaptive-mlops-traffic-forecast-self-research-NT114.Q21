// Training Monitor history (K2 question 6.2): say why a run failed and what to do,
// from the facts the backend stores (failed part, operation, category, file and line).

const PARTS = { tree: "The tree models (Random Forest, XGBoost, LightGBM)", lstm: "LSTM", gru: "GRU" };
const DATA_CHECK_FILES = new Set(["pipeline.py", "time_series_cross_validation.py", "preprocess.py"]);
const words = (value) => String(value || "").replaceAll("_", " ");

function where(failure) {
  return failure?.source ? ` (${failure.error_type || "Error"} in ${failure.source}${failure.line ? `, line ${failure.line}` : ""})` : "";
}

function kaggleProblem(failure) {
  const during = failure?.operation ? ` during ${words(failure.operation)}` : "";
  switch (failure?.category) {
    case "connect_timeout":
    case "read_timeout":
      return { reason: `Kaggle could not be reached: the connection timed out${during}.`,
        action: "Check the internet connection and Kaggle's status page, then press Retry on Kaggle." };
    case "http_error":
      return failure.http_status === 401 || failure.http_status === 403
        ? { reason: `Kaggle refused access (HTTP ${failure.http_status}${during}).`,
          action: "Check that the Kaggle account and API token stored in the cluster are still valid, then retry." }
        : { reason: `Kaggle answered with an error (HTTP ${failure.http_status || "unknown"}${during}).`,
          action: "Wait a few minutes and retry on Kaggle." };
    case "control_rejected":
      return { reason: `Kaggle rejected the training notebook${during}.`,
        action: "Check the Kaggle account's weekly quota and notebook limits, then retry." };
    case "queue_timeout":
      return { reason: "Kaggle did not start the notebook within 15 minutes.",
        action: "Retry later, or choose CPU for LSTM and GRU (Advanced → Kaggle hardware)." };
    default:
      return { reason: `Kaggle could not run this job${failure?.category ? ` (${words(failure.category)}${during})` : ""}.`,
        action: "Retry on Kaggle later. Local training is never started automatically." };
  }
}

export function failureExplanation(item) {
  const failure = item?.failure;
  const part = PARTS[failure?.branch] || "One model group";
  switch (item?.error_code) {
    case "admin_cancelled":
      return { reason: "Stopped by an administrator.", action: "Nothing to fix. Train again if you still need this model." };
    case "kaggle_queue_timeout":
      return kaggleProblem({ category: "queue_timeout" });
    case "cloud_unavailable":
      return kaggleProblem(failure);
    case "training_failed":
      if (failure?.error_type === "ValueError" && DATA_CHECK_FILES.has(failure.source)) {
        return { reason: `${part} stopped on a data check${where(failure)}. This usually means the training window has no or too few rows.`,
          action: "Check the dataset's date range and choose a training window inside it, then train again." };
      }
      if (failure?.error_type) {
        return { reason: `${part} stopped with an error${where(failure)}.`,
          action: "Retry once. If it fails again, send this line to the developer." };
      }
      return { reason: `${part} failed while training. No technical details were saved.`,
        action: "Retry once. If it fails again, check the dataset and the training window." };
    case "dispatch_failed":
      return { reason: "Airflow did not confirm that training started.", action: "Check that Airflow is running, then train again." };
    case "monitoring_timeout":
      return { reason: "The system lost track of the training status.", action: "Wait a few minutes; if nothing changes, stop the run and train again." };
    case "artifact_invalid":
    case "publication_failed":
      return { reason: "The returned model files did not pass the safety checks, so nothing was saved.", action: "Train again. If it repeats, send this line to the developer." };
    case "worker_restarted":
      return { reason: "A training service restarted before the result was confirmed.", action: "Train again." };
    case "cleanup_failed":
      return { reason: "Removal of temporary training files is not confirmed yet.", action: "Wait a few minutes; the system keeps checking." };
    default:
      return item?.error_message ? { reason: item.error_message, action: "" } : null;
  }
}

const RESULTS = { completed: "Saved", failed: "Failed", cancelled: "Stopped" };

export function historyResult(item) {
  if (item?.state === "completed") return item.model_version ? `Saved ${item.model_version}` : "Saved";
  return RESULTS[item?.state] || "In progress";
}
