import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import AppDialog from "../AppDialog.jsx";
import { GPU_TRAINING_LOCKED, localTrainingUsable, trainingWindowProblem } from "../trainingConfiguration.js";
import { defaultTrainingModels, trainingModelOptions } from "../lib/models.js";

export default function TrainModelModal({
  dataset,
  trainForm,
  initialSelectedModels = defaultTrainingModels,
  title = "Select models",
  eyebrow = "Training",
  submitVerb = "Train",
  allowLocal = true,
  checkWindow = false,
  onClose,
  onSubmit,
}) {
  const [selectedModels, setSelectedModels] = useState(initialSelectedModels);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [capabilities, setCapabilities] = useState(null);
  const [backend, setBackend] = useState("kaggle");
  const submitLock = useRef(false);
  const [requestId] = useState(() => crypto.randomUUID());
  const cloudAvailable = capabilities?.cloud_training;
  const backendAvailable = backend === "local" ? localTrainingUsable(capabilities) : capabilities?.cloud_training === true;
  // A retrain keeps the window the system chose; a manual run follows the 60/30-day rules.
  const windowProblem = checkWindow ? trainingWindowProblem(trainForm, dataset) : "";

  useEffect(() => {
    const controller = new AbortController();
    api.trainingCapabilities({ signal: controller.signal })
      .then((result) => { if (!controller.signal.aborted) setCapabilities(result); })
      .catch(() => { if (!controller.signal.aborted) setCapabilities({ cloud_training: false, local_training: false,
        local_unavailable_reason: "Training availability could not be checked. Close and reopen this window to try again." }); });
    return () => controller.abort();
  }, []);

  function toggleModel(modelId) {
    setSelectedModels((current) => (
      current.includes(modelId)
        ? current.filter((item) => item !== modelId)
        : [...current, modelId]
    ));
  }

  async function submit(event) {
    event.preventDefault();
    if (submitLock.current) return;
    setError("");
    if (!selectedModels.length) {
      setError("Select at least one model.");
      return;
    }
    if (windowProblem) {
      setError(windowProblem);
      return;
    }
    if (!backendAvailable) {
      setError(`${backend === "local" ? "Local" : "Kaggle"} training is not available. Please try again later or contact an administrator.`);
      return;
    }
    setSubmitting(true);
    submitLock.current = true;
    try {
      await onSubmit(dataset, selectedModels, {
        ...trainForm,
        training_backend: allowLocal ? backend : "kaggle",
        request_id: requestId,
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
      submitLock.current = false;
    }
  }

  const footer = <>
    <button className="secondary app-dialog-cancel" type="button" disabled={submitting} onClick={onClose}>Close</button>
    <button type="submit" disabled={submitting || !selectedModels.length || !backendAvailable || Boolean(windowProblem)}>
      {submitting ? "Triggering..." : `${submitVerb} ${selectedModels.length} model${selectedModels.length > 1 ? "s" : ""} on ${backend === "local" ? "Local" : "Kaggle"}`}
    </button>
  </>;

  return (
    <AppDialog as="form" onSubmit={submit} title={title} eyebrow={eyebrow} size="large" className="train-modal-card"
      busy={submitting} onClose={onClose} footer={footer}>
      <div className="train-modal-body">
        <div className="train-modal-dataset">
          <strong>{dataset.original_filename}</strong>
          <span>Training window: {trainForm.train_start_date || "-"} - {trainForm.train_end_date || "-"}</span>
          {windowProblem && <span className="train-window-problem" role="alert">{windowProblem} Change the dates in Training configuration.</span>}
        </div>

        <div className="training-header-actions">
          <span className="field-label">Training location</span>
          {allowLocal ? <fieldset className="training-backend-picker" aria-label="Training location" disabled={submitting}>
            <label className={backend === "kaggle" ? "is-selected" : ""}>
              <input type="radio" name="training-backend" value="kaggle" checked={backend === "kaggle"}
                disabled={capabilities !== null && cloudAvailable !== true} onChange={() => setBackend("kaggle")} />
              Cloud · Kaggle
            </label>
            <label className={backend === "local" ? "is-selected" : ""} title={capabilities?.local_unavailable_reason || "Training on your RKE2 cluster"}>
              <input type="radio" name="training-backend" value="local" checked={backend === "local"}
                disabled={!localTrainingUsable(capabilities)} onChange={() => setBackend("local")} />
              Local · RKE2
            </label>
          </fieldset> : <span className="training-backend-fixed">Kaggle · Retraining</span>}
        </div>

        <p className={`training-location-note ${capabilities && !backendAvailable ? "is-unavailable" : ""}`} role="status">
          {capabilities === null ? "Checking training availability…"
              : !backendAvailable ? `${backend === "local" ? "Local" : "Kaggle"} training is unavailable. Please try again later or contact an administrator.`
              : backend === "local" ? "Models will train on your RKE2 cluster, one job per model. Jobs wait when resources are busy."
                : "Models will train on Kaggle. Your system receives the results."}
          {allowLocal && capabilities && !localTrainingUsable(capabilities) && capabilities.local_unavailable_reason
            && <span className="training-location-reason"> {capabilities.local_unavailable_reason}</span>}
        </p>

        <fieldset className="model-picker" disabled={submitting}>
          <legend className="field-label">Models</legend>
          {trainingModelOptions.map((option) => (
            <label className="model-option" key={option.id}>
              <input
                type="checkbox"
                checked={selectedModels.includes(option.id)}
                onChange={() => toggleModel(option.id)}
              />
              <span>
                <strong>{option.label}</strong>
                <small>{option.group}</small>
              </span>
            </label>
          ))}
        </fieldset>

        <dl className="fairness-panel">
          <div>
            <dt>CV folds</dt>
            <dd>{trainForm.cv_splits}</dd>
          </div>
          <div>
            <dt>Final test</dt>
            <dd>{Number(trainForm.final_test_ratio || 0.15) * 100}%</dd>
          </div>
          <div>
            <dt>Training location</dt>
            <dd>{backend === "local" ? "Local · RKE2 CPU" : "Cloud · Kaggle"}</dd>
          </div>
          {backend !== "local" && <div>
            <dt>LSTM/GRU hardware</dt>
            <dd>{trainForm.neural_accelerator === "gpu" && !GPU_TRAINING_LOCKED ? "Kaggle GPU" : "Kaggle CPU"}</dd>
          </div>}
        </dl>

        <p className="muted small">
          Selection uses the same train window, expanding-window CV folds, and CV mean MAE for every selected model. Final Test is reported only.
        </p>

        {error && <div className="alert alert-error" role="alert">{error}</div>}
      </div>
    </AppDialog>
  );
}
