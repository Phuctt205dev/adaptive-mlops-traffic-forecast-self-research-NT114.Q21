import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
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

  return (
    <div className="modal-backdrop" role="presentation" onClick={submitting ? undefined : onClose}>
      <form className="modal-card train-modal-card" onSubmit={submit} onClick={(event) => event.stopPropagation()}>
        <div className="modal-header">
          <div>
            <p className="eyebrow">{eyebrow}</p>
            <h2>{title}</h2>
          </div>
          <div className="training-header-actions">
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
            <button className="secondary" type="button" disabled={submitting} onClick={onClose}>Close</button>
          </div>
        </div>

        <p className={`training-location-note ${capabilities && !backendAvailable ? "is-unavailable" : ""}`} role="status">
          {capabilities === null ? "Checking training availability…"
              : !backendAvailable ? `${backend === "local" ? "Local" : "Kaggle"} training is unavailable. Please try again later or contact an administrator.`
              : backend === "local" ? "Models will train on your RKE2 cluster, one job per model. Jobs wait when resources are busy."
                : "Models will train on Kaggle. Your system receives the results."}
          {allowLocal && capabilities && !localTrainingUsable(capabilities) && capabilities.local_unavailable_reason
            && <span className="training-location-reason"> {capabilities.local_unavailable_reason}</span>}
        </p>

        <div className="train-modal-dataset">
          <strong>{dataset.original_filename}</strong>
          <span>Training window: {trainForm.train_start_date || "-"} - {trainForm.train_end_date || "-"}</span>
          {windowProblem && <span className="train-window-problem" role="alert">{windowProblem} Change the dates in Training configuration.</span>}
        </div>

        <div className="model-picker">
          {trainingModelOptions.map((option) => (
            <label className="model-option" key={option.id}>
              <input
                type="checkbox"
                checked={selectedModels.includes(option.id)}
                disabled={submitting}
                onChange={() => toggleModel(option.id)}
              />
              <span>
                <strong>{option.label}</strong>
                <small>{option.group}</small>
              </span>
            </label>
          ))}
        </div>

        <div className="fairness-panel">
          <div>
            <span>CV folds</span>
            <strong>{trainForm.cv_splits}</strong>
          </div>
          <div>
            <span>Final test</span>
            <strong>{Number(trainForm.final_test_ratio || 0.15) * 100}%</strong>
          </div>
          <div>
            <span>Training location</span>
            <strong>{backend === "local" ? "Local · RKE2 CPU" : "Cloud · Kaggle"}</strong>
          </div>
          {backend !== "local" && <div>
            <span>LSTM/GRU hardware</span>
            <strong>{trainForm.neural_accelerator === "gpu" && !GPU_TRAINING_LOCKED ? "Kaggle GPU" : "Kaggle CPU"}</strong>
          </div>}
        </div>

        <p className="muted">
          Selection uses the same train window, expanding-window CV folds, and CV mean MAE for every selected model. Final Test is reported only.
        </p>

        {error && <div className="alert alert-error">{error}</div>}
        <button disabled={submitting || !selectedModels.length || !backendAvailable || Boolean(windowProblem)}>
          {submitting ? "Triggering..." : `${submitVerb} ${selectedModels.length} model${selectedModels.length > 1 ? "s" : ""} on ${backend === "local" ? "Local" : "Kaggle"}`}
        </button>
      </form>
    </div>
  );
}
