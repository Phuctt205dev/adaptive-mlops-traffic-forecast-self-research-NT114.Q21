import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import ActivateCheckDialog from "../ActivateCheckDialog.jsx";
import { activationDecision, lastWeekWarning } from "../activationCheck.js";
import CleanupDialog from "../CleanupDialog.jsx";
import { readPendingCleanup } from "../cleanupProgress.js";
import { belongsToRegion } from "../regionScope.js";
import Icon from "../components/Icon.jsx";
import { Card, StatusBadge } from "../components/ui.jsx";
import { comparisonRole, isDriftRetrainedModel, metricText, modelComparisonRows, modelDisplayName, selectedModelSummary } from "../lib/models.js";
import { formatDate } from "../lib/time.js";
import { problemWords } from "../problemText.js";

export default function ModelManager({ selectedRegion, models, modelsLoading = false, loadModels, refreshModels, refreshRegions, userId }) {
  const [expandedModelId, setExpandedModelId] = useState("");
  const [deletingModelId, setDeletingModelId] = useState("");
  const [modelToDelete, setModelToDelete] = useState(() => readPendingCleanup(userId, "model"));
  const [actionError, setActionError] = useState("");
  const [actionNote, setActionNote] = useState("");
  const [checkingModelId, setCheckingModelId] = useState("");
  const [activationAsk, setActivationAsk] = useState(null);
  // The comparison can take seconds; its answer is dropped if the admin changed region meanwhile.
  const regionIdRef = useRef(selectedRegion?.id);
  regionIdRef.current = selectedRegion?.id;
  // The list is loaded when the page opens, so models trained meanwhile are shown.
  useEffect(() => {
    if (selectedRegion?.id) loadModels?.();
  }, [selectedRegion?.id, loadModels]);

  useEffect(() => {
    setExpandedModelId("");
    setActionError("");
    setActionNote("");
    setActivationAsk(null);
  }, [selectedRegion?.id]);

  async function switchModel(model, note = "") {
    await api.activateModel(model.id);
    setActionNote(note);
    try {
      await Promise.all([refreshModels(), refreshRegions()]);
    } catch (err) {
      setActionError(`${model.version} was activated, but the list could not be refreshed: ${err.message}`);
    }
  }

  // Compare with the serving model first; ask again only when the new one looks worse.
  async function activate(model) {
    if (!belongsToRegion(model, selectedRegion?.id) || checkingModelId) return;
    setActionError("");
    setActionNote("");
    setCheckingModelId(model.id);
    let decision;
    try {
      decision = activationDecision(await api.compareModel(model.id), null, problemWords(selectedRegion?.problem));
    } catch (err) {
      decision = activationDecision(null, err, problemWords(selectedRegion?.problem));
    } finally {
      setCheckingModelId("");
    }
    if (!belongsToRegion(model, regionIdRef.current)) return;
    if (decision.ask) {
      setActivationAsk({ model, decision });
      return;
    }
    try {
      await switchModel(model, decision.note);
    } catch (err) {
      setActionError(`Could not activate ${model.version}: ${err.message}`);
    }
  }

  return (
    <div className="grid model-management">
    <Card title="Model versions" subtitle={models.length ? `${models.length} version${models.length === 1 ? "" : "s"} for ${selectedRegion?.name || "this region"}` : undefined}>
      {actionError && <div className="alert alert-error" role="alert">{actionError}</div>}
      {actionNote && <div className="alert alert-success" role="status">{actionNote}</div>}
      {models.length ? (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Version</th>
                <th>Variant</th>
                <th className="num">CV MAE</th>
                <th className="num">Test MAE</th>
                <th>Status</th>
                <th>Created</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => {
                const expanded = expandedModelId === model.id;
                const weakerThanLastWeek = lastWeekWarning(model.training_configuration);
                return (
                  <React.Fragment key={model.id}>
                    <tr>
                      <td>{model.version}</td>
                      <td>{model.variant}</td>
                      <td className="num">{metricText(model.cv_mean_mae)}</td>
                      <td className="num">
                        {metricText(model.final_test_mae)}
                        {weakerThanLastWeek && <span className="last-week-warning" title={weakerThanLastWeek}>
                          Worse than last week
                        </span>}
                      </td>
                      <td>
                        <span className="status-cell">
                          <StatusBadge value={model.status} />
                          {isDriftRetrainedModel(model) && (
                            <span
                              className="drift-retrain-indicator"
                              title="Retrained after feature drift"
                            >
                              <Icon name="drift-retrain" />
                            </span>
                          )}
                        </span>
                      </td>
                      <td>{formatDate(model.created_at)}</td>
                      <td>
                        <div className="row-actions">
                          <button
                            className="secondary compact-button"
                            type="button"
                            aria-expanded={expanded}
                            onClick={() => setExpandedModelId(expanded ? "" : model.id)}
                          >
                            {expanded ? "Hide" : "Details"}
                          </button>
                          <button className="compact-button" disabled={Boolean(deletingModelId) || Boolean(checkingModelId) || model.id === selectedRegion?.active_model_version_id} onClick={() => activate(model)}>
                            {checkingModelId === model.id ? "Comparing…" : "Activate"}
                          </button>
                          <button className="danger compact-button" disabled={Boolean(deletingModelId)} onClick={() => setModelToDelete(model)}>
                            {deletingModelId === model.id ? "Deleting…" : "Delete"}
                          </button>
                        </div>
                      </td>
                    </tr>
                    {expanded && (
                      <tr className="model-details-row">
                        <td colSpan={7}>
                          <div className="model-comparison-panel">
                            <div className="model-comparison-meta">
                              <span>Training window: <strong>{model.training_configuration?.train_start_date || "-"} - {model.training_configuration?.train_end_date || "-"}</strong></span>
                              <span>Selected: <strong>{selectedModelSummary(model.training_configuration)}</strong></span>
                              <span>Training location: <strong>{model.training_configuration?.training_backend === "local" ? "Local · RKE2" : model.training_configuration?.training_backend === "kaggle" ? "Kaggle" : "Not recorded"}</strong></span>
                              {model.training_configuration?.retry_of && <span>Created by retrying an earlier run</span>}
                            </div>
                            {weakerThanLastWeek && <div className="alert alert-error" role="note">{weakerThanLastWeek} A simple
                              guess beats this model; check the Model Quality tab before activating it.</div>}
                            <div className="table-wrap"><table className="nested-table">
                              <thead>
                                <tr>
                                  <th>Model</th>
                                  <th>CV MAE</th>
                                  <th>Test MAE</th>
                                  <th>Role</th>
                                </tr>
                              </thead>
                              <tbody>
                                {modelComparisonRows(model).map((item, index) => (
                                  <tr key={`${item.model_name || "model"}-${index}`}>
                                    <td>{modelDisplayName(item.model_name)}</td>
                                    <td>{metricText(item.validation_MAE)}</td>
                                    <td>{metricText(item.test_MAE)}</td>
                                    <td>{comparisonRole(item, model)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table></div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="muted empty-text">{modelsLoading ? "Loading models…" : "No models yet. Train one from the Datasets page."}</p>
      )}
    </Card>
    {modelToDelete && <CleanupDialog key={modelToDelete.id} kind="model" id={modelToDelete.id}
      userId={userId} subject={modelToDelete.subject || `${modelToDelete.version} · ${modelToDelete.variant}`}
      description="This model, its training output files and related predictions will be permanently deleted. Other models and the dataset will be kept. Deleting a serving model stops predictions until another model is activated."
      onBusyChange={(busy) => setDeletingModelId(busy ? modelToDelete.id : "")}
      onDeleted={() => Promise.all([refreshModels(), refreshRegions()])}
      onClose={() => setModelToDelete(null)} />}
    {activationAsk && <ActivateCheckDialog key={activationAsk.model.id} decision={activationAsk.decision}
      onConfirm={() => switchModel(activationAsk.model)} onClose={() => setActivationAsk(null)} />}
    </div>
  );
}
