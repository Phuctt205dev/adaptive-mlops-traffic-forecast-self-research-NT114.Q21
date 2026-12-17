import React, { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api.js";
import { announceTrainingStarted } from "../trainingMonitorState.js";
import { holdPage } from "../pageProgress.js";
import { normalizeTrainingConfiguration } from "../trainingConfiguration.js";
import { decisionNote, driftStatusClass, driftStatusText, historyRetrainText, historyTrafficText, retrainReasonText, scheduleText, skipReasonText, trafficChange, windowTimeText } from "../driftText.js";
import Icon from "../components/Icon.jsx";
import { Card, StatusBadge, Table } from "../components/ui.jsx";
import TrainModelModal from "../components/TrainModelModal.jsx";
import { defaultTrainingModels } from "../lib/models.js";
import { formatDate, isoToDatetimeLocalValue, toDatetimeLocalFromDate } from "../lib/time.js";

function driftFeatureRows(check) {
  const features = check?.feature_drift_json?.features || {};
  return Object.entries(features)
    .map(([name, details]) => ({
      name,
      type: details.type || "-",
      metric: details.metric || "-",
      score: Number(details.value ?? 0),
      threshold: Number(details.threshold ?? 0),
      drifted: Boolean(details.drift),
    }))
    .sort((left, right) => Number(right.drifted) - Number(left.drifted) || right.score - left.score);
}

export default function DriftMonitor({ selectedRegion, refreshModels = async () => {}, refreshRegions = async () => {} }) {
  const usageRegionRef = useRef(selectedRegion?.id);
  usageRegionRef.current = selectedRegion?.id;
  const [modelFeatureUsage, setModelFeatureUsage] = useState(null);
  const [checks, setChecks] = useState([]);
  const [latest, setLatest] = useState(null);
  const [selectedCheck, setSelectedCheck] = useState(null);
  const [loading, setLoading] = useState(false);
  const [checking, setChecking] = useState(false);
  const [autoRetrain, setAutoRetrain] = useState(false);
  const [settingsLoading, setSettingsLoading] = useState(true);
  const [savingSettings, setSavingSettings] = useState(false);
  const [settingsConfirmed, setSettingsConfirmed] = useState(false);
  const [settingsReload, setSettingsReload] = useState(0);
  const [settingsError, setSettingsError] = useState("");
  const [currentEnd, setCurrentEnd] = useState(() => toDatetimeLocalFromDate(new Date()));
  const [productionWindow, setProductionWindow] = useState(null);
  const [historyExpanded, setHistoryExpanded] = useState(false);
  const [pendingWindowChange, setPendingWindowChange] = useState(false);
  const [retrainPlan, setRetrainPlan] = useState(null);
  const [message, setMessage] = useState("");
  const [messageType, setMessageType] = useState("info");
  // A drift check is one request; closing the page while it runs loses its answer on screen.
  useEffect(() => holdPage(checking), [checking]);

  function confirmedAutoRetrain(data, regionId) {
    if (data?.region_id !== regionId || typeof data?.auto_retrain !== "boolean") {
      throw new Error("The server returned an invalid region setting.");
    }
    return data.auto_retrain;
  }

  useEffect(() => {
    let cancelled = false;
    if (!selectedRegion?.id) return () => { cancelled = true; };
    setSettingsLoading(true);
    setSettingsConfirmed(false);
    setSettingsError("");
    api.driftSettings(selectedRegion.id)
      .then((data) => {
        const enabled = confirmedAutoRetrain(data, selectedRegion.id);
        if (!cancelled) {
          setAutoRetrain(enabled);
          setSettingsConfirmed(true);
        }
      })
      .catch((err) => {
        if (!cancelled) setSettingsError(err.message);
      })
      .finally(() => {
        if (!cancelled) setSettingsLoading(false);
      });
    return () => { cancelled = true; };
  }, [selectedRegion?.id, settingsReload]);

  async function saveAutoRetrain(enabled) {
    if (!selectedRegion?.id || settingsLoading || savingSettings || !settingsConfirmed) return;
    const previous = autoRetrain;
    setAutoRetrain(enabled);
    setSavingSettings(true);
    setSettingsError("");
    try {
      const data = await api.updateDriftSettings(selectedRegion.id, enabled);
      setAutoRetrain(confirmedAutoRetrain(data, selectedRegion.id));
    } catch (err) {
      // A lost PATCH response does not prove that the server rejected the save.
      try {
        const data = await api.driftSettings(selectedRegion.id);
        const actual = confirmedAutoRetrain(data, selectedRegion.id);
        setAutoRetrain(actual);
        if (actual !== enabled) setSettingsError(err.message);
      } catch {
        setAutoRetrain(previous);
        setSettingsConfirmed(false);
        setSettingsError(err.message);
      }
    } finally {
      setSavingSettings(false);
    }
  }

  async function refresh(options = {}) {
    const requestedRegionId = selectedRegion?.id;
    if (!selectedRegion?.id) {
      setChecks([]);
      setLatest(null);
      setSelectedCheck(null);
      setModelFeatureUsage(null);
      return null;
    }
    setLoading(true);
    setMessage("");
    try {
      const data = await api.driftChecks(selectedRegion.id);
      if (usageRegionRef.current !== requestedRegionId) return null;
      const items = data.items || [];
      setModelFeatureUsage(data.active_model_feature_usage || null);
      const nextLatest = data.latest || null;
      setChecks(items);
      setLatest(nextLatest);
      setSelectedCheck((current) => {
        if (current && items.some((check) => check.id === current.id)) {
          return items.find((check) => check.id === current.id);
        }
        return nextLatest;
      });
      if (options.syncWindow && data.latest?.current_end_at) {
        setCurrentEnd(isoToDatetimeLocalValue(data.latest.current_end_at));
        setPendingWindowChange(false);
      }
      return data;
    } catch (err) {
      setMessageType("error");
      setMessage(err.message);
      return null;
    } finally {
      if (usageRegionRef.current === requestedRegionId) setLoading(false);
    }
  }

  async function loadProductionWindow() {
    if (!selectedRegion?.id || !selectedRegion.active_model_version_id) {
      setProductionWindow(null);
      return null;
    }
    try {
      const window = await api.predictionWindow(selectedRegion.id);
      setProductionWindow(window);
      if (window.production_end_at) {
        setCurrentEnd(isoToDatetimeLocalValue(window.production_end_at));
        setPendingWindowChange(true);
      }
      return window;
    } catch (err) {
      setProductionWindow(null);
      setMessageType("error");
      setMessage(err.message);
      return null;
    }
  }

  useEffect(() => {
    refresh({ syncWindow: true });
    loadProductionWindow();
  }, [selectedRegion?.id, selectedRegion?.active_model_version_id]);

  async function runCheck(forceRetrain = false) {
    if (!selectedRegion?.id) return;
    const requestedCurrentEnd = currentEnd;
    setChecking(true);
    setMessage("");
    setPendingWindowChange(true);
    try {
      const result = await api.runDriftCheck(
        selectedRegion.id,
        {
          autoRetrain: forceRetrain ? true : autoRetrain,
          forceRetrain,
          currentEnd: requestedCurrentEnd || undefined,
        },
      );
      const nextLatest = result.checks?.[0] || null;
      if (nextLatest) {
        setLatest(nextLatest);
        setSelectedCheck(nextLatest);
        if (nextLatest.current_end_at) {
          setCurrentEnd(isoToDatetimeLocalValue(nextLatest.current_end_at));
        }
        setPendingWindowChange(false);
      }
      await refresh();
    } catch (err) {
      setMessageType("error");
      setMessage(err.message);
    } finally {
      setChecking(false);
    }
  }

  async function deleteCheck(checkId) {
    if (!selectedRegion?.id) return;
    await api.deleteDriftCheck(selectedRegion.id, checkId);
    await refresh();
  }

  async function openRetrainModal() {
    if (!selectedRegion?.id) return;
    setMessage("");
    try {
      const plan = await api.driftRetrainPlan(selectedRegion.id, {
        currentEnd: displayCheck?.current_end_at || currentEnd || undefined,
      });
      setRetrainPlan(plan);
    } catch (err) {
      setMessageType("error");
      setMessage(err.message);
    }
  }

  async function submitRetrain(dataset, selectedModels, modalTrainForm) {
    const payload = {
      ...normalizeTrainingConfiguration(modalTrainForm),
      selected_models: selectedModels,
    };
    const result = await api.trainDataset(dataset.id, payload);
    announceTrainingStarted();
    setRetrainPlan(null);
    setMessageType("success");
    setMessage("Retrain has been queued. Track progress in Airflow or the Datasets tab.");
    await Promise.all([refreshModels(), refreshRegions()]);
    return result;
  }

  function selectCheck(check) {
    setSelectedCheck(check);
    setPendingWindowChange(false);
    if (check.current_end_at) {
      setCurrentEnd(isoToDatetimeLocalValue(check.current_end_at));
    }
  }

  const displayCheck = pendingWindowChange ? null : selectedCheck;
  const featureRows = pendingWindowChange ? [] : driftFeatureRows(displayCheck);
  const traffic = pendingWindowChange ? null : trafficChange(displayCheck);
  const schedule = pendingWindowChange ? null : scheduleText(displayCheck);
  const visibleChecks = historyExpanded ? checks : checks.slice(0, 5);
  const currentStartPreview = useMemo(() => {
    if (!currentEnd) return "-";
    const date = new Date(currentEnd);
    if (Number.isNaN(date.getTime())) return "-";
    date.setDate(date.getDate() - 7);
    return formatDate(date.toISOString());
  }, [currentEnd]);

  return (
    <div className="grid drift-layout">
      <Card
        title="Feature Drift"
        action={(
          <div className="row-actions">
            <label className="drift-toggle">
              <input
                type="checkbox"
                checked={autoRetrain}
                disabled={!selectedRegion?.id || settingsLoading || savingSettings || !settingsConfirmed}
                onChange={(event) => saveAutoRetrain(event.target.checked)}
              />
              Auto retrain
            </label>
            {(settingsLoading || savingSettings) && (
              <span role="status">{savingSettings ? "Saving setting..." : "Loading setting..."}</span>
            )}
            <button
              className={checking ? "button-loading" : ""}
              disabled={!selectedRegion?.id || checking || settingsLoading || savingSettings || !settingsConfirmed}
              onClick={() => runCheck(false)}
            >
              {checking && <span className="button-spinner" />}
              {checking ? "Checking" : "Check now"}
            </button>
          </div>
        )}
      >
        {settingsError && (
          <div className="alert alert-error">
            Could not save or confirm the auto-retrain setting: {settingsError}
            {!settingsConfirmed && <button onClick={() => setSettingsReload((value) => value + 1)}>Retry setting</button>}
          </div>
        )}
        <p className="muted">Auto retrain is saved for this region only.</p>
        {message && <div className={`alert alert-${messageType}`}>{message}</div>}
        {loading && <div className="alert alert-info">Loading drift checks...</div>}
        {pendingWindowChange && !checking && (
          <div className="alert alert-info">
            Selected current window has not been checked yet. Click Check now to calculate new feature scores.
          </div>
        )}
        <div className="drift-summary">
          <div className={`drift-status-card drift-status-${pendingWindowChange ? "pending" : driftStatusClass(displayCheck)}`}>
            <span>Status</span>
            <strong>{pendingWindowChange ? "Not checked" : driftStatusText(displayCheck)}</strong>
          </div>
          {traffic && (
            <div className={`drift-traffic-card ${traffic.drifted ? "drift-traffic-changed" : ""}`}>
              <span>Traffic change (PSI)</span>
              <strong>{traffic.text}</strong>
              <small>{traffic.drifted ? "Above threshold" : "Within threshold"}</small>
            </div>
          )}
          <div>
            <span>{traffic ? "Weather features (reference)" : "Drifted features"}</span>
            <strong>{displayCheck ? `${displayCheck.drifted_feature_count}/${displayCheck.feature_count}` : "-"}</strong>
          </div>
          <div>
            <span>Reference window</span>
            <strong>{displayCheck ? `${windowTimeText(displayCheck.reference_start_at)} - ${windowTimeText(displayCheck.reference_end_at)}` : "-"}</strong>
          </div>
          <div>
            <span>Current window</span>
            <strong>{currentEnd ? `${currentStartPreview} -` : "-"}</strong>
            <input
              className="drift-window-input"
              type="datetime-local"
              min={isoToDatetimeLocalValue(productionWindow?.production_start_at)}
              max={isoToDatetimeLocalValue(productionWindow?.production_end_at)}
              value={currentEnd}
              onChange={(event) => {
                setCurrentEnd(event.target.value);
                setPendingWindowChange(true);
              }}
            />
          </div>
        </div>
        {displayCheck?.error_message && <div className="alert alert-error">{displayCheck.error_message}</div>}
        {displayCheck?.triggered_training_run_id && (
          <div className="alert alert-success">
            {retrainReasonText(displayCheck) ? `Retrain triggered (${retrainReasonText(displayCheck)})` : "Retrain triggered"}: {displayCheck.triggered_training_run_id}
          </div>
        )}
        {displayCheck?.feature_drift_json?.retrain_skip_reason && (
          <div className="alert alert-info">
            Retrain skipped: {skipReasonText(displayCheck.feature_drift_json.retrain_skip_reason)}
          </div>
        )}
        {displayCheck?.drift_detected && !displayCheck?.triggered_training_run_id && (
          <div className="drift-retrain-action">
            <span>Drift is detected for this region.</span>
            <button disabled={checking} onClick={openRetrainModal}>
              Retrain now
            </button>
          </div>
        )}
      </Card>

      <Card title={traffic ? "Weather and Holiday Scores (reference)" : "Feature Scores"}>
        {featureRows.length ? (
          <Table
            columns={["Feature", "Active model", "Type", "Metric", "Score", "Threshold", "Status"]}
            rows={featureRows.map((feature) => [
              feature.name,
              <span className={`feature-usage ${modelFeatureUsage?.model_version_id === selectedRegion?.active_model_version_id && modelFeatureUsage?.features?.[feature.name] === true ? "feature-usage-used" : ""}`}>
                {modelFeatureUsage?.model_version_id !== selectedRegion?.active_model_version_id || modelFeatureUsage?.features?.[feature.name] == null
                  ? "Unknown" : modelFeatureUsage.features[feature.name] ? "Used" : "Not used"}
              </span>,
              feature.type,
              feature.metric,
              feature.score.toFixed(4),
              feature.threshold.toFixed(4),
              <StatusBadge value={feature.drifted ? "drift_detected" : "stable"} />,
            ])}
          />
        ) : (
          <p className="muted">
            {pendingWindowChange
              ? "Selected current window has not been checked yet."
              : "No feature-level scores yet. Run a drift check for the selected region."}
          </p>
        )}
        {displayCheck && !pendingWindowChange && (
          <p className="muted drift-threshold-note">
            {decisionNote(displayCheck)}
            {schedule && <><br />{schedule}</>}
          </p>
        )}
      </Card>

      <Card
        title="Drift History"
        action={checks.length > 5 && (
          <button className="secondary compact-button" type="button" onClick={() => setHistoryExpanded((value) => !value)}>
            {historyExpanded ? "Show less" : "Show all"}
          </button>
        )}
      >
        {visibleChecks.length ? (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Created</th>
                  <th>Status</th>
                  <th>Traffic PSI</th>
                  <th>Weather</th>
                  <th>Retrain</th>
                  <th>Method</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {visibleChecks.map((check) => (
                  <tr
                    className={selectedCheck?.id === check.id ? "selectable-row active" : "selectable-row"}
                    key={check.id}
                    onClick={() => selectCheck(check)}
                  >
                    <td>{formatDate(check.created_at)}</td>
                    <td><StatusBadge value={check.status} /></td>
                    <td>{historyTrafficText(check)}</td>
                    <td>{`${check.drifted_feature_count}/${check.feature_count}`}</td>
                    <td>{historyRetrainText(check)}</td>
                    <td>{check.method || "auto"}</td>
                    <td>
                      <button
                        className="icon-button danger-icon"
                        title="Delete drift check"
                        type="button"
                        onClick={(event) => {
                          event.stopPropagation();
                          deleteCheck(check.id).catch((err) => {
                            setMessageType("error");
                            setMessage(err.message);
                          });
                        }}
                      >
                        <Icon name="trash" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted">No drift checks yet.</p>
        )}
      </Card>
      {retrainPlan && (
        <TrainModelModal
          dataset={retrainPlan.dataset}
          trainForm={retrainPlan.configuration}
          initialSelectedModels={retrainPlan.selected_models || defaultTrainingModels}
          eyebrow="Retraining"
          allowLocal={false}
          title="Select models"
          submitVerb="Retrain"
          onClose={() => setRetrainPlan(null)}
          onSubmit={submitRetrain}
        />
      )}
    </div>
  );
}
