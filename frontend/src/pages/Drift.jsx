import React, { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api.js";
import { announceTrainingStarted } from "../trainingMonitorState.js";
import { holdPage } from "../pageProgress.js";
import { normalizeTrainingConfiguration } from "../trainingConfiguration.js";
import { decisionNote, driftCriteria, driftLevel, driftStatusClass, driftStatusText, historyRetrainText, historyTrafficText, levelReasonText, retrainReasonText, scheduleText, skipReasonText, trafficChange, windowTimeText } from "../driftText.js";
import { problemWords } from "../problemText.js";
import ConfirmDialog from "../ConfirmDialog.jsx";
import Icon from "../components/Icon.jsx";
import { Card, StatusBadge, Table } from "../components/ui.jsx";
import TrainModelModal from "../components/TrainModelModal.jsx";
import { defaultTrainingModels } from "../lib/models.js";
import { addDaysToWall, formatDate, isoToDatetimeLocalValue, wallTimeText, zoneNowValue } from "../lib/time.js";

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

// The latest check decides the window shown first; without one, the end of the production
// window (the newest hour the model can be checked on); without that, the region's clock.
export function initialDriftWindow(checksData, productionWindow, timeZone, now = Date.now()) {
  if (checksData?.latest?.current_end_at) {
    return { currentEnd: isoToDatetimeLocalValue(checksData.latest.current_end_at), pending: false };
  }
  if (productionWindow?.production_end_at) {
    return { currentEnd: isoToDatetimeLocalValue(productionWindow.production_end_at), pending: true };
  }
  return { currentEnd: zoneNowValue(timeZone, now), pending: false };
}

export default function DriftMonitor({ selectedRegion, refreshModels = async () => {}, refreshRegions = async () => {}, onKeepAlive = () => {} }) {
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
  const [currentEnd, setCurrentEnd] = useState(() => zoneNowValue(selectedRegion?.timezone));
  const [productionWindow, setProductionWindow] = useState(null);
  const [historyExpanded, setHistoryExpanded] = useState(false);
  const [pendingWindowChange, setPendingWindowChange] = useState(false);
  const [retrainPlan, setRetrainPlan] = useState(null);
  const [checkToDelete, setCheckToDelete] = useState(null);
  const [message, setMessage] = useState("");
  const [messageType, setMessageType] = useState("info");
  // A drift check is one request; closing the page while it runs loses its answer on screen.
  useEffect(() => holdPage(checking), [checking]);
  // A running check keeps this page mounted while the admin looks at another page.
  useEffect(() => { onKeepAlive(checking); }, [checking, onKeepAlive]);
  useEffect(() => () => onKeepAlive(false), [onKeepAlive]);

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
    const controller = new AbortController();
    api.driftSettings(selectedRegion.id, { signal: controller.signal })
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
    return () => { cancelled = true; controller.abort(); };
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

  function showChecks(data) {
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
  }

  async function refresh() {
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
      showChecks(data);
      return data;
    } catch (err) {
      if (usageRegionRef.current !== requestedRegionId) return null;
      setMessageType("error");
      setMessage(err.message);
      return null;
    } finally {
      if (usageRegionRef.current === requestedRegionId) setLoading(false);
    }
  }

  // The checks and the production window are loaded together and the window to show is
  // chosen once both have answered, so a slower answer can no longer overwrite it.
  useEffect(() => {
    const regionId = selectedRegion?.id;
    const hasModel = Boolean(selectedRegion?.active_model_version_id);
    setProductionWindow(null);
    if (!regionId) {
      refresh();
      return undefined;
    }
    const controller = new AbortController();
    const options = { signal: controller.signal };
    setLoading(true);
    setMessage("");
    Promise.allSettled([
      api.driftChecks(regionId, options),
      hasModel ? api.predictionWindow(regionId, options) : Promise.resolve(null),
    ]).then(([checksResult, windowResult]) => {
      if (controller.signal.aborted || usageRegionRef.current !== regionId) return;
      const checksData = checksResult.status === "fulfilled" ? checksResult.value : null;
      const window = windowResult.status === "fulfilled" ? windowResult.value : null;
      if (checksData) showChecks(checksData);
      setProductionWindow(window);
      const failure = [checksResult, windowResult].find((result) => result.status === "rejected");
      if (failure) {
        setMessageType("error");
        setMessage(failure.reason?.message || "Drift data could not be loaded.");
      }
      const initial = initialDriftWindow(checksData, window, selectedRegion?.timezone);
      setCurrentEnd(initial.currentEnd);
      setPendingWindowChange(initial.pending);
      setLoading(false);
    });
    return () => controller.abort();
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
  const criteria = pendingWindowChange ? null : driftCriteria(displayCheck);
  // Words of the region's problem; traffic when the region does not say.
  const words = problemWords(selectedRegion?.problem);
  const schedule = pendingWindowChange ? null : scheduleText(displayCheck);
  const visibleChecks = historyExpanded ? checks : checks.slice(0, 5);
  // currentEnd is the region's wall clock; the window starts 7 days earlier.
  const currentStartPreview = useMemo(() => wallTimeText(addDaysToWall(currentEnd, -7)), [currentEnd]);

  return (
    <div className="grid drift-layout">
      <Card
        title="Feature drift"
        subtitle="Auto retrain is saved for this region only."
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
              <span className="muted small" role="status">{savingSettings ? "Saving setting…" : "Loading setting…"}</span>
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
        {message && <div className={`alert alert-${messageType}`}>{message}</div>}
        {loading && <div className="alert alert-info" role="status">Loading drift checks…</div>}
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
          {criteria && [
            [`${words.Noun} change (PSI)`, criteria.size],
            ["Warning days", criteria.days],
            ["Model error growth", criteria.error],
          ].map(([label, item]) => (
            <div className={`drift-criterion drift-criterion-${item.state}`} key={label}>
              <span>{label}</span>
              <strong>{item.text}</strong>
              <small>{item.note}</small>
            </div>
          ))}
          {traffic && !criteria && (
            <div className={`drift-traffic-card ${traffic.drifted ? "drift-traffic-changed" : ""}`}>
              <span>{words.Noun} change (PSI)</span>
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
          <div className="drift-current-window">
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
            {retrainReasonText(displayCheck, words) ? `Retrain triggered (${retrainReasonText(displayCheck, words)})` : "Retrain triggered"}: {displayCheck.triggered_training_run_id}
          </div>
        )}
        {displayCheck?.feature_drift_json?.retrain_skip_reason && (
          <div className="alert alert-info">
            Retrain skipped: {skipReasonText(displayCheck.feature_drift_json.retrain_skip_reason)}
          </div>
        )}
        {displayCheck?.drift_detected && !displayCheck?.triggered_training_run_id && (
          <div className={`drift-retrain-action ${driftLevel(displayCheck) === "warning" ? "drift-retrain-action-warning" : ""}`}>
            <span>{levelReasonText(displayCheck, words) || "Drift is detected for this region."}</span>
            <button disabled={checking} onClick={openRetrainModal}>
              Retrain now
            </button>
          </div>
        )}
      </Card>

      <Card title={traffic ? "Weather and Holiday Scores (reference)" : "Feature Scores"}>
        {featureRows.length ? (
          <Table
            columns={["Feature", "Active model", "Type", "Metric", "#Score", "#Threshold", "Status"]}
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
            {decisionNote(displayCheck, words)}
            {schedule && <><br />{schedule}</>}
          </p>
        )}
      </Card>

      <Card
        title="Drift history"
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
                  <th>{words.Noun} PSI</th>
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
                    <td><span className={`badge badge-${driftStatusClass(check)}`}>{driftStatusText(check)}</span></td>
                    <td>{historyTrafficText(check)}</td>
                    <td>{`${check.drifted_feature_count}/${check.feature_count}`}</td>
                    <td>{historyRetrainText(check, words)}</td>
                    <td>{check.method || "auto"}</td>
                    <td>
                      <button
                        className="icon-button danger-icon"
                        title="Delete drift check"
                        type="button"
                        aria-label={`Delete drift check from ${formatDate(check.created_at)}`}
                        onClick={(event) => {
                          event.stopPropagation();
                          setCheckToDelete(check);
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
      {checkToDelete && (
        <ConfirmDialog
          title="Delete drift check?"
          subject={`Check from ${formatDate(checkToDelete.created_at)} · ${checkToDelete.status.replaceAll("_", " ")}`}
          description="The check and its feature scores are removed from the history. Models and datasets are not changed."
          confirmLabel="Delete check"
          onConfirm={() => deleteCheck(checkToDelete.id)}
          onClose={() => setCheckToDelete(null)}
        />
      )}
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
