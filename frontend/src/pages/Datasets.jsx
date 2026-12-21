import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { announceTrainingStarted } from "../trainingMonitorState.js";
import TrainingConfiguration from "../TrainingConfiguration.jsx";
import DatasetCheckReport from "../DatasetCheckReport.jsx";
import { anyPreparing, holdPage, preparedNote, runningTraining } from "../pageProgress.js";
import { defaultTrainingWindow, normalizeTrainingConfiguration, trainingDateLimits } from "../trainingConfiguration.js";
import { belongsToRegion } from "../regionScope.js";
import { Card, StatusBadge, Table } from "../components/ui.jsx";
import TrainModelModal from "../components/TrainModelModal.jsx";
import { defaultTrainingModels } from "../lib/models.js";
import { wallTimeText, zoneNowValue } from "../lib/time.js";
import { startVisiblePoll } from "../lib/visiblePoll.js";
import { problemWords } from "../problemText.js";

const FINISHED = ["completed", "failed", "cancelled"];

// active: this page is on screen. The page stays mounted (hidden) while it has unsaved
// work, so a file being checked or saved and edited training settings survive a visit to
// another page; polls pause while it is hidden or the browser tab is in the background.
// The region's calendar date ("YYYY-MM-DD"), so "yesterday" follows the region's clock.
function regionToday(region) {
  return zoneNowValue(region?.timezone).slice(0, 10);
}

export default function DatasetManager({
  active = true, selectedRegion, datasets, datasetsLoading = false, loadDatasets, refreshDatasets, refreshModels, refreshRegions,
  onKeepAlive = () => {},
}) {
  const [file, setFile] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [message, setMessage] = useState("");
  const [messageType, setMessageType] = useState("info");
  const [uploading, setUploading] = useState(false);
  // Rule U1: the file is checked as soon as it is chosen (nothing is stored);
  // "Save dataset" appears only after a passing check.
  const [checking, setChecking] = useState(false);
  const [checkResult, setCheckResult] = useState(null);
  const [sendProgress, setSendProgress] = useState(null);
  // Each chosen file gets a number; a slower answer for an earlier file is ignored.
  const checkNumber = useRef(0);
  // Cancels the file being sent (check or save).
  const sendController = useRef(null);
  const [trainFormEdited, setTrainFormEdited] = useState(false);
  const [activeTraining, setActiveTraining] = useState(null);
  const [trainingDataset, setTrainingDataset] = useState(null);
  const trainingDefaultsKey = useRef("");
  const [trainForm, setTrainForm] = useState({
    train_start_date: "",
    train_end_date: "",
    artifact_root: "models/regions",
    model_role: "candidate",
    cv_splits: 3,
    random_state: 42,
    recurrent_sequence_length: 72,
    recurrent_epochs: 3,
    recurrent_batch_size: 32,
    neural_accelerator: "cpu",
    final_test_ratio: 0.15,
  });

  // A training window opened for one region must not stay open on another,
  // and a file checked for one region is not checked for another.
  useEffect(() => {
    setTrainingDataset(null);
    sendController.current?.abort();
    setTrainFormEdited(false);
    checkNumber.current += 1;
    setFile(null);
    setCheckResult(null);
    setChecking(false);
    setSendProgress(null);
  }, [selectedRegion?.id]);

  // After F5 (or on another region) the running run comes back from the server, so
  // "Training" stays and Train stays disabled (13/12/2026).
  useEffect(() => {
    setActiveTraining(null);
    if (!selectedRegion?.id) return undefined;
    let cancelled = false;
    api.trainingMonitor(selectedRegion.id)
      .then(async (result) => {
        const running = runningTraining(result?.items);
        if (!running || cancelled) return;
        const trainingRun = await api.trainingRun(running.training_run_id);
        if (cancelled || ["completed", "failed", "cancelled"].includes(trainingRun.status)) return;
        setActiveTraining((current) => current || { ...trainingRun, datasetName: running.dataset });
      })
      .catch(() => { /* Training Monitor below shows its own error; Train is still checked by the server. */ });
    return () => { cancelled = true; };
  }, [selectedRegion?.id]);

  // The list is loaded when the page opens (and again for another region), so it also
  // shows datasets and models that changed while the admin was elsewhere.
  useEffect(() => {
    if (selectedRegion?.id) loadDatasets?.();
  }, [selectedRegion?.id, loadDatasets]);

  // Sending, checking or saving a file cannot continue after the page is closed.
  useEffect(() => holdPage(checking || uploading), [checking, uploading]);

  // Unsaved work keeps this page mounted while the admin looks at another page.
  const unsavedWork = checking || uploading || Boolean(file) || trainFormEdited;
  useEffect(() => { onKeepAlive(unsavedWork); }, [unsavedWork, onKeepAlive]);
  useEffect(() => () => onKeepAlive(false), [onKeepAlive]);
  useEffect(() => () => sendController.current?.abort(), []);

  // The list says when forecasts can read a saved dataset; it refreshes until they can.
  const preparing = anyPreparing(datasets);
  useEffect(() => {
    if (!preparing || !active) return undefined;
    return startVisiblePoll(() => refreshDatasets(), 5000);
  }, [preparing, active, selectedRegion?.id, refreshDatasets]);

  useEffect(() => {
    const latestValidDataset = datasets.find((dataset) => dataset.status === "valid");
    const key = `${selectedRegion?.id}:${latestValidDataset?.id}`;
    if (trainingDefaultsKey.current === key) return;
    trainingDefaultsKey.current = key;
    const window = defaultTrainingWindow(latestValidDataset, regionToday(selectedRegion));
    setTrainForm((current) => ({
      ...current,
      ...(window || { train_start_date: "", train_end_date: "" }),
    }));
  }, [selectedRegion?.id, datasets]);

  // One request at a time every 4 s while a run is unfinished and this page is on screen.
  // The refresh callbacks are stable (useCallback in App), so the chain is not restarted
  // on every App render.
  const trainingId = activeTraining?.id;
  const trainingRunning = Boolean(trainingId) && !FINISHED.includes(activeTraining?.status);
  useEffect(() => {
    if (!trainingRunning || !active) return undefined;
    let disposed = false;
    return startVisiblePoll(async () => {
      try {
        const trainingRun = await api.trainingRun(trainingId);
        if (disposed) return;
        setActiveTraining((current) => (current?.id === trainingId
          ? { ...current, ...trainingRun, datasetName: current.datasetName } : current));
        if (trainingRun.status === "completed") {
          setMessage("");
          await Promise.all([refreshDatasets(), refreshModels(), refreshRegions()]).catch(() => {});
        }
        if (trainingRun.status === "failed") {
          setMessageType("error");
          setMessage("Training failed. Please check the dataset and try again.");
        }
      } catch {
        if (disposed) return;
        setMessageType("error");
        setMessage("Could not refresh training status. Please try again.");
      }
    }, 4000, { immediate: true });
  }, [trainingId, trainingRunning, active, refreshDatasets, refreshModels, refreshRegions]);

  function cancelSend() {
    sendController.current?.abort();
  }

  function chooseFile(nextFile) {
    sendController.current?.abort();
    checkNumber.current += 1;
    setMessage("");
    setCheckResult(null);
    setChecking(false);
    setSendProgress(null);
    if (!nextFile) {
      setFile(null);
      return;
    }
    if (!nextFile.name.toLowerCase().endsWith(".csv")) {
      setFile(null);
      setMessageType("error");
      setMessage("Only CSV files can be saved.");
      return;
    }
    setFile(nextFile);
    if (selectedRegion) checkFile(nextFile);
  }

  function handleDrag(event, active) {
    event.preventDefault();
    event.stopPropagation();
    setDragActive(active);
  }

  function handleDrop(event) {
    handleDrag(event, false);
    chooseFile(event.dataTransfer.files?.[0] || null);
  }

  async function checkFile(fileToCheck = file) {
    const number = ++checkNumber.current;
    const current = () => number === checkNumber.current;
    setMessage("");
    setCheckResult(null);
    setChecking(true);
    setSendProgress(0);
    sendController.current?.abort();
    const controller = new AbortController();
    sendController.current = controller;
    try {
      const result = await api.checkDataset(selectedRegion.id, fileToCheck, (percent) => {
        if (current()) setSendProgress(percent);
      }, { signal: controller.signal });
      if (!current()) return;
      setCheckResult(result);
      const report = result.quality_report || {};
      const window = result.can_save ? defaultTrainingWindow({ start_at: report.start, end_at: report.end }, regionToday(selectedRegion)) : null;
      if (window) setTrainForm((form) => ({ ...form, ...window }));
    } catch (err) {
      if (!current()) return;
      if (err.name === "AbortError") {
        setMessageType("info");
        setMessage("Check cancelled. Nothing was stored.");
        setFile(null);
        return;
      }
      setMessageType("error");
      setMessage(`The file could not be checked: ${err.message}`);
    } finally {
      if (current()) {
        setChecking(false);
        setSendProgress(null);
      }
    }
  }

  async function saveFile() {
    setMessage("");
    setUploading(true);
    setSendProgress(0);
    sendController.current?.abort();
    const controller = new AbortController();
    sendController.current = controller;
    try {
      const result = await api.uploadDataset(selectedRegion.id, file, setSendProgress, { signal: controller.signal });
      const window = defaultTrainingWindow(result.dataset, regionToday(selectedRegion));
      if (window) setTrainForm((current) => ({ ...current, ...window }));
      await refreshDatasets();
      setMessageType("success");
      setMessage(`Saved ${result.dataset.original_filename}: ${Number(result.dataset.row_count || 0).toLocaleString("en-US")} hourly rows. `
        + "It is prepared for forecasts in the background; you can leave this page.");
      setFile(null);
      setCheckResult(null);
    } catch (err) {
      if (err.name === "AbortError") {
        // The file may have reached the server just before Cancel; the list shows the truth.
        setMessageType("info");
        setMessage("Upload cancelled. If the file had already been received it appears in the list below.");
        refreshDatasets().catch(() => {});
      } else {
        setMessageType("error");
        setMessage(err.message);
      }
    } finally {
      setUploading(false);
      setSendProgress(null);
    }
  }

  async function upload(event) {
    event.preventDefault();
    if (!selectedRegion || !file || checking || uploading) return;
    if (checkResult?.can_save) await saveFile();
    else if (!checkResult) await checkFile();
  }

  async function train(dataset, selectedModels = defaultTrainingModels, trainingConfigOverride = null) {
    setMessage("");
    try {
      if (!belongsToRegion(dataset, selectedRegion?.id)) {
        throw new Error("This dataset belongs to a different region. Select the region again and retry.");
      }
      const trainingConfig = normalizeTrainingConfiguration({
        ...trainForm,
        ...(trainingConfigOverride || {}),
      });
      const result = await api.trainDataset(dataset.id, {
        ...trainingConfig,
        selected_models: selectedModels,
      });
      announceTrainingStarted();
      setTrainFormEdited(false);
      setActiveTraining({
        ...result.training_run,
        datasetName: dataset.original_filename,
      });
      setMessage("");
    } catch (err) {
      setMessageType("error");
      setMessage(err.message);
      throw err;
    }
  }

  function requestTraining(dataset) {
    setTrainingDataset(dataset);
  }

  const sending = sendProgress !== null;
  // Format and words of the region's problem; traffic for a region without one yet.
  const words = problemWords(selectedRegion?.problem);
  return (
    <div className="grid">
      <div className="grid two">
        <Card title="Upload dataset" subtitle={`CSV in the ${words.contract} format. It is checked first; nothing is stored until you save it.`}>
          <form className="form" onSubmit={upload}>
            <label
              className={`dropzone ${dragActive ? "dropzone-active" : ""} ${file ? "dropzone-ready" : ""}`}
              onDragEnter={(event) => handleDrag(event, true)}
              onDragOver={(event) => handleDrag(event, true)}
              onDragLeave={(event) => handleDrag(event, false)}
              onDrop={handleDrop}
            >
              <input
                className="file-input"
                type="file"
                accept=".csv,text/csv"
                disabled={uploading}
                onChange={(event) => { chooseFile(event.target.files?.[0] || null); event.target.value = ""; }}
              />
              <span className="dropzone-icon" aria-hidden="true">CSV</span>
              <span className="dropzone-text">
                <strong>{file ? file.name : "Drop a CSV file here or click to browse"}</strong>
                <span>
                  {file
                    ? `${(file.size / 1024 / 1024).toFixed(2)} MB selected`
                    : `Hourly ${words.noun} with weather columns; one file per region.`}
                </span>
              </span>
            </label>
            {sending && (
              <div className="dataset-send-progress" role="status">
                <div className="dataset-send-row">
                  <span>{sendProgress < 100 ? `Sending file… ${sendProgress}%` : checking ? "Checking the file…" : "Saving the dataset… please keep this page open."}</span>
                  <button type="button" className="secondary compact-button" onClick={cancelSend}>Cancel</button>
                </div>
                <progress max="100" value={sendProgress} aria-label="File sent" />
              </div>
            )}
            <DatasetCheckReport result={checkResult} />
            {file && (
              <div className="form-actions">
                {!(checkResult && !checkResult.can_save) && (
                  <button disabled={!selectedRegion || checking || uploading}>
                    {checking ? "Checking file…" : uploading ? "Saving…" : checkResult?.can_save ? "Save dataset" : "Check again"}
                  </button>
                )}
                <button type="button" className="secondary" disabled={uploading} onClick={() => chooseFile(null)}>
                  Clear
                </button>
              </div>
            )}
          </form>
          {message && <div className={`alert alert-${messageType}`} role={messageType === "error" ? "alert" : "status"}>{message}</div>}
          {activeTraining && (
            <div className={`training-status training-status-${activeTraining.status}`}>
              {!FINISHED.includes(activeTraining.status) && <span className="spinner" />}
              <div>
                <strong>
                  {activeTraining.status === "completed"
                    ? "Training completed"
                    : activeTraining.status === "failed"
                      ? "Training failed"
                      : activeTraining.status === "cancelled" ? "Training cancelled" : "Training in progress"}
                </strong>
                <p>
                  {activeTraining.datasetName || "Dataset"} · status: {activeTraining.status}
                </p>
                {activeTraining.airflow_dag_run_id && (
                  <small>Airflow run: {activeTraining.airflow_dag_run_id}</small>
                )}
                {activeTraining.error_message && <small>{activeTraining.error_message}</small>}
              </div>
            </div>
          )}
        </Card>
        <TrainingConfiguration value={trainForm} onChange={(next) => { setTrainForm(next); setTrainFormEdited(true); }}
          limits={trainingDateLimits(datasets.find((dataset) => dataset.status === "valid"))} />
      </div>
      <Card title="Datasets" subtitle={datasets.length ? `${datasets.length} file${datasets.length === 1 ? "" : "s"} for ${selectedRegion?.name || "this region"}` : undefined}>
        <Table
          columns={["File", "#Rows", "Date range (region time)", "Status", "Action"]}
          emptyText={datasetsLoading ? "Loading datasets…" : "No datasets yet. Upload a CSV above."}
          rows={datasets.map((dataset) => [
            <span className="cell-file" title={dataset.original_filename}>{dataset.original_filename}</span>,
            dataset.row_count ? Number(dataset.row_count).toLocaleString() : "-",
            dataset.start_at ? `${wallTimeText(dataset.start_at)} – ${wallTimeText(dataset.end_at)}` : "-",
            <span className="dataset-status">
              <StatusBadge value={dataset.status} />
              {preparedNote(dataset.prepared_status) && <small>{preparedNote(dataset.prepared_status)}</small>}
            </span>,
            <TrainingAction dataset={dataset} activeTraining={activeTraining} onTrain={requestTraining} />,
          ])}
        />
      </Card>
      {trainingDataset && (
        <TrainModelModal
          dataset={trainingDataset}
          trainForm={trainForm}
          checkWindow
          onClose={() => setTrainingDataset(null)}
          onSubmit={async (dataset, selectedModels, modalTrainForm) => {
            await train(dataset, selectedModels, modalTrainForm);
            setTrainingDataset(null);
          }}
        />
      )}
    </div>
  );
}

function TrainingAction({ dataset, activeTraining, onTrain }) {
  const isThisDataset = activeTraining?.dataset_id === dataset.id;
  const isRunning = isThisDataset && !["completed", "failed", "cancelled"].includes(activeTraining.status);
  const isCompleted = isThisDataset && activeTraining.status === "completed";
  const isFailed = isThisDataset && activeTraining.status === "failed";
  const hasRunningTraining = activeTraining && !["completed", "failed", "cancelled"].includes(activeTraining.status);
  // Say why Train cannot be used instead of leaving a silent faded button.
  const blockedReason = dataset.status !== "valid"
    ? "Only a valid dataset can be trained."
    : hasRunningTraining && !isRunning ? "Another training run is in progress for this region." : undefined;

  if (isCompleted) {
    // A finished run can be repeated with new settings without reloading the page.
    return (
      <span className="train-again">
        <span className="inline-status inline-status-success">Model ready</span>
        <button
          type="button"
          className="secondary compact-button"
          disabled={dataset.status !== "valid" || hasRunningTraining}
          title={blockedReason}
          onClick={() => onTrain(dataset)}
        >
          Train again
        </button>
      </span>
    );
  }

  if (isFailed) {
    return (
      <button className="danger compact-button" onClick={() => onTrain(dataset)}>
        Retry
      </button>
    );
  }

  return (
    <button
      className={`compact-button${isRunning ? " button-loading" : ""}`}
      disabled={dataset.status !== "valid" || hasRunningTraining}
      title={blockedReason}
      onClick={() => onTrain(dataset)}
    >
      {isRunning && <span className="button-spinner" />}
      {isRunning ? "Training" : "Train"}
    </button>
  );
}
