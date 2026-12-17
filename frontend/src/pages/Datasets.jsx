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
import { formatDate } from "../lib/time.js";

export default function DatasetManager({ selectedRegion, datasets, datasetsLoading = false, refreshDatasets, refreshModels, refreshRegions }) {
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

  // Sending, checking or saving a file cannot continue after the page is closed.
  useEffect(() => holdPage(checking || uploading), [checking, uploading]);

  // The list says when forecasts can read a saved dataset; it refreshes until they can.
  const preparing = anyPreparing(datasets);
  useEffect(() => {
    if (!preparing) return undefined;
    const timer = window.setInterval(() => { refreshDatasets().catch(() => {}); }, 5000);
    return () => window.clearInterval(timer);
  }, [preparing, selectedRegion?.id]);

  useEffect(() => {
    const latestValidDataset = datasets.find((dataset) => dataset.status === "valid");
    const key = `${selectedRegion?.id}:${latestValidDataset?.id}`;
    if (trainingDefaultsKey.current === key) return;
    trainingDefaultsKey.current = key;
    const window = defaultTrainingWindow(latestValidDataset);
    setTrainForm((current) => ({
      ...current,
      ...(window || { train_start_date: "", train_end_date: "" }),
    }));
  }, [selectedRegion?.id, datasets]);

  useEffect(() => {
    if (!activeTraining?.id || ["completed", "failed", "cancelled"].includes(activeTraining.status)) {
      return undefined;
    }

    const timer = window.setInterval(async () => {
      try {
        const trainingRun = await api.trainingRun(activeTraining.id);
        setActiveTraining((current) => ({
          ...(current || {}),
          ...trainingRun,
          datasetName: current?.datasetName,
        }));
        if (trainingRun.status === "completed") {
          setMessage("");
          await Promise.all([refreshDatasets(), refreshModels(), refreshRegions()]);
        }
        if (trainingRun.status === "failed") {
          setMessageType("error");
          setMessage("Training failed. Please check the dataset and try again.");
        }
      } catch (err) {
        setMessageType("error");
        setMessage("Could not refresh training status. Please try again.");
      }
    }, 4000);

    return () => window.clearInterval(timer);
  }, [activeTraining?.id, activeTraining?.status, refreshDatasets, refreshModels]);

  function chooseFile(nextFile) {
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
    try {
      const result = await api.checkDataset(selectedRegion.id, fileToCheck, (percent) => {
        if (current()) setSendProgress(percent);
      });
      if (!current()) return;
      setCheckResult(result);
      const report = result.quality_report || {};
      const window = result.can_save ? defaultTrainingWindow({ start_at: report.start, end_at: report.end }) : null;
      if (window) setTrainForm((form) => ({ ...form, ...window }));
    } catch (err) {
      if (!current()) return;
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
    try {
      const result = await api.uploadDataset(selectedRegion.id, file, setSendProgress);
      const window = defaultTrainingWindow(result.dataset);
      if (window) setTrainForm((current) => ({ ...current, ...window }));
      await refreshDatasets();
      setMessageType("success");
      setMessage(`Saved ${result.dataset.original_filename}: ${Number(result.dataset.row_count || 0).toLocaleString("en-US")} hourly rows. `
        + "It is prepared for forecasts in the background; you can leave this page.");
      setFile(null);
      setCheckResult(null);
    } catch (err) {
      setMessageType("error");
      setMessage(err.message);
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

  return (
    <div className="grid">
      <div className="grid two">
        <Card title="Upload Dataset CSV">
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
                onChange={(event) => chooseFile(event.target.files?.[0] || null)}
              />
              <span className="dropzone-icon">CSV</span>
              <strong>{file ? file.name : "Drop your dataset here"}</strong>
              <span>
                {file
                  ? `${(file.size / 1024 / 1024).toFixed(2)} MB selected`
                  : "or click to browse a training CSV file"}
              </span>
              <small>
                Required schema follows traffic-training-csv/v1. The file is checked as soon
                as you choose it; nothing is stored until you press Save dataset.
              </small>
            </label>
            {file && (
              <div className="file-preview">
                <div>
                  <strong>{file.name}</strong>
                  <span>{(file.size / 1024).toFixed(1)} KB</span>
                </div>
                <button type="button" className="secondary" onClick={() => chooseFile(null)}>
                  Clear
                </button>
              </div>
            )}
            {sendProgress !== null && (
              <div className="dataset-send-progress" role="status">
                <progress max="100" value={sendProgress} aria-label="File sent" />
                <span>{sendProgress < 100 ? `Sending file… ${sendProgress}%` : checking ? "Checking the file…" : "Saving the dataset… please keep this page open."}</span>
              </div>
            )}
            <DatasetCheckReport result={checkResult} />
            {file && !(checkResult && !checkResult.can_save) && (
              <button disabled={!selectedRegion || checking || uploading}>
                {checking ? "Checking file..." : uploading ? "Saving..." : checkResult?.can_save ? "Save dataset" : "Check again"}
              </button>
            )}
          </form>
          {message && <div className={`alert alert-${messageType}`}>{message}</div>}
          {activeTraining && (
            <div className={`training-status training-status-${activeTraining.status}`}>
              {!["completed", "failed", "cancelled"].includes(activeTraining.status) && <span className="spinner" />}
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
        <TrainingConfiguration value={trainForm} onChange={setTrainForm}
          limits={trainingDateLimits(datasets.find((dataset) => dataset.status === "valid"))} />
      </div>
      <Card title="Datasets">
        <Table
          columns={["File", "Rows", "Date Range", "Status", "Action"]}
          emptyText={datasetsLoading ? "Loading datasets…" : "No data yet."}
          rows={datasets.map((dataset) => [
            dataset.original_filename,
            dataset.row_count || "-",
            `${formatDate(dataset.start_at)} - ${formatDate(dataset.end_at)}`,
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

  if (isCompleted) {
    // A finished run can be repeated with new settings without reloading the page.
    return (
      <span className="train-again">
        <span className="inline-status inline-status-success">Model ready</span>
        <button
          type="button"
          className="secondary compact-button"
          disabled={dataset.status !== "valid" || hasRunningTraining}
          onClick={() => onTrain(dataset)}
        >
          Train again
        </button>
      </span>
    );
  }

  if (isFailed) {
    return (
      <button className="danger" onClick={() => onTrain(dataset)}>
        Retry
      </button>
    );
  }

  return (
    <button
      className={isRunning ? "button-loading" : ""}
      disabled={dataset.status !== "valid" || hasRunningTraining}
      onClick={() => onTrain(dataset)}
    >
      {isRunning && <span className="button-spinner" />}
      {isRunning ? "Training" : "Train"}
    </button>
  );
}
