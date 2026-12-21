import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { Card } from "../components/ui.jsx";
import { problemWords } from "../problemText.js";
import { addDaysToWall, clampWall, currentForecastStart, wallTimeText, wallToIsoInZone, wallValue } from "../lib/time.js";

const QUICK_PICKS = [[0, "Now"], [1, "Tomorrow"], [7, "Next week"], [30, "Next month"]];

export default function PredictionPage({ selectedRegion }) {
  const [forecastFor, setForecastFor] = useState("");
  const [predictionWindow, setPredictionWindow] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loadingWindow, setLoadingWindow] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const timezone = selectedRegion?.timezone;
  // The window and the result depend on the region *and* on its active model,
  // so both are reloaded when either changes. Responses for an older context are dropped.
  const contextKey = `${selectedRegion?.id || ""}:${selectedRegion?.active_model_version_id || ""}`;
  const contextRef = useRef(contextKey);
  contextRef.current = contextKey;

  useEffect(() => {
    setError("");
    setResult(null);
    setPredictionWindow(null);
    setForecastFor("");
    if (!selectedRegion?.id) {
      setLoadingWindow(false);
      return undefined;
    }
    const controller = new AbortController();
    setLoadingWindow(true);
    api.predictionWindow(selectedRegion.id, { signal: controller.signal })
      .then((window) => {
        if (controller.signal.aborted) return;
        setPredictionWindow(window);
        // The region's current hour (not the browser's), kept inside the window.
        setForecastFor(currentForecastStart(window, timezone) || wallValue(window.production_start_at));
      })
      .catch((err) => { if (!controller.signal.aborted) setError(err.message); })
      .finally(() => { if (!controller.signal.aborted) setLoadingWindow(false); });
    return () => controller.abort();
  }, [selectedRegion?.id, selectedRegion?.active_model_version_id]);

  async function submit(event) {
    event.preventDefault();
    const requestContext = contextRef.current;
    setError("");
    setResult(null);
    setPredicting(true);
    try {
      // The typed time is the region's wall clock; it is sent with the region's offset.
      const prediction = await api.predict(selectedRegion.id, { forecast_for: wallToIsoInZone(forecastFor, timezone) });
      if (contextRef.current === requestContext) setResult(prediction);
    } catch (err) {
      if (contextRef.current === requestContext) setError(err.message);
    } finally {
      setPredicting(false);
    }
  }

  function setQuickForecast(daysFromStart) {
    if (!predictionWindow) return;
    const base = currentForecastStart(predictionWindow, timezone) || wallValue(predictionWindow.production_start_at);
    setForecastFor(clampWall(addDaysToWall(base, daysFromStart), predictionWindow.production_start_at, predictionWindow.production_end_at));
  }

  const usedFeatures = result?.prediction?.feature_snapshot_json || null;
  const featureRows = usedFeatures
    ? Object.entries(usedFeatures)
      .filter(([key]) => !["model_features", "feature_source", "production_window"].includes(key))
      .map(([key, value]) => [key, value === null || value === undefined ? "-" : String(value)])
    : [];

  // Units of the region's problem; traffic when the region does not say.
  const words = problemWords(selectedRegion?.problem || result?.problem);

  return (
    <div className="grid two prediction-layout">
      <Card title={`Predict ${words.noun}`} subtitle={selectedRegion ? `${selectedRegion.name}${timezone ? ` · ${timezone}` : ""}` : "Select a region"}>
        <form className="form" onSubmit={submit}>
          {loadingWindow && <div className="alert alert-info" role="status">Loading production window…</div>}
          {error && !result && <div className="alert alert-error" role="alert">{error}</div>}
          <label>
            <span>Forecast time {timezone && <span className="label-hint">(region time)</span>}</span>
            <input
              type="datetime-local"
              min={wallValue(predictionWindow?.production_start_at)}
              max={wallValue(predictionWindow?.production_end_at)}
              value={forecastFor}
              onChange={(event) => setForecastFor(event.target.value)}
            />
          </label>
          <div className="quick-actions" role="group" aria-label="Quick picks">
            {QUICK_PICKS.map(([days, label]) => (
              <button key={label} type="button" className="secondary compact-button" disabled={!predictionWindow} onClick={() => setQuickForecast(days)}>
                {label}
              </button>
            ))}
          </div>
          {predictionWindow && (
            <p className="form-hint">
              Available from {wallTimeText(predictionWindow.production_start_at)} to {wallTimeText(predictionWindow.production_end_at)}.
            </p>
          )}
          <div className="form-actions">
            <button type="submit" disabled={!selectedRegion?.id || !forecastFor || !predictionWindow || predicting}>
              {predicting ? "Predicting…" : "Predict"}
            </button>
          </div>
        </form>
      </Card>
      <Card title="Prediction result">
        {result ? (
          <div className="prediction-result">
            <div className="prediction-header">
              <div className="prediction-main">
                <strong>{Math.round(result.prediction.prediction).toLocaleString()}</strong>
                <span>{words.unit}</span>
              </div>
              <div className="prediction-model">
                <span>Model</span>
                <strong>{result.model_version} ({result.model_variant})</strong>
              </div>
            </div>
            {usedFeatures && (
              <div className="feature-summary">
                <h3>Inputs used</h3>
                <dl className="feature-grid">
                  {featureRows.map(([key, value]) => (
                    <div key={key}>
                      <dt>{key}</dt>
                      <dd>{value}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            )}
          </div>
        ) : <p className="muted">Choose a time and press Predict to see the expected {words.noun}.</p>}
      </Card>
    </div>
  );
}
