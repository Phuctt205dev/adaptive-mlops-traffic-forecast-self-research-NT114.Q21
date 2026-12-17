import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { Card } from "../components/ui.jsx";
import { addDaysToIso, clampDate, currentForecastStart, isoToDatetimeLocalValue, localDatetimeToIsoWithOffset, toDatetimeLocalFromDate } from "../lib/time.js";

export default function PredictionPage({ selectedRegion }) {
  const [forecastFor, setForecastFor] = useState("");
  const [predictionWindow, setPredictionWindow] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loadingWindow, setLoadingWindow] = useState(false);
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
    let cancelled = false;
    setLoadingWindow(true);
    api.predictionWindow(selectedRegion.id)
      .then((window) => {
        if (cancelled) return;
        setPredictionWindow(window);
        const start = currentForecastStart(window);
        setForecastFor(start ? toDatetimeLocalFromDate(start) : isoToDatetimeLocalValue(window.production_start_at));
      })
      .catch((err) => { if (!cancelled) setError(err.message); })
      .finally(() => { if (!cancelled) setLoadingWindow(false); });
    return () => { cancelled = true; };
  }, [selectedRegion?.id, selectedRegion?.active_model_version_id]);

  async function submit(event) {
    event.preventDefault();
    const requestContext = contextRef.current;
    setError("");
    setResult(null);
    try {
      const payload = {
        forecast_for: localDatetimeToIsoWithOffset(forecastFor),
      };
      const prediction = await api.predict(selectedRegion.id, payload);
      if (contextRef.current === requestContext) setResult(prediction);
    } catch (err) {
      if (contextRef.current === requestContext) setError(err.message);
    }
  }

  function setQuickForecast(daysFromStart) {
    if (!predictionWindow) return;
    const base = currentForecastStart(predictionWindow) || new Date(predictionWindow.production_start_at);
    const target = addDaysToIso(base, daysFromStart);
    const clamped = clampDate(
      target,
      predictionWindow.production_start_at,
      predictionWindow.production_end_at,
    );
    setForecastFor(toDatetimeLocalFromDate(clamped));
  }

  const usedFeatures = result?.prediction?.feature_snapshot_json || null;
  const featureRows = usedFeatures
    ? Object.entries(usedFeatures)
      .filter(([key]) => !["model_features", "feature_source", "production_window"].includes(key))
      .map(([key, value]) => [key, value === null || value === undefined ? "-" : String(value)])
    : [];

  return (
    <div className="grid two">
      <Card title="Predict Traffic">
        <form className="form" onSubmit={submit}>
          <div className="readonly-field">{selectedRegion?.name || "Select a region"}</div>
          {loadingWindow && <div className="alert alert-info">Loading production window...</div>}
          <label>
            Forecast time
            <input
              type="datetime-local"
              min={isoToDatetimeLocalValue(predictionWindow?.production_start_at)}
              max={isoToDatetimeLocalValue(predictionWindow?.production_end_at)}
              value={forecastFor}
              onChange={(event) => setForecastFor(event.target.value)}
            />
          </label>
          <div className="quick-actions">
            <button type="button" className="secondary" disabled={!predictionWindow} onClick={() => setQuickForecast(0)}>
              Start
            </button>
            <button type="button" className="secondary" disabled={!predictionWindow} onClick={() => setQuickForecast(1)}>
              Tomorrow
            </button>
            <button type="button" className="secondary" disabled={!predictionWindow} onClick={() => setQuickForecast(7)}>
              Next week
            </button>
            <button type="button" className="secondary" disabled={!predictionWindow} onClick={() => setQuickForecast(30)}>
              Next month
            </button>
          </div>
          <button disabled={!selectedRegion?.id || !forecastFor || !predictionWindow}>Predict</button>
        </form>
      </Card>
      <Card title="Prediction Result">
        {error && <div className="error">{error}</div>}
        {result ? (
          <div className="prediction-result">
            <div className="prediction-header">
              <div className="prediction-main">
                <strong>{Math.round(result.prediction.prediction).toLocaleString()}</strong>
                <span>vehicles/hour</span>
              </div>
              <div className="prediction-model">
                <span>Model</span>
                <strong>{result.model_version} ({result.model_variant})</strong>
              </div>
            </div>
            {usedFeatures && (
              <div className="feature-summary">
                <p><strong>Predicted Condition</strong></p>
                <div className="feature-grid">
                  {featureRows.map(([key, value]) => (
                    <div key={key}>
                      <span>{key}</span>
                      <strong>{value}</strong>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : <p className="muted">Submit a forecast request to see the result.</p>}
      </Card>
    </div>
  );
}
