import React, { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { reportCache } from "./lib/cache.js";

function ContributionChart({ rows, label }) {
  const [showAll, setShowAll] = useState(false);
  const shown = showAll ? rows : rows.slice(0, 10);
  return <>
    <ol className="feature-chart" aria-label={label}>
      {shown.map((row, index) => <li key={row.label} className="feature-row">
        <div className="feature-label"><span className="feature-rank">{index + 1}</span><span>{row.label}</span></div>
        <div className="feature-bar-track" aria-hidden="true"><span style={{ width: `${row.share_percent}%` }} /></div>
        <strong className="feature-share">{row.share_percent.toLocaleString("en", { maximumFractionDigits: 1 })}%</strong>
      </li>)}
    </ol>
    {rows.length > 10 && <button type="button" className="feature-show-all" onClick={() => setShowAll(!showAll)}>
      {showAll ? "Show top 10" : `Show all ${rows.length} inputs`}</button>}
  </>;
}

export default function FeatureImportancePanel({ region, enabled }) {
  const [report, setReport] = useState(null);
  const [selectedModel, setSelectedModel] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [refresh, setRefresh] = useState(0);

  useEffect(() => { setSelectedModel(""); }, [region?.id, region?.active_model_version_id]);
  const handledRefresh = useRef(refresh);
  // A report belongs to one activated training run, so it is loaded once per region and
  // model and kept for the next visit; Refresh asks the server again.
  useEffect(() => {
    if (!enabled || !region?.id) { setError(""); setLoading(false); return undefined; }
    const cacheKey = `importance:${region.id}:${region.active_model_version_id || ""}`;
    const forced = handledRefresh.current !== refresh;
    handledRefresh.current = refresh;
    const cached = forced ? undefined : reportCache.get(cacheKey);
    if (cached) {
      setReport(cached);
      setError("");
      setLoading(false);
      return undefined;
    }
    const controller = new AbortController();
    setLoading(true);
    setError("");
    api.featureImportance(region.id, region.active_model_version_id, { signal: controller.signal })
      .then((result) => {
        if (controller.signal.aborted) return;
        reportCache.set(cacheKey, result);
        setReport(result);
      })
      .catch((failure) => {
        if (controller.signal.aborted || failure.name === "AbortError") return;
        setReport(null);
        setError(failure.status === 404 ? "Update the backend to view feature importance." : failure.message);
      })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [enabled, region?.id, region?.active_model_version_id, refresh]);

  const visible = report?.region_id === region?.id
    && (report?.active_model_version_id ?? null) === (region?.active_model_version_id ?? null) ? report : null;
  const average = visible?.model_average;
  const models = !region?.active_model_version_id ? [] : Array.isArray(visible?.model_reports) ? visible.model_reports
    : visible?.model_variant ? [{ ...visible, model_name: visible.model_variant, is_serving: true }] : [];
  const selected = models.find((model) => model.model_name === selectedModel)
    || models.find((model) => model.is_serving) || models[0];
  const rows = selected?.features || [];
  const leading = rows.find((row) => row.mean_abs_shap > 0);
  const chartKey = `${region?.id}:${region?.active_model_version_id}:${refresh}`;

  return <div className="feature-sections">
    <section className="card feature-panel" aria-labelledby="feature-average-title">
      <div className="quality-heading">
        <div><h2 id="feature-average-title">Average across trained models</h2>
          <p className="feature-subtitle">Reports from the activated training run</p></div>
        <button type="button" className="secondary" disabled={loading || !region?.id}
          onClick={() => setRefresh((value) => value + 1)}>{loading ? "Updating…" : "Refresh"}</button>
      </div>
      {error && <div className="alert alert-error" role="alert">{error}</div>}
      {loading && !visible && <p role="status">Loading feature importance…</p>}
      {average && <p className="feature-coverage"><strong>{average.used_reports} of {average.total_models}</strong> trained model reports included</p>}
      {!region?.active_model_version_id && <div className="alert alert-info">Activate a model on the Models page to choose a training run.</div>}
      {region?.active_model_version_id && average?.status === "incomplete" && <div className="alert alert-info">
        The average needs a verified report with measurable contributions from each trained model. Some reports are missing or unavailable. Available reports can be viewed below.
      </div>}
      {visible && !average && <div className="alert alert-info">Update the backend to view the average for this training run.</div>}
      {average?.status === "ready" && <>
        <ContributionChart key={`average:${chartKey}`} rows={average.features} label="Average input contributions across trained models" />
      </>}
    </section>

    <section className="card feature-panel" aria-labelledby="feature-model-title">
      <div className="quality-heading"><div><h2 id="feature-model-title">Model details</h2>
        <p className="feature-subtitle">{visible?.model_version ? `${visible.model_version} · ${visible.dataset_filename || ""}` : "Choose a model to see its input contributions"}</p></div></div>
      {models.length > 0 && <div className="feature-model-picker"><label htmlFor="feature-model-choice">Model</label>
        <select id="feature-model-choice" value={selected?.model_name || ""} onChange={(event) => setSelectedModel(event.target.value)}>
          {models.map((model) => <option key={model.model_name} value={model.model_name}>
            {model.model_name}{model.is_serving ? " · Currently serving" : ""}
          </option>)}
        </select>
      </div>}
      {selected?.status !== "ready" && selected?.message && <div className="alert alert-info">{selected.message}</div>}
      {selected?.status === "ready" && <>
        {leading ? <div className="feature-highlight"><span>Most influential input for {selected.model_name}</span><strong>{leading.label}</strong></div>
          : <div className="alert alert-info">No measurable input contribution in this report.</div>}
        <ContributionChart key={`model:${selected.model_name}:${chartKey}`} rows={rows} label="Input contributions to selected model predictions" />
      </>}
    </section>
  </div>;
}
