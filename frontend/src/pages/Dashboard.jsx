import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { hourBucket } from "../regionScope.js";
import TrafficStateIcon from "../components/TrafficStateIcon.jsx";
import { reportCache } from "../lib/cache.js";
import { hourOfWall, wallValue, zoneNowValue } from "../lib/time.js";
import { densityColor, formatDayLabel, formatHour, trafficState } from "../lib/traffic.js";

// Changes when a new hour starts or when the tab becomes visible again, so the
// dashboard asks for fresh forecasts instead of showing an hour-old snapshot.
function useCurrentHour() {
  const [hour, setHour] = useState(() => hourBucket());
  useEffect(() => {
    const update = () => setHour((current) => {
      const next = hourBucket();
      return next === current ? current : next;
    });
    const onVisible = () => { if (!document.hidden) update(); };
    const timer = window.setInterval(update, 60000);
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("focus", update);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("focus", update);
    };
  }, []);
  return hour;
}

// forecast_for is the region's wall-clock hour; Date(...) and the label formatter both
// use the browser zone, so the hour shown is the one the API sent.
function toForecasts(dashboard) {
  const hourly = (dashboard.hourly_24h || []).map((point) => {
    const value = Math.round(point.prediction);
    return { date: new Date(wallValue(point.forecast_for)), wall: wallValue(point.forecast_for), value, condition: trafficState(value) };
  });
  const daily = (dashboard.daily_7d || []).map((day) => {
    const min = Math.round(day.min_prediction);
    const max = Math.round(day.max_prediction);
    const avg = Math.round(day.avg_prediction);
    return {
      date: new Date(`${String(day.date).slice(0, 10)}T00:00`),
      min,
      max,
      avg,
      condition: trafficState(avg),
      points: (day.points || []).map((point) => ({ date: new Date(wallValue(point.forecast_for)), value: Math.round(point.prediction) })),
    };
  });
  return { hourly, daily };
}

const EMPTY = { hourly: [], daily: [] };

export default function Dashboard({ selectedRegion }) {
  const activeModelText = selectedRegion?.active_model_version && selectedRegion?.active_model_variant
    ? `${selectedRegion.active_model_version} · ${selectedRegion.active_model_variant}`
    : "";
  const regionId = selectedRegion?.id;
  const modelId = selectedRegion?.active_model_version_id;
  const timezone = selectedRegion?.timezone;
  const currentHour = useCurrentHour();
  const cacheKey = `dashboard:${regionId}:${modelId}:${currentHour}`;
  const [forecasts, setForecasts] = useState(() => reportCache.get(cacheKey) || EMPTY);
  const [selectedDayIndex, setSelectedDayIndex] = useState(0);
  const [loadingForecasts, setLoadingForecasts] = useState(false);
  const [forecastError, setForecastError] = useState("");
  const [highlightedHourIndex, setHighlightedHourIndex] = useState(null);
  const hourlyStripRef = useRef(null);
  const hourCardRefs = useRef([]);
  const forecastContext = `${regionId || ""}:${modelId || ""}`;
  const loadedContext = useRef(reportCache.get(cacheKey) ? forecastContext : "");

  // Leave the selected day only when the region or model changes, not on the hourly refresh.
  useEffect(() => {
    setSelectedDayIndex(0);
  }, [forecastContext]);

  useEffect(() => {
    if (!regionId || !modelId) {
      loadedContext.current = "";
      setForecasts(EMPTY);
      setForecastError("");
      setLoadingForecasts(false);
      return undefined;
    }
    // The same hour was already loaded in this tab (for example before visiting another page).
    const cached = reportCache.get(cacheKey);
    if (cached) {
      loadedContext.current = forecastContext;
      setForecasts(cached);
      setForecastError("");
      setLoadingForecasts(false);
      return undefined;
    }

    const controller = new AbortController();
    if (loadedContext.current !== forecastContext) {
      // Do not keep showing another region's forecast while this one loads.
      setForecasts(EMPTY);
    }
    setLoadingForecasts(true);
    setForecastError("");
    api.forecastDashboard(regionId, { signal: controller.signal })
      .then((dashboard) => {
        if (controller.signal.aborted) return;
        const next = reportCache.set(cacheKey, toForecasts(dashboard));
        loadedContext.current = forecastContext;
        setForecasts(next);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        loadedContext.current = "";
        setForecasts(EMPTY);
        setForecastError(err.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingForecasts(false);
      });
    return () => controller.abort();
  }, [regionId, modelId, currentHour]);

  const { hourly: hourlyForecasts, daily: dailyForecasts } = forecasts;
  const selectedDay = dailyForecasts[selectedDayIndex] || dailyForecasts[0];
  const strongestHour = hourlyForecasts.reduce((best, item) => (
    !best || item.value > best.value ? item : best
  ), null);
  const strongestHourIndex = strongestHour ? hourlyForecasts.indexOf(strongestHour) : -1;
  const dailyScaleMax = Math.max(1, ...dailyForecasts.map((item) => item.max));
  const nowHour = hourOfWall(zoneNowValue(timezone));
  const average = hourlyForecasts.length
    ? Math.round(hourlyForecasts.reduce((sum, item) => sum + item.value, 0) / hourlyForecasts.length)
    : null;

  useEffect(() => {
    const strip = hourlyStripRef.current;
    if (!strip) return undefined;

    function handleWheel(event) {
      if (Math.abs(event.deltaY) <= Math.abs(event.deltaX)) return;
      if (strip.scrollWidth <= strip.clientWidth) return;
      strip.scrollLeft += event.deltaY;
      event.preventDefault();
      event.stopPropagation();
    }

    strip.addEventListener("wheel", handleWheel, { passive: false });
    return () => strip.removeEventListener("wheel", handleWheel);
  }, []);

  function scrollToPeakHour() {
    if (strongestHourIndex < 0) return;
    setHighlightedHourIndex(strongestHourIndex);
    hourCardRefs.current[strongestHourIndex]?.scrollIntoView({
      behavior: "smooth",
      block: "nearest",
      inline: "center",
    });
    window.setTimeout(() => setHighlightedHourIndex(null), 1600);
  }

  if (!regionId) {
    return <div className="empty-state">Create a region to see its traffic forecast.</div>;
  }
  if (!modelId) {
    return <div className="empty-state">{selectedRegion.name} has no active model yet. Activate a model on the Models page to see forecasts.</div>;
  }

  return (
    <div className="forecast-dashboard">
      {forecastError && <div className="alert alert-error" role="alert">{forecastError}</div>}

      <div className="kpi-row">
        <div className="kpi">
          <span>Next hour</span>
          <strong>{hourlyForecasts[0] ? hourlyForecasts[0].value.toLocaleString() : "-"}</strong>
          <small>{hourlyForecasts[0] ? `${hourlyForecasts[0].condition.label} · vehicles/hour` : "vehicles/hour"}</small>
        </div>
        <button type="button" className="kpi kpi-button" onClick={scrollToPeakHour} disabled={!strongestHour}
          title="Show the busiest hour in the next 24 hours">
          <span>Peak in 24h</span>
          <strong>{strongestHour ? strongestHour.value.toLocaleString() : "-"}</strong>
          <small>{strongestHour ? `at ${formatHour(strongestHour.date)}` : "vehicles/hour"}</small>
        </button>
        <div className="kpi">
          <span>24h average</span>
          <strong>{average !== null ? average.toLocaleString() : "-"}</strong>
          <small>vehicles/hour</small>
        </div>
        <div className="kpi">
          <span>Serving model</span>
          <strong className="kpi-text">{activeModelText || "-"}</strong>
          <small>{loadingForecasts ? "Updating…" : timezone || ""}</small>
        </div>
      </div>

      <section className="card hourly-panel" aria-labelledby="hourly-title">
        <div className="card-header">
          <div>
            <h2 id="hourly-title">Next 24 hours</h2>
            <p className="card-subtitle">Hourly traffic outlook, vehicles/hour</p>
          </div>
          <div className="traffic-legend" aria-label="Traffic levels">
            {["light", "moderate", "busy", "heavy"].map((tone) => (
              <span key={tone} className={`traffic-legend-item tone-${tone}`}>{tone}</span>
            ))}
          </div>
        </div>
        <div className="hourly-strip" tabIndex={0} ref={hourlyStripRef} aria-label="Hourly forecast">
          {hourlyForecasts.length ? hourlyForecasts.map((item, index) => (
            <div
              className={`hour-card hour-card-${item.condition.tone}${highlightedHourIndex === index ? " hour-card-peak-highlight" : ""}`}
              key={item.wall || index}
              ref={(element) => { hourCardRefs.current[index] = element; }}
            >
              <span className="hour-time">{item.wall && hourOfWall(item.wall) === nowHour ? "Now" : formatHour(item.date)}</span>
              <TrafficStateIcon tone={item.condition.tone} />
              <b>{item.value.toLocaleString()}</b>
              <small>{item.condition.label}</small>
            </div>
          )) : (
            <p className="muted">{loadingForecasts ? "Loading forecast…" : "No hourly forecast available."}</p>
          )}
        </div>
      </section>

      <div className="daily-layout">
        <section className="card daily-panel" aria-labelledby="daily-title">
          <div className="card-header">
            <div>
              <h2 id="daily-title">7-day forecast</h2>
              <p className="card-subtitle">Daily range; select a day to see its curve</p>
            </div>
          </div>
          <div className="daily-list" role="listbox" aria-label="Forecast days">
            {dailyForecasts.length ? dailyForecasts.map((item, index) => (
              <button
                type="button"
                role="option"
                aria-selected={selectedDayIndex === index}
                className={`daily-row ${selectedDayIndex === index ? "daily-row-active" : ""}`}
                key={item.date.toISOString()}
                onClick={() => setSelectedDayIndex(index)}
              >
                <span className="daily-day">{formatDayLabel(item.date, index)}</span>
                <TrafficStateIcon tone={item.condition.tone} />
                <span className="daily-range">
                  <em>{item.min.toLocaleString()}</em>
                  <i
                    style={{
                      "--range-start": `${Math.max(0, Math.min(100, (item.min / dailyScaleMax) * 100))}%`,
                      "--range-width": `${Math.max(6, Math.min(100, ((item.max - item.min) / dailyScaleMax) * 100))}%`,
                      "--density-low": densityColor(item.min, dailyScaleMax),
                      "--density-high": densityColor(item.max, dailyScaleMax),
                    }}
                  />
                  <strong>{item.max.toLocaleString()}</strong>
                </span>
              </button>
            )) : (
              <p className="muted">{loadingForecasts ? "Loading forecast…" : "No daily forecast available."}</p>
            )}
          </div>
        </section>

        <section className="card daily-detail-panel" aria-labelledby="day-detail-title">
          <div className="card-header">
            <div>
              <h2 id="day-detail-title">{selectedDay ? formatDayLabel(selectedDay.date, dailyForecasts.indexOf(selectedDay)) : "Day detail"}</h2>
              <p className="card-subtitle">Hour-by-hour traffic for the selected day</p>
            </div>
            {selectedDay && (
              <span className={`condition-pill condition-${selectedDay.condition.tone}`}>
                <TrafficStateIcon tone={selectedDay.condition.tone} /> {selectedDay.condition.label}
              </span>
            )}
          </div>
          {selectedDay ? (
            <div className="daily-detail">
              <dl className="stat-strip">
                <div><dt>Average</dt><dd>{selectedDay.avg.toLocaleString()}</dd></div>
                <div><dt>Low</dt><dd>{selectedDay.min.toLocaleString()}</dd></div>
                <div><dt>High</dt><dd>{selectedDay.max.toLocaleString()}</dd></div>
              </dl>
              <TrafficChart points={selectedDay.points} />
            </div>
          ) : (
            <p className="muted">Select a forecast day to see the traffic curve.</p>
          )}
        </section>
      </div>
    </div>
  );
}

function TrafficChart({ points }) {
  if (!points?.length) return null;
  const width = 720;
  const height = 220;
  const padX = 12;
  const padY = 16;
  const values = points.map((point) => point.value);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = Math.max(1, max - min);
  const coords = points.map((point, index) => {
    const x = padX + (index / Math.max(1, points.length - 1)) * (width - padX * 2);
    const y = height - padY - ((point.value - min) / range) * (height - padY * 2);
    return { x, y, point };
  });
  const line = coords.map((coord) => `${coord.x},${coord.y}`).join(" ");
  const area = `${padX},${height - padY} ${line} ${width - padX},${height - padY}`;
  const peak = coords.reduce((best, coord) => (coord.point.value > best.point.value ? coord : best), coords[0]);
  const axis = [0, 6, 12, 18, 23].filter((index) => index < points.length);

  return (
    <div className="traffic-chart">
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img"
        aria-label={`Traffic from ${min.toLocaleString()} to ${max.toLocaleString()} vehicles per hour; peak ${peak.point.value.toLocaleString()} at ${formatHour(peak.point.date)}`}>
        <defs>
          <linearGradient id="trafficArea" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#2563eb" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#2563eb" stopOpacity="0.02" />
          </linearGradient>
        </defs>
        {[0, 1, 2, 3].map((lineIndex) => {
          const y = padY + lineIndex * ((height - padY * 2) / 3);
          return <line key={lineIndex} x1={padX} x2={width - padX} y1={y} y2={y} className="chart-grid-line" />;
        })}
        <polygon points={area} className="chart-area" />
        <polyline points={line} className="chart-line" />
        <circle cx={peak.x} cy={peak.y} r="4" className="chart-peak" />
      </svg>
      <div className="chart-axis">
        {axis.map((index) => <span key={index}>{formatHour(points[index].date)}</span>)}
      </div>
      <p className="chart-summary">
        Peak <strong>{peak.point.value.toLocaleString()}</strong> vehicles/hour at {formatHour(peak.point.date)}
      </p>
    </div>
  );
}
