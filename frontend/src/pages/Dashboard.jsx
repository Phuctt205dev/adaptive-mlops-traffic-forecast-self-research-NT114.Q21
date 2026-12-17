import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { hourBucket } from "../regionScope.js";
import TrafficStateIcon from "../components/TrafficStateIcon.jsx";
import { densityColor, formatDayLabel, formatHour, isSameHour, trafficState } from "../lib/traffic.js";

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

export default function Dashboard({ regions, selectedRegion, datasets, models, user }) {
  const activeModel = models.find((item) => item.id === selectedRegion?.active_model_version_id);
  const activeModelText = activeModel
    ? `${activeModel.version} (${activeModel.variant})`
    : selectedRegion?.active_model_version && selectedRegion?.active_model_variant
      ? `${selectedRegion.active_model_version} (${selectedRegion.active_model_variant})`
      : "";
  const readyDatasets = datasets.filter((item) => item.status === "valid").length;
  const [hourlyForecasts, setHourlyForecasts] = useState([]);
  const [dailyForecasts, setDailyForecasts] = useState([]);
  const [selectedDayIndex, setSelectedDayIndex] = useState(0);
  const [dailyMode, setDailyMode] = useState("list");
  const [loadingForecasts, setLoadingForecasts] = useState(false);
  const [forecastError, setForecastError] = useState("");
  const [highlightedHourIndex, setHighlightedHourIndex] = useState(null);
  const hourlyStripRef = useRef(null);
  const hourCardRefs = useRef([]);
  const currentHour = useCurrentHour();
  const forecastContext = `${selectedRegion?.id || ""}:${selectedRegion?.active_model_version_id || ""}`;
  const loadedContext = useRef("");

  // Leave the day-detail view only when the region or model changes, not on the hourly refresh.
  useEffect(() => {
    setSelectedDayIndex(0);
    setDailyMode("list");
  }, [forecastContext]);

  useEffect(() => {
    if (!selectedRegion?.id || !selectedRegion.active_model_version_id) {
      loadedContext.current = "";
      setHourlyForecasts([]);
      setDailyForecasts([]);
      setForecastError("");
      setLoadingForecasts(false);
      return undefined;
    }

    let cancelled = false;
    async function loadForecasts() {
      if (loadedContext.current !== forecastContext) {
        // Do not keep showing another region's forecast while this one loads.
        setHourlyForecasts([]);
        setDailyForecasts([]);
      }
      setLoadingForecasts(true);
      setForecastError("");
      try {
        const dashboard = await api.forecastDashboard(selectedRegion.id);
        const hourlyResults = (dashboard.hourly_24h || []).map((point) => {
          const value = Math.round(point.prediction);
          return {
            date: new Date(point.forecast_for),
            value,
            condition: trafficState(value),
          };
        });
        const dailyResults = (dashboard.daily_7d || []).map((day) => {
          const min = Math.round(day.min_prediction);
          const max = Math.round(day.max_prediction);
          const avg = Math.round(day.avg_prediction);
          return {
            date: new Date(day.date),
            min,
            max,
            avg,
            condition: trafficState(avg),
            points: (day.points || []).map((point) => ({
              date: new Date(point.forecast_for),
              value: Math.round(point.prediction),
            })),
          };
        });

        if (!cancelled) {
          loadedContext.current = forecastContext;
          setHourlyForecasts(hourlyResults);
          setDailyForecasts(dailyResults);
        }
      } catch (err) {
        if (!cancelled) {
          loadedContext.current = "";
          setHourlyForecasts([]);
          setDailyForecasts([]);
          setForecastError(err.message);
        }
      } finally {
        if (!cancelled) setLoadingForecasts(false);
      }
    }

    loadForecasts();
    return () => {
      cancelled = true;
    };
  }, [selectedRegion?.id, selectedRegion?.active_model_version_id, currentHour]);

  const selectedDay = dailyForecasts[selectedDayIndex];
  const strongestHour = hourlyForecasts.reduce((best, item) => (
    !best || item.value > best.value ? item : best
  ), null);
  const strongestHourIndex = strongestHour
    ? hourlyForecasts.findIndex((item) => item.date.getTime() === strongestHour.date.getTime())
    : -1;
  const dailyScaleMax = Math.max(1, ...dailyForecasts.map((item) => item.max));

  useEffect(() => {
    const strip = hourlyStripRef.current;
    if (!strip) return undefined;

    function handleWheel(event) {
      if (Math.abs(event.deltaY) <= Math.abs(event.deltaX)) return;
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

  return (
    <div className="forecast-dashboard">
      {forecastError && <div className="alert alert-error">{forecastError}</div>}

      <section className="weather-panel hourly-panel">
        <div className="weather-panel-header">
          <div>
            <span className="panel-label">Next 24 Hours</span>
            <h3>Hourly traffic outlook</h3>
          </div>
          <div className="forecast-panel-actions">
            {activeModelText && <span className="forecast-chip">{activeModelText}</span>}
            <button type="button" className="forecast-chip forecast-chip-peak" onClick={scrollToPeakHour}>
              <strong>{strongestHour ? strongestHour.value.toLocaleString() : "-"}</strong>
              Peak hour
            </button>
            {loadingForecasts && <span className="forecast-loading">Updating...</span>}
          </div>
        </div>
        <div className="hourly-strip" tabIndex={0} ref={hourlyStripRef}>
          {hourlyForecasts.length ? hourlyForecasts.map((item, index) => (
            <div
              className={`hour-card hour-card-${item.condition.tone} ${
                highlightedHourIndex === index ? "hour-card-peak-highlight" : ""
              }`}
              key={item.date.toISOString()}
              ref={(element) => { hourCardRefs.current[index] = element; }}
            >
              <span className="hour-time">{isSameHour(item.date, new Date()) ? "Now" : formatHour(item.date)}</span>
              <TrafficStateIcon tone={item.condition.tone} />
              <b>{item.value.toLocaleString()}</b>
              <small>{item.condition.label}</small>
            </div>
          )) : (
            <p className="muted">No hourly forecast available.</p>
          )}
        </div>
      </section>

      <section className="weather-panel daily-panel">
        <div className="weather-panel-header">
          <div>
            <span className="panel-label">{dailyMode === "chart" ? "Daily Detail" : "7-Day Forecast"}</span>
            <h3>{dailyMode === "chart" && selectedDay ? formatDayLabel(selectedDay.date, selectedDayIndex) : "Daily traffic range"}</h3>
          </div>
          {dailyMode === "chart" && (
            <button type="button" className="secondary compact-button" onClick={() => setDailyMode("list")}>
              Back to 7 days
            </button>
          )}
        </div>

        {dailyMode === "list" ? (
          <div className="daily-list">
            {dailyForecasts.length ? dailyForecasts.map((item, index) => (
              <button
                type="button"
                className={`daily-row ${selectedDayIndex === index ? "daily-row-active" : ""}`}
                key={item.date.toISOString()}
                onClick={() => {
                  setSelectedDayIndex(index);
                  setDailyMode("chart");
                }}
              >
                <span>{formatDayLabel(item.date, index)}</span>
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
              <p className="muted">No daily forecast available.</p>
            )}
          </div>
        ) : selectedDay ? (
            <div className="daily-detail">
              <div className="daily-detail-summary">
                <div>
                  <strong>{selectedDay.avg.toLocaleString()}</strong>
                  <span>average vehicles/hour</span>
                </div>
                <div className={`condition-pill condition-${selectedDay.condition.tone}`}>
                  <TrafficStateIcon tone={selectedDay.condition.tone} /> {selectedDay.condition.label}
                </div>
                <div>
                  <strong>{selectedDay.min.toLocaleString()} - {selectedDay.max.toLocaleString()}</strong>
                  <span>daily range</span>
                </div>
              </div>
              <TrafficChart points={selectedDay.points} />
            </div>
        ) : (
            <p className="muted">Select a forecast day to see the traffic curve.</p>
        )}
      </section>
    </div>
  );
}

function TrafficChart({ points }) {
  if (!points?.length) return null;
  const width = 720;
  const height = 260;
  const padding = 28;
  const values = points.map((point) => point.value);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = Math.max(1, max - min);
  const coords = points.map((point, index) => {
    const x = padding + (index / (points.length - 1)) * (width - padding * 2);
    const y = height - padding - ((point.value - min) / range) * (height - padding * 2);
    return { x, y, point };
  });
  const line = coords.map((coord) => `${coord.x},${coord.y}`).join(" ");
  const area = `${padding},${height - padding} ${line} ${width - padding},${height - padding}`;
  const peak = coords.reduce((best, coord) => (coord.point.value > best.point.value ? coord : best), coords[0]);

  return (
    <div className="traffic-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Traffic volume chart">
        <defs>
          <linearGradient id="trafficArea" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#fb923c" stopOpacity="0.6" />
            <stop offset="100%" stopColor="#facc15" stopOpacity="0.18" />
          </linearGradient>
        </defs>
        {[0, 1, 2, 3].map((lineIndex) => {
          const y = padding + lineIndex * ((height - padding * 2) / 3);
          return <line key={lineIndex} x1={padding} x2={width - padding} y1={y} y2={y} className="chart-grid-line" />;
        })}
        <polygon points={area} className="chart-area" />
        <polyline points={line} className="chart-line" />
        <circle cx={peak.x} cy={peak.y} r="6" className="chart-peak" />
      </svg>
      <div className="chart-axis">
        <span>00:00</span>
        <span>06:00</span>
        <span>12:00</span>
        <span>18:00</span>
        <span>23:00</span>
      </div>
      <div className="chart-summary">
        <span>Low {min.toLocaleString()}</span>
        <strong>Peak {peak.point.value.toLocaleString()} vehicles/hour</strong>
        <span>High {max.toLocaleString()}</span>
      </div>
    </div>
  );
}
