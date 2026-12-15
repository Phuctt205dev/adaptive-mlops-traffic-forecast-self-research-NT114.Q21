import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, ApiError, getStoredToken, setStoredToken } from "./api";
import ModelQualityPanel from "./ModelQualityPanel";
import FeatureImportancePanel from "./FeatureImportancePanel";
import TrainingMonitor from "./TrainingMonitor";
import { announceTrainingStarted } from "./trainingMonitorState";
import TrainingConfiguration from "./TrainingConfiguration.jsx";
import ConfirmDialog from "./ConfirmDialog.jsx";
import ActivateCheckDialog from "./ActivateCheckDialog.jsx";
import { activationDecision, lastWeekWarning } from "./activationCheck.js";
import CleanupDialog from "./CleanupDialog.jsx";
import { readPendingCleanup } from "./cleanupProgress.js";
import { anyPreparing, holdPage, preparedNote, runningTraining } from "./pageProgress.js";
import { pages, rememberedPage, rememberPage } from "./pageNavigation.js";
import {
  GPU_TRAINING_LOCKED, defaultTrainingWindow, localTrainingUsable, normalizeTrainingConfiguration,
  trainingDateLimits, trainingWindowProblem,
} from "./trainingConfiguration.js";
import DatasetCheckReport from "./DatasetCheckReport.jsx";
import { decisionNote, driftStatusClass, driftStatusText, historyRetrainText, historyTrafficText, retrainReasonText, scheduleText, skipReasonText, trafficChange, windowTimeText } from "./driftText.js";
import {
  belongsToRegion, createRequestGate, hourBucket, isScopeLoaded, itemsForRegion, scopedItems,
} from "./regionScope.js";
import "./styles.css";

const trainingModelOptions = [
  {
    id: "random_forest_lag",
    label: "Random Forest",
    group: "Tree models",
  },
  {
    id: "xgboost_lag",
    label: "XGBoost",
    group: "Tree models",
  },
  {
    id: "lightgbm_lag",
    label: "LightGBM",
    group: "Tree models",
  },
  {
    id: "lstm",
    label: "LSTM",
    group: "Deep learning",
  },
  {
    id: "gru",
    label: "GRU",
    group: "Deep learning",
  },
];

const defaultTrainingModels = trainingModelOptions.map((option) => option.id);

function rememberedRegion(userId) {
  try { return localStorage.getItem(`traffic_region_${userId}`) || ""; }
  catch { return ""; }
}

function formatDate(value) {
  return value ? new Date(value).toLocaleString() : "-";
}

function isoToDatetimeLocalValue(value) {
  if (!value) return "";
  return value.slice(0, 16);
}

function localDatetimeToIsoWithOffset(value) {
  const date = new Date(value);
  const offsetMinutes = -date.getTimezoneOffset();
  const sign = offsetMinutes >= 0 ? "+" : "-";
  const absOffset = Math.abs(offsetMinutes);
  const pad = (number) => String(number).padStart(2, "0");
  const normalizedValue = value.length === 16 ? `${value}:00` : value;
  return `${normalizedValue}${sign}${pad(Math.floor(absOffset / 60))}:${pad(absOffset % 60)}`;
}

function addDaysToIso(value, days) {
  const date = new Date(value);
  date.setDate(date.getDate() + days);
  return date;
}

function clampDate(date, minValue, maxValue) {
  const min = new Date(minValue);
  const max = new Date(maxValue);
  if (date < min) return min;
  if (date > max) return max;
  return date;
}

function toDatetimeLocalFromDate(date) {
  const pad = (value) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function toDateOnly(value) {
  if (!value) return "";
  const date = new Date(value);
  const pad = (number) => String(number).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function currentForecastStart(window) {
  if (!window?.production_start_at || !window?.production_end_at) return null;
  const now = new Date();
  now.setMinutes(0, 0, 0);
  return clampDate(now, window.production_start_at, window.production_end_at);
}

function mapPreviewUrl(latitude, longitude) {
  const lat = Number(latitude);
  const lon = Number(longitude);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return "";
  const delta = 0.035;
  const bbox = [
    lon - delta,
    lat - delta,
    lon + delta,
    lat + delta,
  ].join(",");
  return `https://www.openstreetmap.org/export/embed.html?bbox=${bbox}&layer=mapnik&marker=${lat},${lon}`;
}

function StatusBadge({ value }) {
  return <span className={`badge badge-${value}`}>{value || "unknown"}</span>;
}

function trafficState(value) {
  if (value >= 5200) return { label: "Heavy", tone: "heavy" };
  if (value >= 3600) return { label: "Busy", tone: "busy" };
  if (value >= 1800) return { label: "Moderate", tone: "moderate" };
  return { label: "Light", tone: "light" };
}

function trafficCondition(value) {
  if (value >= 5200) return { label: "Heavy", icon: "🚦", tone: "heavy" };
  if (value >= 3600) return { label: "Busy", icon: "🚗", tone: "busy" };
  if (value >= 1800) return { label: "Moderate", icon: "🚙", tone: "moderate" };
  return { label: "Light", icon: "🛣️", tone: "light" };
}

function roundToNextHour(date = new Date()) {
  const next = new Date(date);
  next.setMinutes(0, 0, 0);
  next.setHours(next.getHours() + 1);
  return next;
}

function addHours(date, hours) {
  const next = new Date(date);
  next.setHours(next.getHours() + hours);
  return next;
}

function formatHour(date) {
  return new Intl.DateTimeFormat("en", { hour: "2-digit", minute: "2-digit" }).format(date);
}

function isSameHour(left, right) {
  return left.getFullYear() === right.getFullYear()
    && left.getMonth() === right.getMonth()
    && left.getDate() === right.getDate()
    && left.getHours() === right.getHours();
}

function formatDayLabel(date, index) {
  if (index === 0) return "Today";
  if (index === 1) return "Tomorrow";
  return new Intl.DateTimeFormat("en", { weekday: "short", month: "short", day: "2-digit" }).format(date);
}

function densityColor(value, maxValue) {
  const ratio = Math.max(0, Math.min(1, maxValue ? value / maxValue : 0));
  const stops = [
    [0, [34, 197, 94]],
    [0.38, [132, 204, 22]],
    [0.58, [250, 204, 21]],
    [0.78, [249, 115, 22]],
    [1, [239, 68, 68]],
  ];
  const upperIndex = stops.findIndex(([stop]) => ratio <= stop);
  const [startStop, startColor] = stops[Math.max(0, upperIndex - 1)];
  const [endStop, endColor] = stops[upperIndex < 0 ? stops.length - 1 : upperIndex];
  const span = Math.max(0.001, endStop - startStop);
  const localRatio = Math.max(0, Math.min(1, (ratio - startStop) / span));
  const [red, green, blue] = startColor.map((channel, index) => (
    Math.round(channel + (endColor[index] - channel) * localRatio)
  ));
  return `rgb(${red}, ${green}, ${blue})`;
}

function Card({ title, children, action }) {
  return (
    <section className="card">
      <div className="card-header">
        <h2>{title}</h2>
        {action}
      </div>
      {children}
    </section>
  );
}

function RegionDropdown({ regions, selectedRegion, onChange }) {
  const [open, setOpen] = useState(false);
  const dropdownRef = useRef(null);

  useEffect(() => {
    function handlePointerDown(event) {
      if (!dropdownRef.current?.contains(event.target)) setOpen(false);
    }
    document.addEventListener("pointerdown", handlePointerDown);
    return () => document.removeEventListener("pointerdown", handlePointerDown);
  }, []);

  if (!regions.length) {
    return <div className="region-dropdown region-dropdown-empty">No regions</div>;
  }

  return (
    <div className={`region-dropdown ${open ? "region-dropdown-open" : ""}`} ref={dropdownRef}>
      <button
        type="button"
        className="region-dropdown-trigger"
        onClick={() => setOpen((value) => !value)}
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        <span>{selectedRegion?.name || "Select region"}</span>
        <Icon name="chevron" />
      </button>
      {open && (
        <div className="region-dropdown-menu" role="listbox">
          {regions.map((region) => (
            <button
              type="button"
              className={region.id === selectedRegion?.id ? "region-dropdown-option active" : "region-dropdown-option"}
              key={region.id}
              onClick={() => {
                onChange(region.id);
                setOpen(false);
              }}
              role="option"
              aria-selected={region.id === selectedRegion?.id}
            >
              <span>{region.name}</span>
              {region.id === selectedRegion?.id && <small>Selected</small>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function TrafficStateIcon({ tone }) {
  const cars = { light: 1, moderate: 2, busy: 3, heavy: 4 }[tone] || 1;
  const common = {
    viewBox: "0 0 64 42",
    role: "img",
    "aria-hidden": "true",
    className: `traffic-state-icon traffic-state-icon-${tone}`,
  };

  return (
    <svg {...common}>
      {Array.from({ length: cars }).map((_, index) => {
        const x = 8 + index * 13;
        const y = index % 2 === 0 ? 16 : 6;
        return (
          <g className="traffic-car" key={index} transform={`translate(${x} ${y})`}>
            <path d="M3 12h18l-2-6H5l-2 6Z" />
            <path d="M7 6l2-3h6l2 3" />
            <circle cx="7" cy="15" r="2" />
            <circle cx="17" cy="15" r="2" />
          </g>
        );
      })}
    </svg>
  );
}

function AuthPage({ onLogin, initialError = "" }) {
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("admin@example.com");
  const [password, setPassword] = useState("admin123456");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    try {
      if (mode === "register") {
        await api.register(email, password);
      }
      const result = await api.login(email, password);
      setStoredToken(result.access_token);
      await onLogin();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="auth-page">
      <form className="auth-card" onSubmit={submit}>
        <p className="eyebrow">Adaptive MLOps</p>
        <h1>Traffic Management Website</h1>
        <p className="muted">
          Login to manage regions, datasets, models and traffic predictions.
        </p>
        <label>
          Email
          <input value={email} onChange={(event) => setEmail(event.target.value)} />
        </label>
        <label>
          Password
          <input
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
        </label>
        {(error || initialError) && <div className="error" role="alert">{error || initialError}</div>}
        <button disabled={loading}>{loading ? "Working..." : mode === "login" ? "Login" : "Register"}</button>
        <button
          className="link-button"
          type="button"
          onClick={() => setMode(mode === "login" ? "register" : "login")}
        >
          {mode === "login" ? "Create user account" : "Back to login"}
        </button>
      </form>
    </main>
  );
}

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

function Dashboard({ regions, selectedRegion, datasets, models, user }) {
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

function RegionManager({ regions, selectedRegion, refresh, userId }) {
  const lookupSequence = useRef(0);
  const [lookupReady, setLookupReady] = useState(false);
  const [creating, setCreating] = useState(false);
  const [deletingRegionId, setDeletingRegionId] = useState(null);
  const [regionToDelete, setRegionToDelete] = useState(() => readPendingCleanup(userId, "region"));
  const [lookupQuery, setLookupQuery] = useState("");
  const [lookingUp, setLookingUp] = useState(false);
  const [form, setForm] = useState({
    name: "",
    description: "",
    latitude: "10.776900",
    longitude: "106.700900",
    timezone: "Asia/Ho_Chi_Minh",
  });
  const [message, setMessage] = useState("");
  const [toggleError, setToggleError] = useState("");
  const mapUrl = mapPreviewUrl(form.latitude, form.longitude);

  useEffect(() => {
    lookupSequence.current += 1;
    setLookupReady(false);
    setLookingUp(false);
    if (!selectedRegion) return;
    setForm({
      name: selectedRegion.name || "",
      description: selectedRegion.description || "",
      latitude: String(selectedRegion.latitude ?? ""),
      longitude: String(selectedRegion.longitude ?? ""),
      timezone: selectedRegion.timezone || "",
    });
    setLookupQuery("");
  }, [selectedRegion?.id]);

  async function createRegion(event) {
    event.preventDefault();
    if (!lookupReady || lookingUp || creating) return;
    setCreating(true);
    setMessage("");
    try {
      await api.createRegion({
        ...form,
        latitude: Number(form.latitude),
        longitude: Number(form.longitude),
      });
      setForm({ ...form, name: "", description: "" });
      setLookupReady(false);
      await refresh();
      setMessage("Region created.");
    } catch (err) {
      setMessage(err.message);
    } finally {
      setCreating(false);
    }
  }

  async function lookupLocation() {
    if (!lookupQuery.trim()) return;
    const sequence = ++lookupSequence.current;
    setLookupReady(false);
    setMessage("");
    setLookingUp(true);
    try {
      const result = await api.lookupRegion(lookupQuery);
      if (sequence !== lookupSequence.current) return;
      setForm({
        name: result.name,
        description: result.display_name,
        latitude: result.latitude,
        longitude: result.longitude,
        timezone: result.timezone,
      });
      setLookupReady(true);
    } catch (err) {
      if (sequence === lookupSequence.current) setMessage(err.message);
    } finally {
      if (sequence === lookupSequence.current) setLookingUp(false);
    }
  }

  async function toggleRegion(region) {
    setToggleError("");
    try {
      await api.updateRegion(region.id, { is_active: !region.is_active });
    } catch (err) {
      setToggleError(`Could not ${region.is_active ? "disable" : "enable"} ${region.name}: ${err.message}`);
      return;
    }
    try {
      await refresh();
    } catch (err) {
      setToggleError(`The change was saved, but the region list could not be refreshed: ${err.message}`);
    }
  }

  function activeModelLabel(region) {
    if (region.active_model_version && region.active_model_variant) {
      return `${region.active_model_version} (${region.active_model_variant})`;
    }
    return region.active_model_version_id || "-";
  }

  return (
    <div className="region-layout">
      <Card title="Create Region">
        <form className="form" onSubmit={createRegion}>
          <div className="region-create-layout">
            <div className="region-form-panel">
              <div className="lookup-row">
                <input
                  placeholder="Search city or place, e.g. Ho Chi Minh City"
                  value={lookupQuery}
                  onChange={(e) => {
                    lookupSequence.current += 1;
                    setLookupReady(false);
                    setLookingUp(false);
                    setLookupQuery(e.target.value);
                  }}
                  disabled={creating}
                />
                <button
                  type="button"
                  className="secondary"
                  disabled={creating || lookingUp || !lookupQuery.trim()}
                  onClick={lookupLocation}
                >
                  {lookingUp ? "Looking..." : "Lookup"}
                </button>
              </div>
              <div className="region-form-grid">
                <input aria-label="Location" placeholder="Location" value={form.description} readOnly />
                <input aria-label="Latitude" placeholder="Latitude" value={form.latitude} readOnly />
                <input aria-label="Longitude" placeholder="Longitude" value={form.longitude} readOnly />
                <input aria-label="Timezone" placeholder="Timezone" value={form.timezone} readOnly />
              </div>
              <button disabled={!lookupReady || lookingUp || creating}>{creating ? "Creating…" : "Create"}</button>
              {message && <p className="muted">{message}</p>}
            </div>
            {mapUrl && (
              <div className="map-preview region-map-preview">
                <iframe
                  title="Region map preview"
                  src={mapUrl}
                  loading="lazy"
                  referrerPolicy="no-referrer-when-downgrade"
                />
              </div>
            )}
          </div>
        </form>
      </Card>
      <Card title="Regions">
        {toggleError && <div className="alert alert-error" role="alert">{toggleError}</div>}
        <Table
          columns={["Name", "Timezone", "Status", "Active Model", "Action"]}
          rows={regions.map((region) => [
            region.name,
            region.timezone,
            <StatusBadge value={region.is_active ? "active" : "inactive"} />,
            activeModelLabel(region),
            <div className="row-actions">
              <label className="switch-control" title={region.is_active ? "Disable region" : "Enable region"}>
                <input
                  type="checkbox"
                  checked={region.is_active}
                  onChange={() => toggleRegion(region)}
                />
                <span />
              </label>
              <button className="icon-button danger-icon" title="Delete region" disabled={Boolean(deletingRegionId)} aria-busy={deletingRegionId === region.id} onClick={() => setRegionToDelete(region)}>
                <Icon name="trash" />
              </button>
            </div>,
          ])}
        />
      </Card>
      {regionToDelete && <CleanupDialog key={regionToDelete.id} kind="region" id={regionToDelete.id}
        userId={userId} subject={regionToDelete.subject || regionToDelete.name}
        description="The region and its datasets, models, training history, predictions, drift history, SHAP reports and stored files will be permanently deleted."
        onBusyChange={(busy) => setDeletingRegionId(busy ? regionToDelete.id : null)}
        onDeleted={async () => { setMessage("Region and its data deleted."); await refresh(); }}
        onClose={() => setRegionToDelete(null)} />}
    </div>
  );
}

function DatasetManager({ selectedRegion, datasets, datasetsLoading = false, refreshDatasets, refreshModels, refreshRegions }) {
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

function TrainModelModal({
  dataset,
  trainForm,
  initialSelectedModels = defaultTrainingModels,
  title = "Select models",
  eyebrow = "Training",
  submitVerb = "Train",
  allowLocal = true,
  checkWindow = false,
  onClose,
  onSubmit,
}) {
  const [selectedModels, setSelectedModels] = useState(initialSelectedModels);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [capabilities, setCapabilities] = useState(null);
  const [backend, setBackend] = useState("kaggle");
  const submitLock = useRef(false);
  const [requestId] = useState(() => crypto.randomUUID());
  const cloudAvailable = capabilities?.cloud_training;
  const backendAvailable = backend === "local" ? localTrainingUsable(capabilities) : capabilities?.cloud_training === true;
  // A retrain keeps the window the system chose; a manual run follows the 60/30-day rules.
  const windowProblem = checkWindow ? trainingWindowProblem(trainForm, dataset) : "";

  useEffect(() => {
    const controller = new AbortController();
    api.trainingCapabilities({ signal: controller.signal })
      .then((result) => { if (!controller.signal.aborted) setCapabilities(result); })
      .catch(() => { if (!controller.signal.aborted) setCapabilities({ cloud_training: false, local_training: false,
        local_unavailable_reason: "Training availability could not be checked. Close and reopen this window to try again." }); });
    return () => controller.abort();
  }, []);

  function toggleModel(modelId) {
    setSelectedModels((current) => (
      current.includes(modelId)
        ? current.filter((item) => item !== modelId)
        : [...current, modelId]
    ));
  }

  async function submit(event) {
    event.preventDefault();
    if (submitLock.current) return;
    setError("");
    if (!selectedModels.length) {
      setError("Select at least one model.");
      return;
    }
    if (windowProblem) {
      setError(windowProblem);
      return;
    }
    if (!backendAvailable) {
      setError(`${backend === "local" ? "Local" : "Kaggle"} training is not available. Please try again later or contact an administrator.`);
      return;
    }
    setSubmitting(true);
    submitLock.current = true;
    try {
      await onSubmit(dataset, selectedModels, {
        ...trainForm,
        training_backend: allowLocal ? backend : "kaggle",
        request_id: requestId,
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
      submitLock.current = false;
    }
  }

  return (
    <div className="modal-backdrop" role="presentation" onClick={submitting ? undefined : onClose}>
      <form className="modal-card train-modal-card" onSubmit={submit} onClick={(event) => event.stopPropagation()}>
        <div className="modal-header">
          <div>
            <p className="eyebrow">{eyebrow}</p>
            <h2>{title}</h2>
          </div>
          <div className="training-header-actions">
            {allowLocal ? <fieldset className="training-backend-picker" aria-label="Training location" disabled={submitting}>
              <label className={backend === "kaggle" ? "is-selected" : ""}>
                <input type="radio" name="training-backend" value="kaggle" checked={backend === "kaggle"}
                  disabled={capabilities !== null && cloudAvailable !== true} onChange={() => setBackend("kaggle")} />
                Cloud · Kaggle
              </label>
              <label className={backend === "local" ? "is-selected" : ""} title={capabilities?.local_unavailable_reason || "Training on your RKE2 cluster"}>
                <input type="radio" name="training-backend" value="local" checked={backend === "local"}
                  disabled={!localTrainingUsable(capabilities)} onChange={() => setBackend("local")} />
                Local · RKE2
              </label>
            </fieldset> : <span className="training-backend-fixed">Kaggle · Retraining</span>}
            <button className="secondary" type="button" disabled={submitting} onClick={onClose}>Close</button>
          </div>
        </div>

        <p className={`training-location-note ${capabilities && !backendAvailable ? "is-unavailable" : ""}`} role="status">
          {capabilities === null ? "Checking training availability…"
              : !backendAvailable ? `${backend === "local" ? "Local" : "Kaggle"} training is unavailable. Please try again later or contact an administrator.`
              : backend === "local" ? "Models will train on your RKE2 cluster, one job per model. Jobs wait when resources are busy."
                : "Models will train on Kaggle. Your system receives the results."}
          {allowLocal && capabilities && !localTrainingUsable(capabilities) && capabilities.local_unavailable_reason
            && <span className="training-location-reason"> {capabilities.local_unavailable_reason}</span>}
        </p>

        <div className="train-modal-dataset">
          <strong>{dataset.original_filename}</strong>
          <span>Training window: {trainForm.train_start_date || "-"} - {trainForm.train_end_date || "-"}</span>
          {windowProblem && <span className="train-window-problem" role="alert">{windowProblem} Change the dates in Training configuration.</span>}
        </div>

        <div className="model-picker">
          {trainingModelOptions.map((option) => (
            <label className="model-option" key={option.id}>
              <input
                type="checkbox"
                checked={selectedModels.includes(option.id)}
                disabled={submitting}
                onChange={() => toggleModel(option.id)}
              />
              <span>
                <strong>{option.label}</strong>
                <small>{option.group}</small>
              </span>
            </label>
          ))}
        </div>

        <div className="fairness-panel">
          <div>
            <span>CV folds</span>
            <strong>{trainForm.cv_splits}</strong>
          </div>
          <div>
            <span>Final test</span>
            <strong>{Number(trainForm.final_test_ratio || 0.15) * 100}%</strong>
          </div>
          <div>
            <span>Training location</span>
            <strong>{backend === "local" ? "Local · RKE2 CPU" : "Cloud · Kaggle"}</strong>
          </div>
          {backend !== "local" && <div>
            <span>LSTM/GRU hardware</span>
            <strong>{trainForm.neural_accelerator === "gpu" && !GPU_TRAINING_LOCKED ? "Kaggle GPU" : "Kaggle CPU"}</strong>
          </div>}
        </div>

        <p className="muted">
          Selection uses the same train window, expanding-window CV folds, and CV mean MAE for every selected model. Final Test is reported only.
        </p>

        {error && <div className="alert alert-error">{error}</div>}
        <button disabled={submitting || !selectedModels.length || !backendAvailable || Boolean(windowProblem)}>
          {submitting ? "Triggering..." : `${submitVerb} ${selectedModels.length} model${selectedModels.length > 1 ? "s" : ""} on ${backend === "local" ? "Local" : "Kaggle"}`}
        </button>
      </form>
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

function modelComparisonRows(model) {
  const rows = model.model_comparison || model.training_configuration?.model_comparison || [];
  return rows.length
    ? rows
    : [{
      model_name: model.variant,
      validation_MAE: model.cv_mean_mae,
      validation_MAE_std: model.cv_std_mae,
      test_MAE: model.final_test_mae,
      inference_supported: true,
    }];
}

function metricText(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(2) : "-";
}

function modelDisplayName(value) {
  const normalized = String(value || "").toLowerCase();
  const labels = {
    random_forest_lag: "Random Forest",
    random_forest: "Random Forest",
    randomforest: "Random Forest",
    xgboost_lag: "XGBoost",
    xgboost: "XGBoost",
    lightgbm_lag: "LightGBM",
    lightgbm: "LightGBM",
    lstm: "LSTM",
    gru: "GRU",
  };
  if (labels[normalized]) return labels[normalized];
  return String(value || "-").replace(/_lag$/i, "").replace(/_/g, " ");
}

function selectedModelSummary(configuration) {
  const selected = configuration?.selected_models || configuration?.selected_from_candidates || [];
  return selected.length ? selected.map(modelDisplayName).join(", ") : "-";
}

function comparisonRole(item, parentModel) {
  if (item.selected || item.model_name === parentModel.variant) return "Selected";
  if (item.inference_supported === false || item.benchmark_only) return "Benchmark";
  return "Candidate";
}

function isDriftRetrainedModel(model) {
  return model.training_configuration?.trigger_source === "feature_drift";
}

function ModelManager({ selectedRegion, models, modelsLoading = false, refreshModels, refreshRegions, userId }) {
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
      decision = activationDecision(await api.compareModel(model.id));
    } catch (err) {
      decision = activationDecision(null, err);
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
    <Card title="Model Versions">
      {actionError && <div className="alert alert-error" role="alert">{actionError}</div>}
      {actionNote && <div className="alert alert-success" role="status">{actionNote}</div>}
      {models.length ? (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Version</th>
                <th>Variant</th>
                <th>CV MAE</th>
                <th>Test MAE</th>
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
                      <td>{metricText(model.cv_mean_mae)}</td>
                      <td>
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
                            onClick={() => setExpandedModelId(expanded ? "" : model.id)}
                          >
                            {expanded ? "Hide" : "Details"}
                          </button>
                          <button disabled={Boolean(deletingModelId) || Boolean(checkingModelId) || model.id === selectedRegion?.active_model_version_id} onClick={() => activate(model)}>
                            {checkingModelId === model.id ? "Comparing…" : "Activate"}
                          </button>
                          <button className="danger" disabled={Boolean(deletingModelId)} onClick={() => setModelToDelete(model)}>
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
                            <table className="nested-table">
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
                            </table>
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
        <p className="muted">{modelsLoading ? "Loading models…" : "No data yet."}</p>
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

function PredictionPage({ selectedRegion }) {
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

function DriftMonitor({ selectedRegion, refreshModels = async () => {}, refreshRegions = async () => {} }) {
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

function UserManager() {
  const [users, setUsers] = useState([]);
  const [message, setMessage] = useState("");

  async function refresh() {
    const data = await api.users();
    setUsers(data.items || []);
  }

  useEffect(() => {
    refresh().catch((err) => setMessage(err.message));
  }, []);

  async function update(user, patch) {
    setMessage("");
    try {
      await api.updateUser(user.id, patch);
    } catch (err) {
      setMessage(`Could not update ${user.email}: ${err.message}`);
      return;
    }
    try {
      await refresh();
    } catch (err) {
      setMessage(`The change was saved, but the user list could not be refreshed: ${err.message}`);
    }
  }

  return (
    <Card title="User Management">
      {message && <div className="error">{message}</div>}
      <Table
        columns={["Email", "Role", "Active", "Last Login", "Actions"]}
        rows={users.map((user) => [
          user.email,
          <StatusBadge value={user.role} />,
          user.is_active ? "yes" : "no",
          formatDate(user.last_login_at),
          <div className="row-actions">
            <button onClick={() => update(user, { role: user.role === "admin" ? "user" : "admin" })}>Toggle role</button>
            <button onClick={() => update(user, { is_active: !user.is_active })}>{user.is_active ? "Disable" : "Enable"}</button>
          </div>,
        ])}
      />
    </Card>
  );
}

function Table({ columns, rows, emptyText = "No data yet." }) {
  if (!rows.length) return <p className="muted">{emptyText}</p>;
  return (
    <div className="table-wrap">
      <table>
        <thead><tr>{columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>{row.map((cell, cellIndex) => <td key={cellIndex}>{cell}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Icon({ name }) {
  const common = {
    width: 24,
    height: 24,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 2,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": "true",
  };
  const paths = {
    dashboard: (
      <>
        <rect x="3" y="3" width="7" height="7" rx="1" />
        <rect x="14" y="3" width="7" height="7" rx="1" />
        <rect x="3" y="14" width="7" height="7" rx="1" />
        <rect x="14" y="14" width="7" height="7" rx="1" />
      </>
    ),
    predict: (
      <>
        <path d="M4 19V5" />
        <path d="M4 19h16" />
        <path d="m7 15 3-3 3 2 5-7" />
      </>
    ),
    regions: (
      <>
        <path d="M12 21s7-5.1 7-11a7 7 0 1 0-14 0c0 5.9 7 11 7 11Z" />
        <circle cx="12" cy="10" r="2" />
      </>
    ),
    datasets: (
      <>
        <path d="M14 2H7a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7Z" />
        <path d="M14 2v5h5" />
        <path d="M9 13h6" />
        <path d="M9 17h6" />
      </>
    ),
    models: (
      <>
        <path d="M12 3v18" />
        <path d="M5 8h14" />
        <path d="M5 16h14" />
        <circle cx="5" cy="8" r="2" />
        <circle cx="19" cy="16" r="2" />
      </>
    ),
    training: (
      <>
        <rect x="3" y="3" width="18" height="14" rx="2" />
        <path d="M8 21h8M12 17v4" />
        <path d="m6 10 3-3 3 5 3-4h3" />
      </>
    ),
    quality: (
      <>
        <path d="M4 4v16h16" />
        <path d="m7 14 4-5 4 3 5-6" />
        <path d="m7 17 4-3 4 2 5-5" strokeDasharray="2 2" />
      </>
    ),
    drift: (
      <>
        <path d="M4 19V5" />
        <path d="M4 19h16" />
        <path d="M7 15c2.5-6 4.5-6 7 0s4.5 6 7 0" />
        <path d="M8 8h.01" />
        <path d="M16 8h.01" />
      </>
    ),
    "drift-retrain": (
      <>
        <path d="M20 7v5h-5" />
        <path d="M20 12a8 8 0 1 1-2.34-5.66" />
        <path d="M12 8v4l3 2" />
      </>
    ),
    users: (
      <>
        <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2" />
        <circle cx="9" cy="7" r="4" />
        <path d="M22 21v-2a4 4 0 0 0-3-3.87" />
        <path d="M16 3.13a4 4 0 0 1 0 7.75" />
      </>
    ),
    user: (
      <>
        <path d="M20 21a8 8 0 0 0-16 0" />
        <circle cx="12" cy="8" r="4" />
      </>
    ),
    logout: (
      <>
        <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
        <path d="m16 17 5-5-5-5" />
        <path d="M21 12H9" />
      </>
    ),
    importance: <><path d="M4 4v16h17" /><path d="M8 8h12M8 12h8M8 16h4" /></>,
    chevron: <path d="m15 18-6-6 6-6" />,
    lock: (
      <>
        <rect x="4" y="11" width="16" height="10" rx="2" />
        <path d="M8 11V7a4 4 0 0 1 8 0v4" />
      </>
    ),
    trash: (
      <>
        <path d="M3 6h18" />
        <path d="M8 6V4h8v2" />
        <path d="M19 6l-1 14H6L5 6" />
        <path d="M10 11v5" />
        <path d="M14 11v5" />
      </>
    ),
  };
  return <svg {...common}>{paths[name]}</svg>;
}

function Sidebar({
  user,
  page,
  pages: visiblePages,
  collapsed,
  onToggle,
  onNavigate,
  onLogout,
  onProfile,
}) {
  return (
    <aside className={`sidebar ${collapsed ? "sidebar-collapsed" : ""}`}>
      <div className="sidebar-header">
        {!collapsed && <h1>Traffic Panel</h1>}
        <button className="sidebar-toggle" type="button" onClick={onToggle} aria-label="Toggle sidebar">
          <Icon name="chevron" />
        </button>
      </div>

      <button className={`profile-card ${page === "profile" ? "active" : ""}`} type="button" onClick={onProfile}>
        <span className="profile-avatar"><Icon name="user" /></span>
        {!collapsed && (
          <span className="profile-text">
            <strong>{user.display_name || user.email.split("@")[0]}</strong>
            <small>{user.email}</small>
          </span>
        )}
      </button>

      <nav className="sidebar-nav" aria-label="Main navigation">
        {visiblePages.map(([id, label]) => (
          <button className={page === id ? "active" : ""} key={id} onClick={() => onNavigate(id)} title={label}
            aria-label={label} aria-current={page === id ? "page" : undefined}>
            <Icon name={id} />
            {!collapsed && <span>{label}</span>}
          </button>
        ))}
      </nav>

      <div className="sidebar-footer">
        <button className="logout-button" type="button" onClick={onLogout} title="Logout">
          <Icon name="logout" />
          {!collapsed && <span>Logout</span>}
        </button>
      </div>
    </aside>
  );
}

function ProfilePage({ user, onChangePassword, onProfileUpdated }) {
  const [displayName, setDisplayName] = useState(user.display_name || "");
  const [message, setMessage] = useState("");
  const [messageType, setMessageType] = useState("info");
  const [saving, setSaving] = useState(false);

  async function saveProfile(event) {
    event.preventDefault();
    setMessage("");
    setSaving(true);
    try {
      const updated = await api.updateMe({ display_name: displayName });
      onProfileUpdated(updated);
      setMessageType("success");
      setMessage("Profile updated.");
    } catch (err) {
      setMessageType("error");
      setMessage(err.message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="profile-layout">
      <Card title="User Profile">
        <div className="profile-page">
          <div className="profile-hero">
            <span className="profile-page-avatar"><Icon name="user" /></span>
            <div>
              <h3>{user.display_name || user.email.split("@")[0]}</h3>
              <p className="muted">{user.email}</p>
            </div>
          </div>
          <form className="profile-form" onSubmit={saveProfile}>
            <label>
              Display name
              <input value={displayName} onChange={(event) => setDisplayName(event.target.value)} placeholder="Your name" />
            </label>
            <button disabled={saving}>{saving ? "Saving..." : "Save profile"}</button>
          </form>
          {message && <div className={`alert alert-${messageType}`}>{message}</div>}
          <div className="profile-details">
            <div>
              <span>Role</span>
              <strong>{user.role}</strong>
            </div>
            <div>
              <span>Status</span>
              <strong>{user.is_active ? "Active" : "Inactive"}</strong>
            </div>
            <div>
              <span>Last login</span>
              <strong>{formatDate(user.last_login_at)}</strong>
            </div>
            <div>
              <span>Created</span>
              <strong>{formatDate(user.created_at)}</strong>
            </div>
          </div>
          <button onClick={onChangePassword}>Change password</button>
        </div>
      </Card>
    </div>
  );
}

function ChangePasswordModal({ onClose }) {
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [message, setMessage] = useState("");
  const [messageType, setMessageType] = useState("info");
  const [loading, setLoading] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setMessage("");
    if (newPassword !== confirmPassword) {
      setMessageType("error");
      setMessage("New passwords do not match.");
      return;
    }
    setLoading(true);
    try {
      await api.changePassword({
        current_password: currentPassword,
        new_password: newPassword,
      });
      setMessageType("success");
      setMessage("Password updated.");
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
    } catch (err) {
      setMessageType("error");
      setMessage(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <form className="modal-card" onSubmit={submit} onClick={(event) => event.stopPropagation()}>
        <div className="modal-header">
          <div>
            <p className="eyebrow">Profile</p>
            <h2>Change password</h2>
          </div>
          <button className="secondary" type="button" onClick={onClose}>Close</button>
        </div>
        <label>
          Current password
          <input type="password" value={currentPassword} onChange={(event) => setCurrentPassword(event.target.value)} />
        </label>
        <label>
          New password
          <input type="password" value={newPassword} onChange={(event) => setNewPassword(event.target.value)} />
        </label>
        <label>
          Confirm new password
          <input type="password" value={confirmPassword} onChange={(event) => setConfirmPassword(event.target.value)} />
        </label>
        {message && <div className={`alert alert-${messageType}`}>{message}</div>}
        <button disabled={loading || !currentPassword || !newPassword || !confirmPassword}>
          {loading ? "Updating..." : "Update password"}
        </button>
      </form>
    </div>
  );
}

function App() {
  const [user, setUser] = useState(null);
  const [page, setPage] = useState("dashboard");
  const [regions, setRegions] = useState([]);
  const [selectedRegionId, setSelectedRegionId] = useState("");
  // Rows are stored together with the region they were loaded for, so a slow
  // response from the previous region can never appear under the new one.
  const [datasetScope, setDatasetScope] = useState({ regionId: "", items: [] });
  const [modelScope, setModelScope] = useState({ regionId: "", items: [] });
  const [error, setError] = useState("");
  const [regionsError, setRegionsError] = useState("");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [showPasswordModal, setShowPasswordModal] = useState(false);

  const selectedRegion = useMemo(
    () => regions.find((region) => region.id === selectedRegionId) || regions[0],
    [regions, selectedRegionId],
  );
  const datasets = scopedItems(datasetScope, selectedRegion?.id);
  const models = scopedItems(modelScope, selectedRegion?.id);
  const isAdmin = user?.role === "admin";
  const datasetsLoading = isAdmin && Boolean(selectedRegion) && !isScopeLoaded(datasetScope, selectedRegion.id);
  const modelsLoading = isAdmin && Boolean(selectedRegion) && !isScopeLoaded(modelScope, selectedRegion.id);
  // Async callbacks may run after a re-render; the refs always hold the latest choice.
  const selectedRegionIdRef = useRef("");
  const userRef = useRef(null);
  selectedRegionIdRef.current = selectedRegion?.id || "";
  userRef.current = user;
  const datasetGate = useRef(createRequestGate());
  const modelGate = useRef(createRequestGate());

  async function loadMe() {
    const current = await api.me();
    setPage(rememberedPage(current));
    setUser(current);
    return current;
  }

  async function refreshRegions(currentUser = user) {
    const data = currentUser?.role === "admin" ? await api.adminRegions() : await api.publicRegions();
    const items = data.items || [];
    setRegions(items);
    if (!items.length) {
      setSelectedRegionId("");
      datasetGate.current.invalidate();
      modelGate.current.invalidate();
      setDatasetScope({ regionId: "", items: [] });
      setModelScope({ regionId: "", items: [] });
      return;
    }
    const savedRegionId = rememberedRegion(currentUser.id);
    setSelectedRegionId((currentId) => (
      items.find((region) => region.id === savedRegionId)?.id
        || (currentUser.id === user?.id && items.find((region) => region.id === currentId)?.id)
        || items[0].id
    ));
  }

  function selectRegion(regionId) {
    setSelectedRegionId(regionId);
    try { localStorage.setItem(`traffic_region_${user.id}`, regionId); }
    catch { /* Region selection still works when browser storage is unavailable. */ }
  }

  function navigate(nextPage) {
    setPage(rememberPage(user, nextPage));
  }

  // Always loads the region that is selected *now*, even when called from a
  // handler created before the admin switched regions.
  async function refreshDatasets() {
    const regionId = selectedRegionIdRef.current;
    const token = datasetGate.current.begin();
    if (!regionId || userRef.current?.role !== "admin") {
      setDatasetScope({ regionId, items: [] });
      return;
    }
    const data = await api.datasets(regionId);
    if (datasetGate.current.isCurrent(token) && selectedRegionIdRef.current === regionId) {
      setDatasetScope({ regionId, items: itemsForRegion(data.items, regionId) });
    }
  }

  async function refreshModels() {
    const regionId = selectedRegionIdRef.current;
    const token = modelGate.current.begin();
    if (!regionId || userRef.current?.role !== "admin") {
      setModelScope({ regionId, items: [] });
      return;
    }
    const data = await api.modelVersions(regionId);
    if (modelGate.current.isCurrent(token) && selectedRegionIdRef.current === regionId) {
      setModelScope({ regionId, items: itemsForRegion(data.items, regionId) });
    }
  }

  // Only an authentication failure ends the session. A temporary problem while
  // loading the region list keeps the user signed in and offers a retry.
  async function loadRegions(current) {
    setRegionsError("");
    try {
      await refreshRegions(current);
    } catch (err) {
      setRegionsError(err.message || "The region list could not be loaded.");
    }
  }

  async function bootstrap() {
    setError("");
    setRegionsError("");
    let current;
    try {
      current = await loadMe();
    } catch (err) {
      const expired = err instanceof ApiError && (err.status === 401 || err.status === 403);
      if (expired) setStoredToken("");
      setUser(null);
      setError(expired ? err.message : `Could not sign you in right now: ${err.message}`);
      return;
    }
    await loadRegions(current);
  }

  useEffect(() => {
    if (getStoredToken()) bootstrap();
  }, []);

  useEffect(() => {
    if (user && selectedRegion) {
      const regionId = selectedRegion.id;
      // A failed load shows an empty list for this region only if it is still selected.
      refreshDatasets().catch(() => {
        if (selectedRegionIdRef.current === regionId) setDatasetScope({ regionId, items: [] });
      });
      refreshModels().catch(() => {
        if (selectedRegionIdRef.current === regionId) setModelScope({ regionId, items: [] });
      });
    }
  }, [user?.id, selectedRegion?.id]);

  if (!user) return <AuthPage onLogin={bootstrap} initialError={error} />;

  const visiblePages = pages.filter(([id]) => user.role === "admin" || ["dashboard", "predict"].includes(id));

  return (
    <div className={`app-shell ${sidebarCollapsed ? "app-shell-collapsed" : ""}`}>
      <Sidebar
        user={user}
        page={page}
        pages={visiblePages}
        collapsed={sidebarCollapsed}
        onToggle={() => setSidebarCollapsed((value) => !value)}
        onNavigate={navigate}
        onProfile={() => navigate("profile")}
        onLogout={() => {
          setStoredToken("");
          datasetGate.current.invalidate();
          modelGate.current.invalidate();
          setDatasetScope({ regionId: "", items: [] });
          setModelScope({ regionId: "", items: [] });
          setUser(null);
          setPage("dashboard");
        }}
      />
      <main>
        <header className="topbar">
          <div>
            <h1>{page === "profile" ? "Profile" : pages.find(([id]) => id === page)?.[1]}</h1>
          </div>
          {page !== "profile" && (
            <RegionDropdown
              regions={regions}
              selectedRegion={selectedRegion}
              onChange={selectRegion}
            />
          )}
        </header>
        {regionsError && (
          <div className="alert alert-error" role="alert">
            Could not load the region list: {regionsError}{" "}
            <button type="button" className="secondary compact-button" onClick={() => loadRegions(user)}>Retry</button>
          </div>
        )}
        <section className="page-panel" hidden={page !== "dashboard"}>
          <Dashboard regions={regions} selectedRegion={selectedRegion} datasets={datasets} models={models} user={user} />
        </section>
        <section className="page-panel" hidden={page !== "predict"}>
          <PredictionPage selectedRegion={selectedRegion} />
        </section>
        {user.role === "admin" && (
          <>
            <section className="page-panel" hidden={page !== "regions"}>
              <RegionManager
                userId={user.id}
                regions={regions}
                selectedRegion={selectedRegion}
                refresh={() => refreshRegions(user)}
              />
            </section>
            <section className="page-panel" hidden={page !== "datasets"}>
              <DatasetManager
                selectedRegion={selectedRegion}
                datasets={datasets}
                datasetsLoading={datasetsLoading}
                refreshDatasets={refreshDatasets}
                refreshModels={refreshModels}
                refreshRegions={() => refreshRegions(user)}
              />
            </section>
            <section className="page-panel" hidden={page !== "models"}>
              <ModelManager userId={user.id} selectedRegion={selectedRegion} models={models} modelsLoading={modelsLoading} refreshModels={refreshModels} refreshRegions={() => refreshRegions(user)} />
            </section>
            <section className="page-panel" hidden={page !== "quality"}>
              <ModelQualityPanel region={selectedRegion} enabled={page === "quality"} />
            </section>
            <section className="page-panel" hidden={page !== "importance"}>
              <FeatureImportancePanel region={selectedRegion} enabled={page === "importance"} />
            </section>
            <section className="page-panel" hidden={page !== "training"}>
              <TrainingMonitor region={selectedRegion} enabled={page === "training"} />
            </section>
            <section className="page-panel" hidden={page !== "drift"}>
              <DriftMonitor
                key={selectedRegion?.id || "no-region"}
                selectedRegion={selectedRegion}
                refreshModels={refreshModels}
                refreshRegions={() => refreshRegions(user)}
              />
            </section>
            <section className="page-panel" hidden={page !== "users"}>
              <UserManager />
            </section>
          </>
        )}
        <section className="page-panel" hidden={page !== "profile"}>
          <ProfilePage
            user={user}
            onProfileUpdated={setUser}
            onChangePassword={() => setShowPasswordModal(true)}
          />
        </section>
      </main>
      {showPasswordModal && <ChangePasswordModal onClose={() => setShowPasswordModal(false)} />}
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
