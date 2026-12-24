// Text of the Prediction page: the inputs a forecast used and when it was made (24/12/2026).
//
// Day-ahead models send the inputs they computed (src/day_ahead_features.py), named after
// the dataset columns: traffic_volume_lag_24h, temperature_last_before_day... Older models
// send the dataset row of the forecast hour. Both keep unknown names readable as they are.
import { problemWords } from "./problemText.js";
import { wallTimeText, wallValue } from "./lib/time.js";

const HIDDEN = new Set(["model_features", "feature_source", "production_window", "forecast_origin", "days_ahead"]);
const WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const CALENDAR = { hour: "Hour", day: "Weekday", month: "Month", is_weekend: "Weekend", is_holiday: "Holiday" };

const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const plain = (name) => capital(name.replaceAll("_", " "));

function daysText(hours) {
  const days = hours / 24;
  if (days === 1) return "same hour the day before";
  return days % 7 ? `same hour ${days} days before` : `same hour ${days / 7} week${days === 7 ? "" : "s"} before`;
}

// "traffic_volume_lag_24h" -> "Traffic, same hour the day before" (before the day being forecast).
export function inputLabel(name, words = problemWords()) {
  if (CALENDAR[name]) return CALENDAR[name];
  const past = name.startsWith(`${words.column}_`) ? name.slice(words.column.length + 1) : "";
  const lag = /^lag_(\d+)h$/.exec(past);
  if (lag && Number(lag[1]) % 24 === 0) return `${words.Noun}, ${daysText(Number(lag[1]))}`;
  if (past === "same_hour_mean_7d") return `${words.Noun}, same hour, 7-day average`;
  const before = /^(\d+)h_before_day$/.exec(past);
  if (before) return `${words.Noun} at ${24 - Number(before[1])}:00 the day before`;
  if (past === "mean_24h_before_day") return `${words.Noun}, average of the day before`;
  if (past === "mean_168h_before_day") return `${words.Noun}, average of the 7 days before`;
  const weather = /^(.+)_(last|mean_24h)_before_day$/.exec(name);
  if (weather) return `${plain(weather[1])}, ${weather[2] === "last" ? "last value the day before" : "average of the day before"}`;
  return name;
}

function valueText(name, value, dayAhead) {
  if (value === null || value === undefined) return "-";
  if (!dayAhead || typeof value !== "number") return name === "date_time" && dayAhead ? wallTimeText(value) : String(value);
  if (name === "day") return WEEKDAYS[value] || String(value);
  if (name === "is_weekend" || name === "is_holiday") return value ? "Yes" : "No";
  return value.toLocaleString("en", { maximumFractionDigits: 2 });
}

export function inputRows(snapshot, words = problemWords()) {
  const dayAhead = Boolean(snapshot?.forecast_origin);
  return Object.entries(snapshot || {})
    .filter(([name]) => !HIDDEN.has(name))
    .map(([name, value]) => ({
      name,
      label: dayAhead ? (name === "date_time" ? "Forecast hour" : inputLabel(name, words)) : name,
      value: valueText(name, value, dayAhead),
    }));
}

// Says from when the forecast looks at the data; null for models that do not work this way.
export function madeAtText(snapshot) {
  if (!snapshot?.forecast_origin) return null;
  const days = Number(snapshot.days_ahead) || 0;
  const text = `Forecast made at ${wallTimeText(snapshot.forecast_origin)} with the data recorded before it.`;
  if (!days) return text;
  return `${text} ${days === 1 ? "The day in between is forecast too: it has" : `The ${days} days in between are forecast too: they have`} `
    + "not happened yet.";
}

// The hours the page may ask for. Servers before 24/12/2026 do not send forecast_end_at.
export function forecastBounds(window) {
  return { min: wallValue(window?.production_start_at), max: wallValue(window?.forecast_end_at || window?.production_end_at) };
}
