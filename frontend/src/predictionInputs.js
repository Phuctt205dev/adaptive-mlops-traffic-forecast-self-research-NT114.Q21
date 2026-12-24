// Text of the Prediction page: the inputs a forecast used and when it was made (24/12/2026).
//
// Day-ahead models send the inputs they computed (src/day_ahead_features.py): the calendar and
// past values named after the target column, such as traffic_volume_lag_24h. Older models send
// the dataset row of the forecast hour. Both keep unknown names readable as they are.
import { problemWords } from "./problemText.js";
import { wallTimeText, wallValue } from "./lib/time.js";

const HIDDEN = new Set(["model_features", "feature_source", "production_window", "forecast_origin", "days_ahead"]);
const WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const CALENDAR = { hour: "Hour", day: "Weekday", month: "Month", is_weekend: "Weekend", is_holiday: "Holiday" };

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
  return name;
}

const number = (value) => (typeof value === "number" ? value.toLocaleString("en", { maximumFractionDigits: 2 }) : String(value ?? "-"));

function valueText(name, snapshot) {
  const value = snapshot[name];
  if (name === "date_time") return wallTimeText(value);
  if (name === "day") return WEEKDAYS[value] || number(value);
  if (name === "is_weekend" || name === "is_holiday") return value ? "Yes" : "No";
  return number(value);
}

export function inputRows(snapshot, words = problemWords()) {
  const names = Object.keys(snapshot || {}).filter((name) => !HIDDEN.has(name));
  if (!snapshot?.forecast_origin) {
    return names.map((name) => ({ name, label: name, value: String(snapshot[name] ?? "-") }));
  }
  return names.map((name) => ({
    name, label: name === "date_time" ? "Forecast hour" : inputLabel(name, words), value: valueText(name, snapshot),
  }));
}

// Says from when the forecast looks at the data; null for models that do not work this way.
export function madeAtText(snapshot) {
  if (!snapshot?.forecast_origin) return null;
  const days = Number(snapshot.days_ahead) || 0;
  const text = `Forecast made at ${wallTimeText(snapshot.forecast_origin)} with the data recorded before it.`;
  if (!days) return text;
  if (days === 1) return `${text} The day in between is forecast too: it has not happened yet.`;
  if (days < 7) return `${text} The ${days} days in between are forecast too: they have not happened yet.`;
  return `${text} Past values are the same as for this weekday in the first week: the ${days} days in between have not happened yet.`;
}

// The hours the page may ask for. Servers before 24/12/2026 do not send forecast_end_at.
export function forecastBounds(window) {
  return { min: wallValue(window?.production_start_at), max: wallValue(window?.forecast_end_at || window?.production_end_at) };
}
