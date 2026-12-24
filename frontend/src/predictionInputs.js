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
// Dataset columns whose name does not read as words; the same words as on Feature Importance.
const COLUMNS = {
  air_pollution_index: "Air pollution", visibility_in_miles: "Visibility", rain_p_h: "Rainfall",
  snow_p_h: "Snowfall", clouds_all: "Cloud cover", feels_like_temperature: "Feels-like temperature",
};
const WEATHER = /^(.+)_(last|mean_24h)_before_day$/;

const plain = (name) => COLUMNS[name] || (name.charAt(0).toUpperCase() + name.slice(1)).replaceAll("_", " ");

function daysText(hours) {
  const days = hours / 24;
  if (days === 1) return "same hour the day before";
  return days % 7 ? `same hour ${days} days before` : `same hour ${days / 7} week${days === 7 ? "" : "s"} before`;
}

// "traffic_volume_lag_24h" -> "Traffic, same hour the day before" (before the day being forecast).
export function inputLabel(name, words = problemWords()) {
  if (CALENDAR[name]) return CALENDAR[name];
  const past = isPast(name, words) ? name.slice(words.column.length + 1) : "";
  const lag = /^lag_(\d+)h$/.exec(past);
  if (lag && Number(lag[1]) % 24 === 0) return `${words.Noun}, ${daysText(Number(lag[1]))}`;
  if (past === "same_hour_mean_7d") return `${words.Noun}, same hour, 7-day average`;
  const before = /^(\d+)h_before_day$/.exec(past);
  if (before) return `${words.Noun} at ${24 - Number(before[1])}:00 the day before`;
  if (past === "mean_24h_before_day") return `${words.Noun}, average of the day before`;
  if (past === "mean_168h_before_day") return `${words.Noun}, average of the 7 days before`;
  const weather = WEATHER.exec(name);
  // Not "the day before": later days still use the last weather recorded before the forecast.
  return weather ? `${plain(weather[1])}, last known day` : name;
}

const isPast = (name, words) => name.startsWith(`${words.column}_`);
const number = (value) => (typeof value === "number" ? value.toLocaleString("en", { maximumFractionDigits: 2 }) : String(value ?? "-"));

function valueText(name, snapshot) {
  const value = snapshot[name];
  if (name === "date_time") return wallTimeText(value);
  if (name === "day") return WEEKDAYS[value] || number(value);
  if (name === "is_weekend" || name === "is_holiday") return value ? "Yes" : "No";
  return number(value);
}

// One row per input; the last value and the mean of a weather column share one.
export function inputRows(snapshot, words = problemWords()) {
  const names = Object.keys(snapshot || {}).filter((name) => !HIDDEN.has(name));
  if (!snapshot?.forecast_origin) {
    return names.map((name) => ({ name, label: name, value: String(snapshot[name] ?? "-") }));
  }
  return names.flatMap((name) => {
    const weather = isPast(name, words) ? null : WEATHER.exec(name);
    if (!weather) {
      return [{ name, label: name === "date_time" ? "Forecast hour" : inputLabel(name, words), value: valueText(name, snapshot) }];
    }
    const mean = `${weather[1]}_mean_24h_before_day`;
    if (weather[2] !== "last") return `${weather[1]}_last_before_day` in snapshot ? [] : [{ name, label: inputLabel(name, words), value: `average ${number(snapshot[name])}` }];
    const text = `${number(snapshot[name])} at the end`;
    return [{ name: mean in snapshot ? `${name}, ${mean}` : name, label: inputLabel(name, words),
      value: mean in snapshot ? `${text}, ${number(snapshot[mean])} on average` : text }];
  });
}

// Says from when the forecast looks at the data; null for models that do not work this way.
export function madeAtText(snapshot) {
  if (!snapshot?.forecast_origin) return null;
  const days = Number(snapshot.days_ahead) || 0;
  const text = `Forecast made at ${wallTimeText(snapshot.forecast_origin)} with the data recorded before it.`;
  if (!days) return text;
  if (days === 1) return `${text} The day in between is forecast too: it has not happened yet.`;
  if (days < 7) return `${text} The ${days} days in between are forecast too: they have not happened yet.`;
  return `${text} The ${days} days in between have not happened yet, so past values come from the first week's forecast.`;
}

// The hours the page may ask for. Servers before 24/12/2026 do not send forecast_end_at.
export function forecastBounds(window) {
  return { min: wallValue(window?.production_start_at), max: wallValue(window?.forecast_end_at || window?.production_end_at) };
}
