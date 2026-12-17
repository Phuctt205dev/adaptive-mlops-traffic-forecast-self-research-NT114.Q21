// Date and time helpers.

export function formatDate(value) {
  return value ? new Date(value).toLocaleString() : "-";
}

export function isoToDatetimeLocalValue(value) {
  if (!value) return "";
  return value.slice(0, 16);
}

export function localDatetimeToIsoWithOffset(value) {
  const date = new Date(value);
  const offsetMinutes = -date.getTimezoneOffset();
  const sign = offsetMinutes >= 0 ? "+" : "-";
  const absOffset = Math.abs(offsetMinutes);
  const pad = (number) => String(number).padStart(2, "0");
  const normalizedValue = value.length === 16 ? `${value}:00` : value;
  return `${normalizedValue}${sign}${pad(Math.floor(absOffset / 60))}:${pad(absOffset % 60)}`;
}

export function addDaysToIso(value, days) {
  const date = new Date(value);
  date.setDate(date.getDate() + days);
  return date;
}

export function clampDate(date, minValue, maxValue) {
  const min = new Date(minValue);
  const max = new Date(maxValue);
  if (date < min) return min;
  if (date > max) return max;
  return date;
}

export function toDatetimeLocalFromDate(date) {
  const pad = (value) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function toDateOnly(value) {
  if (!value) return "";
  const date = new Date(value);
  const pad = (number) => String(number).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

export function currentForecastStart(window) {
  if (!window?.production_start_at || !window?.production_end_at) return null;
  const now = new Date();
  now.setMinutes(0, 0, 0);
  return clampDate(now, window.production_start_at, window.production_end_at);
}

export function mapPreviewUrl(latitude, longitude) {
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
