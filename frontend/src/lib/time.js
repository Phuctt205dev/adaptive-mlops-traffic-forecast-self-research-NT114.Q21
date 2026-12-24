// Date and time helpers.
//
// Two kinds of time reach the browser:
// - Instants (created_at, last_login_at): real moments, shown in the viewer's clock (formatDate).
// - Dataset hours (production window, dataset start/end, drift windows, forecast_for): the
//   backend keeps them as the region's wall-clock hours (CSV date_time, no zone) and
//   serialises them as "2025-03-31T00:00:00" or with a "+00:00" it added when storing.
//   The text before the offset IS the region's wall time, so it is shown as written and
//   never converted to the viewer's zone. A value typed into a datetime-local input is
//   sent back with the region's own UTC offset (the backend drops the offset and keeps
//   the wall time, so the result is the same; the offset now is the honest one).
// "Now" is the current hour in the region's time zone, not the browser's.

const pad = (number) => String(number).padStart(2, "0");
const WALL = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/;

export function formatDate(value) {
  return value ? new Date(value).toLocaleString() : "-";
}

// "YYYY-MM-DDTHH:mm" from a backend dataset time, for <input type="datetime-local">.
export function wallValue(value) {
  if (!value) return "";
  const match = WALL.exec(String(value));
  return match ? match[0] : "";
}

// Kept for existing callers: the wall-time part of a backend value.
export const isoToDatetimeLocalValue = wallValue;

function wallToUtcMs(wall) {
  const match = WALL.exec(wall || "");
  if (!match) return NaN;
  const [, year, month, day, hour, minute] = match.map(Number);
  return Date.UTC(year, month - 1, day, hour, minute);
}

function utcMsToWall(ms) {
  const date = new Date(ms);
  return `${date.getUTCFullYear()}-${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())}T${pad(date.getUTCHours())}:${pad(date.getUTCMinutes())}`;
}

// A dataset hour as readable text, exactly as the region's clock showed it.
export function wallTimeText(value, locale) {
  const ms = wallToUtcMs(wallValue(value));
  return Number.isNaN(ms) ? "-" : new Date(ms).toLocaleString(locale, { timeZone: "UTC" });
}

export function safeTimeZone(timeZone) {
  if (!timeZone) return undefined;
  try {
    new Intl.DateTimeFormat("en-US", { timeZone });
    return timeZone;
  } catch {
    return undefined;
  }
}

const formatters = new Map();
function zoneFormatter(timeZone) {
  const key = timeZone || "";
  if (!formatters.has(key)) {
    formatters.set(key, new Intl.DateTimeFormat("en-US", {
      timeZone, hourCycle: "h23", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit",
    }));
  }
  return formatters.get(key);
}

// The wall clock of an instant in a time zone (browser zone when timeZone is unknown).
export function zoneWallValue(ms, timeZone) {
  const parts = Object.fromEntries(zoneFormatter(safeTimeZone(timeZone)).formatToParts(new Date(ms))
    .filter((part) => part.type !== "literal").map((part) => [part.type, part.value]));
  return `${parts.year}-${parts.month}-${parts.day}T${parts.hour === "24" ? "00" : parts.hour}:${parts.minute}`;
}

export function zoneNowValue(timeZone, now = Date.now()) {
  return zoneWallValue(now, timeZone);
}

// Minutes east of UTC that the zone uses at this wall time.
export function zoneOffsetMinutes(timeZone, wall) {
  const local = wallToUtcMs(wall);
  if (Number.isNaN(local)) return 0;
  const offsetAt = (ms) => (wallToUtcMs(zoneWallValue(ms, timeZone)) - Math.floor(ms / 60000) * 60000) / 60000;
  const first = offsetAt(local);
  return offsetAt(local - first * 60000);
}

function offsetText(minutes) {
  const sign = minutes >= 0 ? "+" : "-";
  const abs = Math.abs(minutes);
  return `${sign}${pad(Math.floor(abs / 60))}:${pad(abs % 60)}`;
}

// "2026-12-17T09:00" in Asia/Ho_Chi_Minh -> "2026-12-17T09:00:00+07:00".
export function wallToIsoInZone(wall, timeZone) {
  const value = wallValue(wall);
  if (!value) return "";
  return `${value}:00${offsetText(zoneOffsetMinutes(safeTimeZone(timeZone), value))}`;
}

export function addDaysToWall(wall, days) {
  const ms = wallToUtcMs(wall);
  return Number.isNaN(ms) ? "" : utcMsToWall(ms + days * 86400000);
}

export function addHoursToWall(wall, hours) {
  const ms = wallToUtcMs(wall);
  return Number.isNaN(ms) ? "" : utcMsToWall(ms + hours * 3600000);
}

// Wall values have one fixed format, so text order is time order.
export function clampWall(wall, minValue, maxValue) {
  const min = wallValue(minValue);
  const max = wallValue(maxValue);
  if (min && wall < min) return min;
  if (max && wall > max) return max;
  return wall;
}

export function hourOfWall(wall) {
  return wall ? `${wall.slice(0, 13)}:00` : "";
}

// The hour to forecast first: the region's current hour, kept inside the production window.
// (forecast_end_at never comes before the current hour, so it does not matter here.)
export function currentForecastStart(window, timeZone, now = Date.now()) {
  if (!window?.production_start_at || !window?.production_end_at) return "";
  return clampWall(hourOfWall(zoneNowValue(timeZone, now)), window.production_start_at, window.production_end_at);
}

export function mapPreviewUrl(latitude, longitude) {
  const lat = Number(latitude);
  const lon = Number(longitude);
  if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) return "";
  const delta = 0.035;
  const bbox = [
    lon - delta,
    lat - delta,
    lon + delta,
    lat + delta,
  ].join(",");
  return `https://www.openstreetmap.org/export/embed.html?bbox=${bbox}&layer=mapnik&marker=${lat},${lon}`;
}
