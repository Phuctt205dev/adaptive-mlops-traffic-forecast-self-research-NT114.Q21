// Turns the forecast dashboard response into what the page shows, using only the
// region's clock. forecast_for values are region wall-clock hours, so labels come
// straight from that text; the browser's own time zone is never involved.
import { addDaysToWall, hourOfWall, wallValue, zoneNowValue } from "./time.js";
import { trafficState } from "./traffic.js";

const DAY_LABEL = new Intl.DateTimeFormat("en", { weekday: "short", month: "short", day: "2-digit", timeZone: "UTC" });

// "HH:00" from a wall value such as "2026-12-17T15:00".
export function wallHourLabel(wall) {
  return wall ? wall.slice(11, 16) : "";
}

// "Today", "Tomorrow" or "Sat, Dec 19", judged against the region's date.
export function wallDayLabel(date, today) {
  if (!date) return "";
  if (today && date === today) return "Today";
  if (today && date === addDaysToWall(`${today}T00:00`, 1).slice(0, 10)) return "Tomorrow";
  const ms = Date.parse(`${date}T00:00:00Z`);
  return Number.isNaN(ms) ? date : DAY_LABEL.format(ms);
}

function point(raw) {
  const wall = wallValue(raw.forecast_for);
  const value = Math.round(raw.prediction);
  return { wall, hour: hourOfWall(wall), label: wallHourLabel(wall), value };
}

// `now` is a timestamp in ms; the region's current hour is derived from it. `levels`
// are the problem's dashboard levels (problemText.js); traffic levels when omitted.
export function buildDashboardView(dashboard, timeZone, now = Date.now(), levels = undefined) {
  const nowWall = zoneNowValue(timeZone, now);
  const nowHour = hourOfWall(nowWall);
  const today = nowWall.slice(0, 10);

  let hourly = (dashboard?.hourly_24h || [])
    .map(point)
    .filter((item) => item.wall)
    .sort((a, b) => (a.hour < b.hour ? -1 : a.hour > b.hour ? 1 : 0));
  // A response fetched earlier (or by a server a little behind) can still list hours
  // that have passed. Drop them when the current hour is covered; if the whole list is
  // outside "now" (the model serves a past or future production window) keep it as is.
  if (hourly.length && hourly[0].hour <= nowHour && nowHour <= hourly[hourly.length - 1].hour) {
    hourly = hourly.filter((item) => item.hour >= nowHour);
  }
  hourly = hourly.map((item) => ({ ...item, isNow: item.hour === nowHour, condition: trafficState(item.value, levels) }));

  const daily = (dashboard?.daily_7d || []).map((day) => {
    const date = String(day.date || "").slice(0, 10);
    const avg = Math.round(day.avg_prediction);
    return {
      date,
      label: wallDayLabel(date, today),
      min: Math.round(day.min_prediction),
      max: Math.round(day.max_prediction),
      avg,
      condition: trafficState(avg, levels),
      points: (day.points || []).map(point).filter((item) => item.wall),
    };
  }).filter((day) => day.date && day.date >= (hourly.some((item) => item.isNow) ? today : ""));

  return { hourly, daily, nowHour, today };
}
