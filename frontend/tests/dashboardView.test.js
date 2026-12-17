// The dashboard must follow the region's clock whatever zone the browser is in.
process.env.TZ = "UTC";

import test from "node:test";
import assert from "node:assert/strict";
import { buildDashboardView, wallDayLabel, wallHourLabel } from "../src/lib/dashboard.js";

const pad = (n) => String(n).padStart(2, "0");
// Region wall hours, the way the backend sends them (no offset).
function hours(startWall, count) {
  const start = Date.parse(`${startWall}:00Z`);
  return Array.from({ length: count }, (_, i) => {
    const d = new Date(start + i * 3600000);
    return {
      forecast_for: `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}T${pad(d.getUTCHours())}:00:00`,
      prediction: 1000 + i * 10,
    };
  });
}
function days(firstDate, count) {
  const start = Date.parse(`${firstDate}T00:00:00Z`);
  return Array.from({ length: count }, (_, i) => {
    const date = new Date(start + i * 86400000).toISOString().slice(0, 10);
    return { date, min_prediction: 100, max_prediction: 900, avg_prediction: 500, points: hours(`${date}T00:00`, 24) };
  });
}

// Browser zones to run every case under; the result must not change.
const BROWSER_ZONES = ["UTC", "America/Los_Angeles", "Asia/Tokyo"];
function inEachBrowserZone(fn) {
  const saved = process.env.TZ;
  try {
    for (const zone of BROWSER_ZONES) {
      process.env.TZ = zone;
      fn(zone);
    }
  } finally {
    process.env.TZ = saved;
  }
}

test("the test really runs with a UTC browser clock", () => {
  assert.equal(new Date(Date.UTC(2026, 11, 17, 8)).getHours(), 8);
});

test("Asia/Ho_Chi_Minh (UTC+7): first hour is the region's current hour, marked Now", () => {
  const now = Date.UTC(2026, 11, 17, 8, 30); // 15:30 in Ho Chi Minh City, 08:30 in the browser
  const dashboard = { hourly_24h: hours("2026-12-17T15:00", 24), daily_7d: days("2026-12-17", 7) };
  inEachBrowserZone((zone) => {
    const view = buildDashboardView(dashboard, "Asia/Ho_Chi_Minh", now);
    assert.equal(view.nowHour, "2026-12-17T15:00", zone);
    assert.equal(view.hourly[0].hour, view.nowHour, zone);
    assert.equal(view.hourly[0].isNow, true, zone);
    assert.equal(view.hourly[0].label, "15:00", zone);
    assert.equal(view.hourly.filter((item) => item.isNow).length, 1, zone);
    assert.deepEqual(view.hourly.slice(1, 3).map((item) => item.label), ["16:00", "17:00"], zone);
    assert.equal(view.hourly.length, 24, zone);
    assert.deepEqual(view.daily.slice(0, 3).map((day) => day.label), ["Today", "Tomorrow", "Sat, Dec 19"], zone);
    assert.equal(view.daily[0].points[0].label, "00:00", zone);
    assert.equal(view.daily[0].points[23].label, "23:00", zone);
  });
});

test("Asia/Ho_Chi_Minh: hours that already passed are dropped from an older response", () => {
  const now = Date.UTC(2026, 11, 17, 8, 5); // 15:05 in the region
  // Generated two hours ago, or labelled with the browser's UTC hour by mistake.
  for (const start of ["2026-12-17T13:00", "2026-12-17T08:00"]) {
    const view = buildDashboardView({ hourly_24h: hours(start, 24) }, "Asia/Ho_Chi_Minh", now);
    assert.equal(view.hourly[0].hour, "2026-12-17T15:00", start);
    assert.equal(view.hourly[0].isNow, true, start);
  }
});

test("America/Chicago (UTC-6): region date is still yesterday in UTC terms", () => {
  const now = Date.UTC(2026, 11, 17, 3, 10); // 21:10 on Dec 16 in Chicago, already Dec 17 in UTC
  const dashboard = { hourly_24h: hours("2026-12-16T21:00", 24), daily_7d: days("2026-12-16", 7) };
  inEachBrowserZone((zone) => {
    const view = buildDashboardView(dashboard, "America/Chicago", now);
    assert.equal(view.today, "2026-12-16", zone);
    assert.equal(view.hourly[0].hour, "2026-12-16T21:00", zone);
    assert.equal(view.hourly[0].isNow, true, zone);
    assert.equal(view.hourly[3].label, "00:00", zone);
    assert.deepEqual(view.daily.slice(0, 3).map((day) => day.label), ["Today", "Tomorrow", "Fri, Dec 18"], zone);
  });
});

test("America/Chicago: a stale day before the region's today is not called Today", () => {
  const now = Date.UTC(2026, 11, 17, 15); // 09:00 Dec 17 in Chicago
  const view = buildDashboardView(
    { hourly_24h: hours("2026-12-16T21:00", 36), daily_7d: days("2026-12-16", 7) },
    "America/Chicago",
    now,
  );
  assert.equal(view.hourly[0].label, "09:00");
  assert.equal(view.daily[0].date, "2026-12-17");
  assert.equal(view.daily[0].label, "Today");
});

test("a model serving a past window keeps its hours and claims no Now or Today", () => {
  const now = Date.UTC(2026, 11, 17, 8);
  const dashboard = { hourly_24h: hours("2025-03-24T00:00", 24), daily_7d: days("2025-03-24", 7) };
  const view = buildDashboardView(dashboard, "Asia/Ho_Chi_Minh", now);
  assert.equal(view.hourly.length, 24);
  assert.equal(view.hourly[0].label, "00:00");
  assert.equal(view.hourly.some((item) => item.isNow), false);
  assert.equal(view.daily.length, 7);
  assert.equal(view.daily[0].label, "Mon, Mar 24");
});

test("offset suffixes on forecast_for do not move the hour", () => {
  const now = Date.UTC(2026, 11, 17, 8);
  const view = buildDashboardView(
    { hourly_24h: [{ forecast_for: "2026-12-17T15:00:00+00:00", prediction: 10 }, { forecast_for: "2026-12-17T16:00:00+07:00", prediction: 20 }] },
    "Asia/Ho_Chi_Minh",
    now,
  );
  assert.deepEqual(view.hourly.map((item) => item.label), ["15:00", "16:00"]);
  assert.equal(view.hourly[0].isNow, true);
});

test("label helpers and empty input", () => {
  assert.equal(wallHourLabel("2026-12-17T07:00"), "07:00");
  assert.equal(wallDayLabel("2026-12-31", "2026-12-30"), "Tomorrow");
  assert.equal(wallDayLabel("2027-01-01", "2026-12-30"), "Fri, Jan 01");
  assert.deepEqual(buildDashboardView(null, "Asia/Ho_Chi_Minh").hourly, []);
  assert.deepEqual(buildDashboardView(undefined, undefined).daily, []);
});
