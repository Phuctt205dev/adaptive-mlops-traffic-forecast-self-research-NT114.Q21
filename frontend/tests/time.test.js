import test from "node:test";
import assert from "node:assert/strict";
import {
  addDaysToWall, clampWall, currentForecastStart, mapPreviewUrl, wallTimeText, wallToIsoInZone, wallValue,
  zoneNowValue, zoneOffsetMinutes,
} from "../src/lib/time.js";

test("dataset hours keep their wall time whatever offset the API added", () => {
  assert.equal(wallValue("2025-03-31T00:00:00"), "2025-03-31T00:00");
  assert.equal(wallValue("2025-03-31T00:00:00+00:00"), "2025-03-31T00:00");
  assert.equal(wallValue("2025-03-31T23:00:00Z"), "2025-03-31T23:00");
  assert.equal(wallValue(""), "");
  assert.equal(wallValue("not a date"), "");
  assert.equal(wallTimeText("2025-03-31T23:00:00Z", "en-GB"), "31/03/2025, 23:00:00");
  assert.equal(wallTimeText(null), "-");
});

test("now is the region's clock, not the browser's", () => {
  const instant = Date.UTC(2026, 11, 17, 2, 30); // 02:30 UTC
  assert.equal(zoneNowValue("Asia/Ho_Chi_Minh", instant), "2026-12-17T09:30");
  assert.equal(zoneNowValue("Europe/London", instant), "2026-12-17T02:30");
  assert.equal(zoneNowValue("America/New_York", instant), "2026-12-16T21:30");
});

test("values are sent with the region's own offset, including daylight saving", () => {
  assert.equal(zoneOffsetMinutes("Asia/Ho_Chi_Minh", "2026-12-17T09:00"), 420);
  assert.equal(wallToIsoInZone("2026-12-17T09:00", "Asia/Ho_Chi_Minh"), "2026-12-17T09:00:00+07:00");
  assert.equal(wallToIsoInZone("2026-07-01T09:00", "Europe/London"), "2026-07-01T09:00:00+01:00");
  assert.equal(wallToIsoInZone("2026-01-01T09:00", "Europe/London"), "2026-01-01T09:00:00+00:00");
  assert.equal(wallToIsoInZone("2026-01-01T09:00", "America/St_Johns"), "2026-01-01T09:00:00-03:30");
  assert.equal(wallToIsoInZone("", "Asia/Ho_Chi_Minh"), "");
});

test("the first forecast hour is the region's current hour inside the production window", () => {
  const window = { production_start_at: "2024-06-01T00:00:00", production_end_at: "2026-12-31T23:00:00" };
  const instant = Date.UTC(2026, 11, 17, 2, 30);
  assert.equal(currentForecastStart(window, "Asia/Ho_Chi_Minh", instant), "2026-12-17T09:00");
  assert.equal(currentForecastStart({ ...window, production_end_at: "2025-01-01T05:00:00+00:00" }, "Asia/Ho_Chi_Minh", instant), "2025-01-01T05:00");
  assert.equal(currentForecastStart(null, "UTC"), "");
});

test("wall arithmetic ignores the browser's daylight saving", () => {
  assert.equal(addDaysToWall("2026-03-28T02:00", 1), "2026-03-29T02:00");
  assert.equal(addDaysToWall("2026-12-31T23:00", 1), "2027-01-01T23:00");
  assert.equal(clampWall("2030-01-01T00:00", "2024-01-01T00:00:00", "2026-12-31T23:00:00Z"), "2026-12-31T23:00");
  assert.equal(clampWall("2020-01-01T00:00", "2024-01-01T00:00:00", "2026-12-31T23:00:00Z"), "2024-01-01T00:00");
});

test("the map preview needs a real coordinate", () => {
  assert.match(mapPreviewUrl("10.7769", "106.7009"), /^https:\/\/www\.openstreetmap\.org\/export\/embed\.html\?bbox=/);
  assert.equal(mapPreviewUrl("10.", "abc"), "");
  assert.equal(mapPreviewUrl("95", "10"), "");
});
