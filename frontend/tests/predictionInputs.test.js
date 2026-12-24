// The Prediction page explains the inputs of the day-ahead models (24/12/2026).
import test from "node:test";
import assert from "node:assert/strict";
import { forecastBounds, inputLabel, inputRows, madeAtText } from "../src/predictionInputs.js";
import { problemWords } from "../src/problemText.js";
import { wallTimeText } from "../src/lib/time.js";

const BIKES = problemWords({
  key: "bike_rentals", contract_version: "bike-rentals-csv/v1", target_column: "rentals",
  unit: "rentals/hour", unit_short: "rentals", levels: [50, 150, 320],
});
// The keys src/day_ahead_features.py computes, with the ones predictions.py adds around them.
const SNAPSHOT = {
  date_time: "2026-02-13T07:00:00", forecast_origin: "2026-02-10T00:00:00", days_ahead: 3,
  hour: 7, day: 4, month: 2, is_weekend: 0, is_holiday: 1,
  traffic_volume_lag_24h: 512.5, traffic_volume_same_hour_mean_7d: 498.123456,
  temperature_last_before_day: 21.4, temperature_mean_24h_before_day: 25.555, rain_p_h_mean_24h_before_day: 0.5,
  feature_source: "day_ahead_dataset:1", production_window: { start: "a", end: "b" }, model_features: ["hour"],
};

test("every input of a day-ahead model reads as a sentence", () => {
  assert.equal(inputLabel("traffic_volume_lag_24h"), "Traffic, same hour the day before");
  assert.equal(inputLabel("traffic_volume_lag_72h"), "Traffic, same hour 3 days before");
  assert.equal(inputLabel("traffic_volume_lag_168h"), "Traffic, same hour 1 week before");
  assert.equal(inputLabel("traffic_volume_lag_336h"), "Traffic, same hour 2 weeks before");
  assert.equal(inputLabel("traffic_volume_same_hour_mean_7d"), "Traffic, same hour, 7-day average");
  assert.equal(inputLabel("traffic_volume_1h_before_day"), "Traffic at 23:00 the day before");
  assert.equal(inputLabel("traffic_volume_mean_24h_before_day"), "Traffic, average of the day before");
  assert.equal(inputLabel("traffic_volume_mean_168h_before_day"), "Traffic, average of the 7 days before");
  assert.equal(inputLabel("visibility_in_miles_last_before_day"), "Visibility, last known day");
  assert.equal(inputLabel("wind_direction_mean_24h_before_day"), "Wind direction, last known day");
  assert.equal(inputLabel("day"), "Weekday");
});

test("another problem keeps its own words, and an unknown input keeps its name", () => {
  assert.equal(inputLabel("rentals_lag_24h", BIKES), "Rentals, same hour the day before");
  assert.equal(inputLabel("rentals_mean_24h_before_day", BIKES), "Rentals, average of the day before");
  assert.equal(inputLabel("traffic_volume_lag_24h", BIKES), "traffic_volume_lag_24h");
  assert.equal(inputLabel("something_new"), "something_new");
});

test("the inputs of a day-ahead forecast are shown with readable names and values", () => {
  const rows = Object.fromEntries(inputRows(SNAPSHOT).map((row) => [row.label, row.value]));
  assert.deepEqual(rows, {
    "Forecast hour": wallTimeText("2026-02-13T07:00:00"),
    Hour: "7", Weekday: "Friday", Month: "2", Weekend: "No", Holiday: "Yes",
    "Traffic, same hour the day before": "512.5",
    "Traffic, same hour, 7-day average": "498.12",
    "Temperature, last known day": "21.4 at the end, 25.56 on average",
    "Rainfall, last known day": "average 0.5",
  });
  // Every input stays findable by its real name (the tooltip of its label).
  const names = inputRows(SNAPSHOT).map((row) => row.name).join(", ");
  for (const name of Object.keys(SNAPSHOT).filter((key) => /_before_day$|_lag_|_mean_7d$/.test(key))) assert.ok(names.includes(name), name);
});

test("older models keep the names and values they always showed", () => {
  const snapshot = { date_time: "2026-06-01T08:00:00", humidity: 48, is_holiday: null, rain_p_h: 0.12345,
    model_features: ["humidity"], feature_source: "production_dataset:1", production_window: {} };
  assert.deepEqual(inputRows(snapshot).map((row) => [row.label, row.value]),
    [["date_time", "2026-06-01T08:00:00"], ["humidity", "48"], ["is_holiday", "-"], ["rain_p_h", "0.12345"]]);
  assert.equal(madeAtText(snapshot), null);
  assert.deepEqual(inputRows(null), []);
});

test("the page says when the forecast was made and what lies in between", () => {
  const origin = wallTimeText("2026-02-10T00:00:00");
  assert.equal(madeAtText({ ...SNAPSHOT, days_ahead: 0 }), `Forecast made at ${origin} with the data recorded before it.`);
  assert.match(madeAtText({ ...SNAPSHOT, days_ahead: 1 }), / The day in between is forecast too: it has not happened yet\.$/);
  assert.match(madeAtText(SNAPSHOT), / The 3 days in between are forecast too: they have not happened yet\.$/);
  assert.match(madeAtText({ ...SNAPSHOT, days_ahead: 30 }), / The 30 days in between have not happened yet, so past values come from the first week's forecast\.$/);
});

test("the last hour that can be asked for comes from the server when it sends one", () => {
  const window = { production_start_at: "2026-02-01T00:00:00", production_end_at: "2026-12-31T23:00:00" };
  assert.deepEqual(forecastBounds(window), { min: "2026-02-01T00:00", max: "2026-12-31T23:00" });
  assert.deepEqual(forecastBounds({ ...window, forecast_end_at: "2026-03-12T23:00:00" }),
    { min: "2026-02-01T00:00", max: "2026-03-12T23:00" });
  assert.deepEqual(forecastBounds(null), { min: "", max: "" });
});
