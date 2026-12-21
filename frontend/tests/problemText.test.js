// Text and dashboard levels follow the region's forecasting problem (21/12/2026).
// Traffic regions, and regions without a problem, keep the text they had before.
import test from "node:test";
import assert from "node:assert/strict";
import { problemWords } from "../src/problemText.js";
import { trafficState } from "../src/lib/traffic.js";
import { buildDashboardView } from "../src/lib/dashboard.js";
import { decisionNote, historyRetrainText, retrainReasonText } from "../src/driftText.js";
import { activationDecision, lastWeekWarning } from "../src/activationCheck.js";
import { datasetCheckRows, datasetCheckSummary } from "../src/datasetCheckText.js";

// What the server sends as `problem` (src/problem_profiles.py ProblemProfile.display).
const TRAFFIC = {
  key: "traffic", title: "Traffic volume", contract_version: "traffic-training-csv/v1",
  target_column: "traffic_volume", target_label: "Traffic volume", unit: "vehicles/hour",
  unit_short: "vehicles", levels: [1800, 3600, 5200],
};
const BIKES = {
  key: "bike_rentals", title: "Bike rentals", contract_version: "bike-rentals-csv/v1",
  target_column: "rentals", target_label: "Bike rentals", unit: "rentals/hour",
  unit_short: "rentals", levels: [50, 150, 320],
};

test("no problem, a broken one and the traffic problem all read as traffic", () => {
  for (const problem of [undefined, null, {}, { key: "x", unit: "" }, TRAFFIC]) {
    const words = problemWords(problem);
    assert.equal(words.noun, "traffic");
    assert.equal(words.Noun, "Traffic");
    assert.equal(words.unit, "vehicles/hour");
    assert.equal(words.Unit, "Vehicles/hour");
    assert.equal(words.perHour, "vehicles per hour");
    assert.equal(words.count, "vehicles");
    assert.equal(words.column, "traffic_volume");
    assert.equal(words.contract, "traffic-training-csv/v1");
    assert.deepEqual(words.levels, [1800, 3600, 5200]);
  }
});

test("bike rentals use their own count, unit, column and levels", () => {
  const words = problemWords(BIKES);
  assert.equal(words.noun, "rentals");
  assert.equal(words.Noun, "Rentals");
  assert.equal(words.unit, "rentals/hour");
  assert.equal(words.Unit, "Rentals/hour");
  assert.equal(words.perHour, "rentals per hour");
  assert.equal(words.count, "rentals");
  assert.equal(words.column, "rentals");
  assert.equal(words.contract, "bike-rentals-csv/v1");
  assert.deepEqual(words.levels, [50, 150, 320]);
});

test("a problem without levels (older server) falls back to the traffic levels", () => {
  const { levels, ...withoutLevels } = BIKES;
  assert.deepEqual(problemWords(withoutLevels).levels, [1800, 3600, 5200]);
  assert.equal(problemWords(withoutLevels).noun, "rentals");
});

test("traffic levels are unchanged and bike levels follow the profile", () => {
  assert.deepEqual([500, 1800, 3600, 5200].map((value) => trafficState(value).label),
    ["Light", "Moderate", "Busy", "Heavy"]);
  // 189 rentals/hour (the DC average) was always "Light" with the traffic levels.
  assert.equal(trafficState(189).label, "Light");
  assert.deepEqual([40, 50, 189, 320, 977].map((value) => trafficState(value, BIKES.levels).label),
    ["Light", "Moderate", "Busy", "Heavy", "Heavy"]);
});

test("the dashboard view colours bike hours with the bike levels", () => {
  const now = Date.UTC(2026, 11, 17, 15, 30);
  const hourly = [40, 100, 200, 400].map((prediction, index) => ({
    forecast_for: `2026-12-17T${String(15 + index).padStart(2, "0")}:00:00`, prediction,
  }));
  const dashboard = {
    hourly_24h: hourly,
    daily_7d: [{ date: "2026-12-17", min_prediction: 40, max_prediction: 400, avg_prediction: 189, points: hourly }],
  };
  const bikes = buildDashboardView(dashboard, "UTC", now, problemWords(BIKES).levels);
  assert.deepEqual(bikes.hourly.map((item) => item.condition.label), ["Light", "Moderate", "Busy", "Heavy"]);
  assert.equal(bikes.daily[0].condition.label, "Busy");
  const traffic = buildDashboardView(dashboard, "UTC", now);
  assert.deepEqual(traffic.hourly.map((item) => item.condition.label), ["Light", "Light", "Light", "Light"]);
});

const driftCheck = (signal) => ({
  status: "retrain_triggered", triggered_training_run_id: "run-1",
  feature_drift_json: { retrain_reason: "traffic_drift",
    summary: { decision_signal: signal, traffic_psi: 1.4, traffic_psi_threshold: 1, drift_detected: true } },
});

test("drift text names the rentals change for a bike region", () => {
  const words = problemWords(BIKES);
  assert.equal(decisionNote(driftCheck("rentals_psi"), words),
    "Drift is decided by the rentals change: PSI of rentals above 1.00. "
    + "Weather and holiday scores are shown for reference only.");
  assert.equal(retrainReasonText(driftCheck("rentals_psi"), words), "rentals changed");
  assert.equal(historyRetrainText(driftCheck("rentals_psi"), words), "rentals");
});

test("drift text of a traffic region is the text it had before", () => {
  assert.equal(decisionNote(driftCheck("traffic_volume_psi")),
    "Drift is decided by the traffic change: PSI of traffic_volume above 1.00. "
    + "Weather and holiday scores are shown for reference only.");
  assert.equal(decisionNote(driftCheck("traffic_volume_psi"), problemWords(TRAFFIC)),
    decisionNote(driftCheck("traffic_volume_psi")));
  assert.equal(retrainReasonText(driftCheck("traffic_volume_psi")), "traffic changed");
  assert.equal(historyRetrainText(driftCheck("traffic_volume_psi")), "traffic");
});

test("the activation check counts rentals for a bike region", () => {
  const check = {
    status: "compared", verdict: "worse", candidate_version: "model_v2", active_version: "model_v1",
    paired_points: 168, candidate_mae: 31.7, active_mae: 25.2, change_percent: 25.8,
    candidate_vs_last_week_percent: 12,
  };
  const bikes = activationDecision(check, null, problemWords(BIKES));
  assert.equal(bikes.lines[0], "model_v2: 31.7 rentals average error · model_v1: 25.2 (168 shared hours).");
  assert.match(bikes.lines[2], /repeating last week's rentals for the same hour\.$/);
  const traffic = activationDecision(check);
  assert.equal(traffic.lines[0], "model_v2: 31.7 vehicles average error · model_v1: 25.2 (168 shared hours).");
  assert.match(traffic.lines[2], /repeating last week's traffic for the same hour\.$/);
});

test("the last-week note reads the units from the profile saved with the run", () => {
  const baseline = { method: "same_hour_last_week", relative_change_percent: 8, paired_points: 100,
    model_test_MAE: 27, test_MAE: 25 };
  // A training run copies the whole profile (ProblemProfile.to_dict) into its configuration.
  const bikeRun = { naive_baseline: baseline, problem_profile: { key: "bike_rentals", unit: "rentals/hour", unit_short: "rentals" } };
  assert.equal(lastWeekWarning(bikeRun), 'Worse than "same hour last week" by 8% on its test hours (27 vs 25 rentals).');
  assert.equal(lastWeekWarning({ naive_baseline: baseline }),
    'Worse than "same hour last week" by 8% on its test hours (27 vs 25 vehicles).');
});

test("the dataset check describes hourly rentals for a bike file", () => {
  const report = { observed_hours: 17214, start: "2011-01-01T00:00:00", end: "2012-12-31T23:00:00",
    missing_hours: 165, missing_percent: 0.9, gap_count: 50, longest_gap_hours: 36, longest_gap_start: "2012-10-29 01:00",
    duplicate_extra_rows: 0, duplicate_hours_with_target_conflict: 0 };
  assert.equal(datasetCheckSummary({ ...report, problem_display: BIKES }),
    "Hourly rentals from 2011-01-01 to 2012-12-31, about 717 days of data.");
  assert.equal(datasetCheckRows({ ...report, problem_display: BIKES }).at(-1)[0], "Repeated hours with different rentals");
  assert.equal(datasetCheckSummary(report), "Hourly traffic from 2011-01-01 to 2012-12-31, about 717 days of data.");
  assert.equal(datasetCheckRows(report).at(-1)[0], "Repeated hours with different traffic");
});
