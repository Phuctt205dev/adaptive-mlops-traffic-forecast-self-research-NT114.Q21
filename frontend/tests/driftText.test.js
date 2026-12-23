import test from "node:test";
import assert from "node:assert/strict";
import {
  decisionNote, driftCriteria, driftStatusClass, driftStatusText, historyRetrainText, historyTrafficText,
  levelReasonText, retrainReasonText, scheduleText, skipReasonText, trafficChange,
} from "../src/driftText.js";

const check = (summary = {}, extra = {}, status = "stable") => ({
  status, triggered_training_run_id: null,
  feature_drift_json: { summary: { decision_signal: "traffic_volume_psi", traffic_psi: 0.3456,
    traffic_psi_threshold: 1, drift_detected: false, scheduled_retrain_days: 28, model_data_age_days: 12.6, ...summary },
  ...extra },
});

test("traffic change shows PSI against its threshold", () => {
  assert.deepEqual(trafficChange(check()), { text: "0.35 / 1.00", drifted: false });
  assert.deepEqual(trafficChange(check({ traffic_psi: 2.5, drift_detected: true })), { text: "2.50 / 1.00", drifted: true });
  assert.equal(trafficChange(check({ traffic_psi: null })).text, "-");
});

test("checks saved before the change have no traffic card", () => {
  const old = { status: "drift_detected", feature_drift_json: { summary: { drift_detected: true, min_drifted_features: 2 } } };
  assert.equal(trafficChange(old), null);
  assert.equal(scheduleText(old), null);
  assert.equal(decisionNote(old), "Drift is detected when at least 2 features exceed their thresholds.");
  assert.equal(driftStatusText(old), "Drift detected");
  assert.equal(historyTrafficText(old), "-");
});

test("decision note says weather scores are reference only", () => {
  assert.match(decisionNote(check()), /PSI of traffic_volume above 1\.00/);
  assert.match(decisionNote(check()), /reference only/);
});

test("a scheduled retrain is not shown as a drift warning", () => {
  const scheduled = check({}, { retrain_reason: "scheduled" }, "retrain_triggered");
  scheduled.triggered_training_run_id = "run-1";
  assert.equal(driftStatusText(scheduled), "Scheduled retrain");
  assert.equal(driftStatusClass(scheduled), "scheduled");
  assert.equal(retrainReasonText(scheduled), "scheduled, model data older than 28 days");
  assert.equal(historyRetrainText(scheduled), "scheduled");
});

test("a traffic retrain keeps the warning status", () => {
  const traffic = check({ drift_detected: true }, { retrain_reason: "traffic_drift" }, "retrain_triggered");
  traffic.triggered_training_run_id = "run-2";
  assert.equal(driftStatusText(traffic), "Retrain triggered");
  assert.equal(driftStatusClass(traffic), "retrain_triggered");
  assert.equal(retrainReasonText(traffic), "traffic changed");
  assert.equal(historyRetrainText(traffic), "traffic");
});

// Checks saved since the three levels (experiment E9).
const levelled = (level, summary = {}, status = level === "normal" ? "stable" : "drift_detected", extra = {}) => check({
  drift_level: level, drift_level_reason: null, traffic_retrain_psi_threshold: 1.5, warning_checks: 0,
  warning_checks_needed: 3, error_growth_threshold: 0.5, drift_detected: level !== "normal", ...summary }, extra, status);

test("a normal check shows its three criteria", () => {
  const normal = levelled("normal");
  assert.equal(driftStatusText(normal), "Normal");
  assert.equal(driftStatusClass(normal), "stable");
  assert.equal(levelReasonText(normal), null);
  assert.deepEqual(driftCriteria(normal), {
    size: { text: "0.35", note: "Warning above 1.00, retrain above 1.50", state: "normal" },
    days: { text: "0 / 3", note: "Days in a row above 1.00", state: "normal" },
    error: { text: "-", note: "Measured only during a warning", state: "normal" },
  });
});

test("a warning is not shown as a retrain", () => {
  const warning = levelled("warning", { traffic_psi: 1.2, warning_checks: 2, error_growth: { value: 0.204 } });
  assert.equal(driftStatusText(warning), "Warning");
  assert.equal(driftStatusClass(warning), "warning");
  assert.match(levelReasonText(warning), /not enough to retrain automatically/);
  const { size, days, error } = driftCriteria(warning);
  assert.deepEqual([size.text, size.state, days.text, days.state, error.text, error.state],
    ["1.20", "warning", "2 / 3", "warning", "+20%", "normal"]);
});

test("the error criterion says why it could not be measured", () => {
  const note = (reason) => driftCriteria(levelled("warning", { traffic_psi: 1.2, warning_checks: 1, error_growth: { value: null, reason } })).error;
  assert.equal(note("model_too_new").text, "-");
  assert.match(note("model_too_new").note, /14 days/);
  assert.match(note("quality_busy").note, /busy/);
  assert.equal(note("something_new").note, "Could not be measured at this check");
});

test("each reason for a retrain has its own words", () => {
  const large = levelled("retrain", { traffic_psi: 1.7, warning_checks: 1, drift_level_reason: "large_change" });
  assert.equal(driftStatusText(large), "Retrain needed");
  assert.equal(driftStatusClass(large), "drift_detected");
  assert.equal(levelReasonText(large), "The traffic change is very large (PSI 1.70).");
  assert.equal(driftCriteria(large).size.state, "retrain");

  const triggered = (summary) => levelled("retrain", summary, "retrain_triggered", { retrain_reason: "traffic_drift" });
  const repeated = triggered({ traffic_psi: 1.2, warning_checks: 3, drift_level_reason: "repeated_warning" });
  assert.equal(driftStatusText(repeated), "Retrain triggered");
  assert.equal(retrainReasonText(repeated), "warning repeated for several days");
  assert.equal(levelReasonText(repeated), "The warning has lasted 3 days in a row.");
  assert.equal(driftCriteria(repeated).days.state, "retrain");

  const error = triggered({ traffic_psi: 1.2, warning_checks: 1, drift_level_reason: "error_growth", error_growth: { value: 0.61 } });
  assert.equal(retrainReasonText(error), "model error grew");
  assert.match(levelReasonText(error), /grew \+61%/);
  assert.equal(driftCriteria(error).error.state, "retrain");
});

test("the note explains all three criteria", () => {
  const note = decisionNote(levelled("normal"));
  assert.match(note, /PSI of traffic_volume above 1\.00 is a warning, above 1\.50 is a retrain/);
  assert.match(note, /after 3 days in a row, or when the model's average error is more than 50% higher/);
  assert.doesNotMatch(decisionNote(levelled("normal", { warning_checks_needed: 0 })), /days in a row/);
});

test("checks saved before the levels keep the old text", () => {
  const before = check({ traffic_psi: 1.2, drift_detected: true }, {}, "drift_detected");
  assert.equal(driftCriteria(before), null);
  assert.equal(levelReasonText(before), null);
  assert.equal(driftStatusText(before), "Drift detected");
});

test("schedule text shows model data age or that the schedule is off", () => {
  assert.equal(scheduleText(check()), "Model data is 12 days old at this check; scheduled retrain at 28 days.");
  assert.equal(scheduleText(check({ scheduled_retrain_days: 0 })), "Scheduled retrain is off.");
});

test("skip reasons are explained in words", () => {
  assert.match(skipReasonText("candidate_pending"), /waiting to be activated/);
  assert.match(skipReasonText("cooldown_active"), /cooldown/);
  assert.equal(skipReasonText("something_new"), "something_new");
});

test("history shows PSI with two decimals and a dash for old checks", () => {
  assert.equal(historyTrafficText(check()), "0.35");
  assert.equal(historyRetrainText(check()), "-");
});

test("drift windows show the dataset's wall time, not the browser's zone", async () => {
  const { windowTimeText } = await import("../src/driftText.js");
  assert.equal(windowTimeText("2020-01-10T00:00:00+00:00"), new Date("2020-01-10T00:00:00").toLocaleString());
  assert.equal(windowTimeText("2020-01-10T00:00:00Z"), windowTimeText("2020-01-10T00:00:00+07:00"));
  assert.equal(windowTimeText(null), "-");
  assert.equal(windowTimeText("not a date"), "-");
});

test("a skipped check does not print a rule with a missing number", async () => {
  const { decisionNote } = await import("../src/driftText.js");
  const skipped = { status: "skipped", error_message: "The current 7-day window has 150 of 168 hours with data; at least 151 are needed.", feature_drift_json: null };
  assert.equal(decisionNote(skipped), "No drift decision was made for this check; the reason is shown above.");
  assert.doesNotMatch(decisionNote({ feature_drift_json: { summary: {} } }), /at least -/);
  assert.match(decisionNote({ feature_drift_json: { summary: { min_drifted_features: 2 } } }), /at least 2 features/);
});
