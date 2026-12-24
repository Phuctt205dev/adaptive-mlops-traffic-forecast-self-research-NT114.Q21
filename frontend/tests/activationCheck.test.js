import test from "node:test";
import assert from "node:assert/strict";
import { activationDecision } from "../src/activationCheck.js";

const compared = (verdict, extra = {}) => ({
  status: "compared", verdict, message: "On 168 shared hours, model_v2 …", candidate_version: "model_v2",
  active_version: "model_v1", paired_points: 168, candidate_mae: 31.7, active_mae: 40.1,
  change_percent: verdict === "worse" ? 26.5 : -21, candidate_vs_last_week_percent: null, ...extra,
});

test("a better or equal model is activated without asking", () => {
  for (const verdict of ["better", "same"]) {
    const decision = activationDecision(compared(verdict));
    assert.equal(decision.ask, false);
    assert.match(decision.note, /model_v2/);
  }
});

test("a worse model asks again and says how much worse", () => {
  const decision = activationDecision(compared("worse"));
  assert.equal(decision.ask, true);
  assert.match(decision.title, /worse/i);
  assert.ok(decision.lines.some((line) => line.includes("26.5%")));
});

test("models that cannot be compared ask again with the server's reason", () => {
  for (const status of ["different_data", "no_shared_hours"]) {
    const decision = activationDecision({ status, message: `reason ${status}`, candidate_version: "model_v2" });
    assert.equal(decision.ask, true);
    assert.ok(decision.lines.includes(`reason ${status}`));
  }
});

test("a failed comparison asks again instead of silently activating", () => {
  const decision = activationDecision(null, new Error("Prediction service is busy."));
  assert.equal(decision.ask, true);
  assert.ok(decision.lines.some((line) => line.includes("Prediction service is busy.")));
});

test("first model of a region is activated without asking", () => {
  assert.equal(activationDecision({ status: "no_active_model", message: "x", candidate_version: "model_v1" }).ask, false);
});

test("a model worse than repeating last week is pointed out even when it beats the old one", () => {
  const decision = activationDecision(compared("better", { candidate_vs_last_week_percent: 40 }));
  assert.equal(decision.ask, true);
  assert.ok(decision.lines.some((line) => /40% worse than simply repeating/.test(line)));
  assert.equal(activationDecision(compared("better", { candidate_vs_last_week_percent: -12 })).ask, false);
});

test("two models that forecast from different moments are never compared without saying so", () => {
  const note = "The two errors do not measure the same task: model_v2 forecasts a whole day at 00:00, model_v1 …";
  assert.ok(activationDecision(compared("worse", { note })).lines.includes(note));
  assert.ok(activationDecision(compared("better", { note, candidate_vs_last_week_percent: 40 })).lines.includes(note));
  assert.ok(activationDecision(compared("better", { note })).note.endsWith(note));
  assert.doesNotMatch(activationDecision(compared("better", { note: null })).note, /null|undefined/);
});

test("models table warns only when a saved test result loses to last week", async () => {
  const { lastWeekWarning } = await import("../src/activationCheck.js");
  const saved = (change) => ({ naive_baseline: { method: "same_hour_last_week", paired_points: 239,
    test_MAE: 27.7322, model_test_MAE: 37.812, relative_change_percent: change, model_worse: change > 0.5 } });
  assert.equal(lastWeekWarning(saved(36.35)),
    'Worse than "same hour last week" by 36.4% on its test hours (37.8 vs 27.7 vehicles).');
  assert.equal(lastWeekWarning(saved(-32.7)), null);
  assert.equal(lastWeekWarning(saved(0.3)), null);
  assert.equal(lastWeekWarning({}), null);
  assert.equal(lastWeekWarning(undefined), null);
});
