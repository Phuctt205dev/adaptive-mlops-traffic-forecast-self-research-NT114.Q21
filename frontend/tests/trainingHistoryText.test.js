import test from "node:test";
import assert from "node:assert/strict";
import { failureExplanation, historyResult } from "../src/trainingHistoryText.js";

// Facts copied from the failed runs stored on the live system (15/12/2026).
const hanoi = { state: "failed", error_code: "training_failed", failure: { branch: "lstm", operation: "terminal_events",
  category: "ml_execution_failed", error_type: "ValueError", source: "time_series_cross_validation.py", line: 167 } };
const hcm = { state: "failed", error_code: "cloud_unavailable", failure: { branch: "tree", operation: "cleanup",
  category: "connect_timeout", http_status: null } };

test("a data error names the part, the file and what to change", () => {
  const text = failureExplanation(hanoi);
  assert.match(text.reason, /^LSTM stopped on a data check \(ValueError in time_series_cross_validation.py, line 167\)/);
  assert.match(text.action, /training window/);
});

test("Kaggle problems say which kind and what to check", () => {
  assert.match(failureExplanation(hcm).reason, /timed out during cleanup/);
  const denied = failureExplanation({ error_code: "cloud_unavailable", failure: { category: "http_error", http_status: 403, operation: "dataset_check" } });
  assert.match(denied.reason, /HTTP 403 during dataset check/);
  assert.match(denied.action, /API token/);
  assert.match(failureExplanation({ error_code: "cloud_unavailable", failure: { category: "control_rejected", operation: "kernel_push" } }).action, /quota/);
  assert.match(failureExplanation({ error_code: "cloud_unavailable", failure: null }).reason, /^Kaggle could not run this job\.$/);
});

test("a cancelled run is not an error to fix", () => {
  assert.equal(failureExplanation({ error_code: "admin_cancelled" }).reason, "Stopped by an administrator.");
});

test("failures without stored facts still say what to do", () => {
  const text = failureExplanation({ error_code: "training_failed", failure: { branch: "tree" } });
  assert.match(text.reason, /^The tree models .* failed while training/);
  assert.ok(text.action.length > 0);
  assert.equal(failureExplanation({ state: "completed" }), null);
  assert.deepEqual(failureExplanation({ error_code: "new_code", error_message: "Server text" }), { reason: "Server text", action: "" });
});

test("result column", () => {
  assert.equal(historyResult({ state: "completed", model_version: "model_v2" }), "Saved model_v2");
  assert.equal(historyResult({ state: "failed" }), "Failed");
  assert.equal(historyResult({ state: "cancelled" }), "Stopped");
  assert.equal(historyResult({ state: "running" }), "In progress");
});
