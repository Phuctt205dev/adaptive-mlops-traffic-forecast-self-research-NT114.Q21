import test from "node:test";
import assert from "node:assert/strict";
import { GPU_TRAINING_LOCKED, normalizeTrainingConfiguration } from "../src/trainingConfiguration.js";

const form = {
  train_start_date: "2026-02-01", train_end_date: "2026-08-01",
  cv_splits: "4", random_state: "0", recurrent_sequence_length: "48",
  recurrent_epochs: "7", recurrent_batch_size: "64", final_test_ratio: "0.25",
  artifact_root: "models/regions", model_role: "candidate", training_backend: "kaggle",
  neural_accelerator: "gpu",
};

test("nondefault settings and dates survive conversion, including random seed zero", () => {
  const result = normalizeTrainingConfiguration(form);
  assert.equal(result.train_start_date, "2026-02-01");
  assert.equal(result.train_end_date, "2026-08-01");
  assert.equal(result.random_state, 0);
  assert.equal(result.cv_splits, 4);
  assert.equal(result.final_test_ratio, 0.25);
  assert.equal(result.recurrent_epochs, 7);
  assert.equal(result.training_backend, "kaggle");
  assert.equal(form.cv_splits, "4");
});

test("invalid settings fail instead of silently falling back to defaults", () => {
  const invalid = {
    train_start_date: ["", "2026-02-30", "2026-08-01", "2026-09-01"],
    train_end_date: ["", "2026-01-01"], cv_splits: ["", "1", "2.5", "abc"],
    random_state: ["-1", "4294967296"], recurrent_sequence_length: ["0", ""],
    recurrent_epochs: ["0", "-1"], recurrent_batch_size: ["0", "1.5"],
    final_test_ratio: ["", "0", "0.5", "NaN", "Infinity"],
  };
  for (const [key, values] of Object.entries(invalid)) {
    for (const value of values) assert.throws(() => normalizeTrainingConfiguration({ ...form, [key]: value }), `${key}=${value}`);
  }
});

test("LSTM and GRU hardware is GPU or CPU and anything else fails", () => {
  const open = { gpuLocked: false };
  assert.equal(normalizeTrainingConfiguration({ ...form, neural_accelerator: "cpu" }, open).neural_accelerator, "cpu");
  assert.equal(normalizeTrainingConfiguration(form, open).neural_accelerator, "gpu");
  const { neural_accelerator: _omitted, ...withoutChoice } = form;
  assert.equal(normalizeTrainingConfiguration(withoutChoice, open).neural_accelerator, "cpu");
  for (const value of ["", "tpu", "GPU"]) {
    assert.throws(() => normalizeTrainingConfiguration({ ...form, neural_accelerator: value }, open), /GPU or CPU/, String(value));
  }
});

test("while Kaggle GPU is locked (11/12) every request trains LSTM and GRU on CPU", () => {
  assert.equal(GPU_TRAINING_LOCKED, true);
  assert.equal(normalizeTrainingConfiguration(form).neural_accelerator, "cpu");
  assert.equal(normalizeTrainingConfiguration({ ...form, neural_accelerator: "cpu" }).neural_accelerator, "cpu");
  assert.throws(() => normalizeTrainingConfiguration({ ...form, neural_accelerator: "tpu" }), /GPU or CPU/);
});

test("Local is usable only when it is ready and not locked by the admin", async () => {
  const { localTrainingUsable } = await import("../src/trainingConfiguration.js");
  assert.equal(localTrainingUsable({ local_training: true, local_training_locked: true }), false);
  assert.equal(localTrainingUsable({ local_training: true, local_training_locked: false }), true);
  assert.equal(localTrainingUsable({ local_training: true }), true); // an older API without the lock field
  assert.equal(localTrainingUsable({ local_training: false, local_training_locked: false }), false);
  assert.equal(localTrainingUsable(null), false);
});
