const integerFields = [
  ["cv_splits", "CV folds", 2],
  ["random_state", "Random seed", 0, 4294967295],
  ["recurrent_sequence_length", "Sequence length", 1],
  ["recurrent_epochs", "Epoch limit", 1],
  ["recurrent_batch_size", "Batch size", 1],
];

// Admin decision 11/12/2026: Kaggle GPU is locked; LSTM and GRU train on a Kaggle CPU.
// The API refuses GPU too (backend/app/services/training_policy.py); reopen both together.
export const GPU_TRAINING_LOCKED = true;

// local_training means Local is deployed and verified; local_training_locked is the admin's
// temporary lock (11/12/2026). An older API has no lock field, so it counts as unlocked.
export function localTrainingUsable(capabilities) {
  return capabilities?.local_training === true && capabilities?.local_training_locked !== true;
}

export function normalizeTrainingConfiguration(form, { gpuLocked = GPU_TRAINING_LOCKED } = {}) {
  const result = { ...form };
  for (const key of ["train_start_date", "train_end_date"]) {
    const value = result[key];
    const date = new Date(`${value}T00:00:00Z`);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(value || "") || value.startsWith("0000")
        || !Number.isFinite(date.getTime()) || date.toISOString().slice(0, 10) !== value) {
      throw new Error("Choose valid training start and end dates.");
    }
  }
  if (result.train_start_date >= result.train_end_date) {
    throw new Error("Training start date must be before the end date.");
  }
  for (const [key, label, min, max] of integerFields) {
    const value = Number(form[key]);
    if (form[key] === "" || form[key] == null || !Number.isInteger(value) || value < min || (max != null && value > max)) {
      throw new Error(`${label} must be a whole number ${max != null ? `from ${min} to ${max}` : `of at least ${min}`}.`);
    }
    result[key] = value;
  }
  // CPU is the default; a draft without the setting follows it.
  result.neural_accelerator = form.neural_accelerator ?? "cpu";
  if (!["gpu", "cpu"].includes(result.neural_accelerator)) {
    throw new Error("Choose GPU or CPU for LSTM and GRU on Kaggle.");
  }
  if (gpuLocked) result.neural_accelerator = "cpu";
  const ratio = Number(form.final_test_ratio);
  if (!Number.isFinite(ratio) || ratio <= 0 || ratio >= 0.5) {
    throw new Error("Final test ratio must be greater than 0 and less than 0.5.");
  }
  result.final_test_ratio = ratio;
  return result;
}
