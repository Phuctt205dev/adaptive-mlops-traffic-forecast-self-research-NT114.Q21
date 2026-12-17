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

// Training window rules approved 13/12/2026 (experiment E5). The API applies the same
// rules (backend/app/services/dataset_quality.py) and counts real hours, which the form
// cannot see; the form checks calendar days so an admin sees the reason before sending.
export const MIN_TRAINING_DAYS = 60;
export const MIN_DAYS_AFTER_TRAINING = 30;
const DAY_MS = 24 * 60 * 60 * 1000;

// The dataset's own calendar date: the API stores timestamps in UTC, so the ISO date part
// is the date written in the file.
export function datasetDate(value) {
  const text = String(value || "");
  return /^\d{4}-\d{2}-\d{2}/.test(text) ? text.slice(0, 10) : "";
}

function shiftDate(date, days) {
  return new Date(Date.parse(`${date}T00:00:00Z`) + days * DAY_MS).toISOString().slice(0, 10);
}

function daysBetween(start, end) {
  return Math.round((Date.parse(`${end}T00:00:00Z`) - Date.parse(`${start}T00:00:00Z`)) / DAY_MS);
}

function localDate(date) {
  const pad = (number) => String(number).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

// First allowed start and last allowed end (30 days before the dataset ends).
export function trainingDateLimits(dataset) {
  const first = datasetDate(dataset?.start_at);
  const last = datasetDate(dataset?.end_at);
  if (!first || !last) return null;
  return { first, last, latestEnd: shiftDate(last, -MIN_DAYS_AFTER_TRAINING) };
}

// Default window: the whole dataset up to the earlier of yesterday and dataset end - 30 days.
// `today` is a "YYYY-MM-DD" date on the region's clock (a Date uses the browser's date).
export function defaultTrainingWindow(dataset, today = new Date()) {
  const limits = trainingDateLimits(dataset);
  if (!limits) return null;
  const yesterday = shiftDate(typeof today === "string" ? today : localDate(today), -1);
  const end = yesterday < limits.latestEnd ? yesterday : limits.latestEnd;
  if (end <= limits.first) return null;
  return { train_start_date: limits.first, train_end_date: end };
}

// The reason a window cannot be sent, or "" when it can.
export function trainingWindowProblem(window, dataset) {
  const limits = trainingDateLimits(dataset);
  const start = window?.train_start_date;
  const end = window?.train_end_date;
  if (!limits || !start || !end) return "";
  if (start < limits.first || start >= limits.last) {
    return `Choose dates inside the dataset (${limits.first} to ${limits.last}).`;
  }
  if (end > limits.latestEnd) {
    return `End the window on ${limits.latestEnd} or earlier: forecasts and monitoring need ${MIN_DAYS_AFTER_TRAINING} days of data after training.`;
  }
  if (start >= end) return "Training start date must be before the end date.";
  if (daysBetween(start, end) < MIN_TRAINING_DAYS) {
    return `The window needs at least ${MIN_TRAINING_DAYS} days; this one has ${daysBetween(start, end)}.`;
  }
  return "";
}
