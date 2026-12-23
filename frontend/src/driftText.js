import { wallTimeText } from "./lib/time.js";
import { problemWords } from "./problemText.js";
// Text for the Drift page. Since experiment E3 the retrain decision uses the
// change of the forecast target itself (traffic: PSI of traffic_volume); weather/holiday
// scores are shown for reference only. Older checks without these fields keep the old
// text. Since experiment E9 a check has a level: normal, warning (recorded and shown only)
// or retrain, from three criteria: how large the change is, how many days it lasts and how
// much the model's error grew. The stored keys keep their traffic names (traffic_psi, traffic_drift) for every
// problem; `words` (problemText.js) give the region's own words, traffic when omitted.

const finite = (value) => typeof value === "number" && Number.isFinite(value);
const fixed = (value, digits = 2) => Number(value).toLocaleString("en", {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
});

const SKIP_REASONS = {
  candidate_pending: "A model retrained from the active model is waiting to be activated",
  cooldown_active: "Waiting for the cooldown after the last retrain",
  training_already_running: "Another training run is in progress",
};

export function retrainReason(check) {
  const reason = check?.feature_drift_json?.retrain_reason;
  return reason === "scheduled" || reason === "traffic_drift" ? reason : null;
}

// Checks saved before the levels existed have none.
export function driftLevel(check) {
  const level = check?.feature_drift_json?.summary?.drift_level;
  return ["normal", "warning", "retrain"].includes(level) ? level : null;
}

const percent = (value) => `${value > 0 ? "+" : ""}${Math.round(value * 100)}%`;

const GROWTH_MISSING = {
  model_too_new: "The model needs 14 days of data after training",
  quality_coverage_insufficient: "Too many hours are missing",
  quality_busy: "The prediction service was busy",
};

// The three criteria of the decision, or null for checks saved before the levels existed.
export function driftCriteria(check) {
  const summary = check?.feature_drift_json?.summary;
  if (!driftLevel(check)) return null;
  const growth = summary.error_growth;
  const needed = summary.warning_checks_needed;
  const limit = summary.error_growth_threshold;
  const measured = finite(growth?.value);
  return {
    size: {
      text: finite(summary.traffic_psi) ? fixed(summary.traffic_psi) : "-",
      note: `Warning above ${fixed(summary.traffic_psi_threshold)}, retrain above ${fixed(summary.traffic_retrain_psi_threshold)}`,
      state: summary.traffic_psi > summary.traffic_retrain_psi_threshold ? "retrain" : summary.drift_detected ? "warning" : "normal",
    },
    days: {
      text: needed > 0 ? `${summary.warning_checks} / ${needed}` : String(summary.warning_checks),
      note: needed > 0 ? `Days in a row above ${fixed(summary.traffic_psi_threshold)}` : "Not used for retraining",
      state: needed > 0 && summary.warning_checks >= needed ? "retrain" : summary.warning_checks > 0 ? "warning" : "normal",
    },
    error: {
      text: measured ? percent(growth.value) : "-",
      note: measured ? `Against the model's first week, retrain above ${percent(limit)}`
        : growth ? GROWTH_MISSING[growth.reason] || "Could not be measured at this check"
          : "Measured only during a warning",
      state: measured && growth.value > limit ? "retrain" : "normal",
    },
  };
}

// One sentence: why this check is a warning, or why it asks for a retrain.
export function levelReasonText(check, words = problemWords()) {
  const summary = check?.feature_drift_json?.summary || {};
  const level = driftLevel(check);
  if (level === "warning") {
    return `Warning: the ${words.noun} pattern changed, but not enough to retrain automatically.`;
  }
  if (level !== "retrain") return null;
  if (summary.drift_level_reason === "repeated_warning") {
    return `The warning has lasted ${summary.warning_checks} days in a row.`;
  }
  if (summary.drift_level_reason === "error_growth") {
    return `The model's average error grew ${percent(summary.error_growth?.value ?? 0)} during a warning.`;
  }
  return `The ${words.noun} change is very large (PSI ${fixed(summary.traffic_psi)}).`;
}

export function driftStatusText(check) {
  if (!check) return "Not checked";
  if (check.status === "retrain_triggered") {
    return retrainReason(check) === "scheduled" ? "Scheduled retrain" : "Retrain triggered";
  }
  const level = driftLevel(check);
  if (level === "normal") return "Normal";
  if (level === "warning") return "Warning";
  if (level === "retrain") return "Retrain needed";
  if (check.status === "drift_detected") return "Drift detected";
  if (check.status === "stable") return "Stable";
  if (check.status === "skipped") return "Skipped";
  if (check.status === "failed") return "Failed";
  return check.status || "Unknown";
}

// A scheduled retrain is routine maintenance, not a warning.
export function driftStatusClass(check) {
  if (check?.status === "retrain_triggered" && retrainReason(check) === "scheduled") return "scheduled";
  if (check?.status === "drift_detected" && driftLevel(check) === "warning") return "warning";
  return check?.status || "none";
}

export function trafficChange(check) {
  const summary = check?.feature_drift_json?.summary;
  if (!summary || !("traffic_psi" in summary)) return null;
  const value = summary.traffic_psi;
  const threshold = summary.traffic_psi_threshold;
  return {
    text: finite(value) ? `${fixed(value)} / ${finite(threshold) ? fixed(threshold) : "-"}` : "-",
    drifted: Boolean(summary.drift_detected),
  };
}

export function retrainReasonText(check, words = problemWords()) {
  const reason = retrainReason(check);
  if (reason === "traffic_drift") {
    const why = check?.feature_drift_json?.summary?.drift_level_reason;
    if (why === "repeated_warning") return "warning repeated for several days";
    if (why === "error_growth") return "model error grew";
    return `${words.noun} changed`;
  }
  if (reason === "scheduled") {
    const days = check?.feature_drift_json?.summary?.scheduled_retrain_days;
    return finite(days) && days > 0 ? `scheduled, model data older than ${days} days` : "scheduled";
  }
  return null;
}

export function skipReasonText(reason) {
  return SKIP_REASONS[reason] || reason;
}

// The signal is "<target column>_psi" (traffic: "traffic_volume_psi", bike rentals: "rentals_psi").
function decisionColumn(signal) {
  return typeof signal === "string" && signal.endsWith("_psi") && signal.length > 4 ? signal.slice(0, -4) : null;
}

export function decisionNote(check, words = problemWords()) {
  const summary = check?.feature_drift_json?.summary || {};
  const column = decisionColumn(summary.decision_signal);
  if (column) {
    const threshold = finite(summary.traffic_psi_threshold) ? fixed(summary.traffic_psi_threshold) : "-";
    if (driftLevel(check)) {
      const needed = summary.warning_checks_needed;
      return `The level is decided by the ${words.noun} change: PSI of ${column} above ${threshold} is a warning, `
        + `above ${fixed(summary.traffic_retrain_psi_threshold)} is a retrain. A warning also becomes a retrain `
        + (needed > 0 ? `after ${needed} days in a row, or ` : "")
        + `when the model's average error is more than ${Math.round(summary.error_growth_threshold * 100)}% higher than in its first week. `
        + "Weather and holiday scores are shown for reference only.";
    }
    return `Drift is decided by the ${words.noun} change: PSI of ${column} above ${threshold}. `
      + "Weather and holiday scores are shown for reference only.";
  }
  // A skipped or failed check has no scores; it showed "at least - features" (K2 block 3).
  if (!finite(summary.min_drifted_features)) {
    return "No drift decision was made for this check; the reason is shown above.";
  }
  return `Drift is detected when at least ${summary.min_drifted_features} features exceed their thresholds.`;
}

export function scheduleText(check) {
  const summary = check?.feature_drift_json?.summary || {};
  if (!("scheduled_retrain_days" in summary)) return null;
  const days = summary.scheduled_retrain_days;
  if (!finite(days) || days <= 0) return "Scheduled retrain is off.";
  const age = finite(summary.model_data_age_days) ? Math.floor(summary.model_data_age_days) : null;
  return age == null
    ? `Scheduled retrain when the model data is ${days} days old.`
    : `Model data is ${age} days old at this check; scheduled retrain at ${days} days.`;
}

export function historyRetrainText(check, words = problemWords()) {
  if (!check?.triggered_training_run_id) return "-";
  const reason = retrainReason(check);
  return reason === "scheduled" ? "scheduled" : reason === "traffic_drift" ? words.noun : "yes";
}

export function historyTrafficText(check) {
  const value = check?.feature_drift_json?.summary?.traffic_psi;
  return finite(value) ? fixed(value) : "-";
}

// Drift windows use the dataset's wall-clock hours (saved with a +00:00 suffix).
// Show that wall time as-is, the same way the current-window picker does;
// converting it to the browser's zone moved the reference window (00:00 → 07:00).
export function windowTimeText(value) {
  return value ? wallTimeText(value) : "-";
}
