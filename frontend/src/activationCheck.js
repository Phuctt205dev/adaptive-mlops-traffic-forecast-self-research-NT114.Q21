// Before Activate, the server scores the new model and the serving one on the
// same week of data. This decides whether to ask the admin again.
import { percentText } from "./modelQualityText.js";

// Same rule as the Model Quality tab: within 0.5% counts as equally good.
const SAME_WITHIN_PERCENT = 0.5;
const finite = (value) => typeof value === "number" && Number.isFinite(value);
const vehicles = (value) => Number(value).toLocaleString("en", { maximumFractionDigits: 1 });

function lastWeekLine(check) {
  const change = check?.candidate_vs_last_week_percent;
  if (!finite(change) || change <= SAME_WITHIN_PERCENT) return null;
  return `On the same week, ${check.candidate_version} is ${percentText(change)} worse than simply `
    + "repeating last week's traffic for the same hour.";
}

export function activationDecision(check, error = null) {
  if (error || !check) {
    return {
      ask: true, title: "Could not compare the models",
      lines: [`The comparison did not finish: ${error?.message || "no answer from the server"}`,
        "You can try again later, or activate without a comparison."],
    };
  }
  const lastWeek = lastWeekLine(check);
  if (check.status === "no_active_model" || check.status === "already_active") {
    return { ask: false, note: "" };
  }
  if (check.status !== "compared") {
    return { ask: true, title: "The models could not be compared", lines: [check.message] };
  }
  const summary = `${check.candidate_version}: ${vehicles(check.candidate_mae)} vehicles average error · `
    + `${check.active_version}: ${vehicles(check.active_mae)} (${check.paired_points} shared hours).`;
  if (check.verdict === "worse") {
    return {
      ask: true, title: `${check.candidate_version} is worse than the serving model`,
      lines: [summary, `Its average error is ${percentText(check.change_percent)} larger.`, lastWeek].filter(Boolean),
    };
  }
  if (lastWeek) {
    return { ask: true, title: `${check.candidate_version} is weaker than a simple guess`, lines: [summary, lastWeek] };
  }
  return { ask: false, note: `${check.candidate_version} activated. ${summary}` };
}

// Saved at registration (E1 proposal 3): the model's test error against
// "same hour last week" on the same test hours. Older models have no note.
export function lastWeekWarning(configuration) {
  const baseline = configuration?.naive_baseline;
  if (baseline?.method !== "same_hour_last_week" || !finite(baseline.relative_change_percent)
      || !(baseline.paired_points > 0) || baseline.relative_change_percent <= SAME_WITHIN_PERCENT) return null;
  return `Worse than "same hour last week" by ${percentText(baseline.relative_change_percent)} on its test hours `
    + `(${vehicles(baseline.model_test_MAE)} vs ${vehicles(baseline.test_MAE)} vehicles).`;
}
