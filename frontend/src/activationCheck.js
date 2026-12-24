// Before Activate, the server scores the new model and the serving one on the
// same week of data. This decides whether to ask the admin again.
// `words` (problemText.js) are the region's units; traffic when omitted.
import { percentText } from "./modelQualityText.js";
import { problemWords } from "./problemText.js";

// Same rule as the Model Quality tab: within 0.5% counts as equally good.
const SAME_WITHIN_PERCENT = 0.5;
const finite = (value) => typeof value === "number" && Number.isFinite(value);
const amount = (value) => Number(value).toLocaleString("en", { maximumFractionDigits: 1 });

function lastWeekLine(check, words) {
  const change = check?.candidate_vs_last_week_percent;
  if (!finite(change) || change <= SAME_WITHIN_PERCENT) return null;
  return `On the same week, ${check.candidate_version} is ${percentText(change)} worse than simply `
    + `repeating last week's ${words.noun} for the same hour.`;
}

export function activationDecision(check, error = null, words = problemWords()) {
  if (error || !check) {
    return {
      ask: true, title: "Could not compare the models",
      lines: [`The comparison did not finish: ${error?.message || "no answer from the server"}`,
        "You can try again later, or activate without a comparison."],
    };
  }
  const lastWeek = lastWeekLine(check, words);
  if (check.status === "no_active_model" || check.status === "already_active") {
    return { ask: false, note: "" };
  }
  if (check.status !== "compared") {
    return { ask: true, title: "The models could not be compared", lines: [check.message] };
  }
  const summary = `${check.candidate_version}: ${amount(check.candidate_mae)} ${words.count} average error · `
    + `${check.active_version}: ${amount(check.active_mae)} (${check.paired_points} shared hours).`;
  if (check.verdict === "worse") {
    return {
      ask: true, title: `${check.candidate_version} is worse than the serving model`,
      lines: [summary, `Its average error is ${percentText(check.change_percent)} larger.`, check.note, lastWeek].filter(Boolean),
    };
  }
  if (lastWeek) {
    return {
      ask: true, title: `${check.candidate_version} is weaker than a simple guess`,
      lines: [summary, check.note, lastWeek].filter(Boolean),
    };
  }
  return { ask: false, note: [`${check.candidate_version} activated.`, summary, check.note].filter(Boolean).join(" ") };
}

// Saved at registration (E1 proposal 3): the model's test error against
// "same hour last week" on the same test hours. Older models have no note. The units
// come from the problem profile saved with the run (traffic for runs before 21/12/2026).
export function lastWeekWarning(configuration, words = problemWords(configuration?.problem_profile)) {
  const baseline = configuration?.naive_baseline;
  if (baseline?.method !== "same_hour_last_week" || !finite(baseline.relative_change_percent)
      || !(baseline.paired_points > 0) || baseline.relative_change_percent <= SAME_WITHIN_PERCENT) return null;
  return `Worse than "same hour last week" by ${percentText(baseline.relative_change_percent)} on its test hours `
    + `(${amount(baseline.model_test_MAE)} vs ${amount(baseline.test_MAE)} ${words.count}).`;
}
