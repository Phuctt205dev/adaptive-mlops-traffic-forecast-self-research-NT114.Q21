// Plain-language text for the dataset check (rules U1-U3, 13/12/2026).
// A failed check shows only the reasons; a passing check shows one summary line.
// The counts sit in a "Details" section that stays closed unless opened.
// The words follow the file's problem (report.problem_display, added 21/12/2026);
// reports without it are traffic.
import { problemWords } from "./problemText.js";

const number = (value) => Number(value || 0).toLocaleString("en-US");
const day = (value) => String(value || "").slice(0, 10);

export function datasetCheckRows(report) {
  if (!report || report.observed_hours == null) return [];
  const words = problemWords(report.problem_display);
  const days = (hours) => `${number(hours)} hours (${(Number(hours || 0) / 24).toFixed(1)} days)`;
  return [
    ["Date range", `${day(report.start)} to ${day(report.end)}`],
    ["Real hours", days(report.observed_hours)],
    ["Missing hours", `${number(report.missing_hours)} (${Number(report.missing_percent || 0).toFixed(1)}%) in ${number(report.gap_count)} gaps`],
    ["Longest gap", report.longest_gap_hours ? `${days(report.longest_gap_hours)} from ${report.longest_gap_start}` : "None"],
    ["Repeated rows", report.duplicate_extra_rows
      ? `${number(report.duplicate_extra_rows)} in ${number(report.duplicate_hour_groups)} hours, merged on save`
      : "None"],
    [`Repeated hours with different ${words.noun}`, number(report.duplicate_hours_with_target_conflict)],
  ];
}

export function datasetCheckProblems(result) {
  if (!result || result.can_save) return [];
  const messages = (result.problems || []).map((problem) => problem.message).filter(Boolean);
  if (messages.length) return messages;
  return [result.error?.message || "The file cannot be saved."];
}

export function datasetCheckSummary(report) {
  if (!report || report.observed_hours == null) return "";
  const days = Math.round(Number(report.observed_hours) / 24);
  const merged = report.duplicate_extra_rows ? " Repeated hours will be combined when you save." : "";
  return `Hourly ${problemWords(report.problem_display).noun} from ${day(report.start)} to ${day(report.end)}, about ${number(days)} days of data.${merged}`;
}
