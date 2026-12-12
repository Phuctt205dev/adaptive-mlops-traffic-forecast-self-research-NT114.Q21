// Plain-language rows for the dataset check report (rules U1-U3, 13/12/2026).
const number = (value) => Number(value || 0).toLocaleString("en-US");

export function datasetCheckRows(report) {
  if (!report || report.observed_hours == null) return [];
  const days = (hours) => `${number(hours)} hours (${(Number(hours || 0) / 24).toFixed(1)} days)`;
  return [
    ["Date range", `${String(report.start || "").slice(0, 10)} to ${String(report.end || "").slice(0, 10)}`],
    ["Real hours", days(report.observed_hours)],
    ["Missing hours", `${number(report.missing_hours)} (${Number(report.missing_percent || 0).toFixed(1)}%) in ${number(report.gap_count)} gaps`],
    ["Longest gap", report.longest_gap_hours ? `${days(report.longest_gap_hours)} from ${report.longest_gap_start}` : "None"],
    ["Repeated rows", report.duplicate_extra_rows
      ? `${number(report.duplicate_extra_rows)} in ${number(report.duplicate_hour_groups)} hours, merged on save`
      : "None"],
    ["Repeated hours with different traffic", number(report.duplicate_hours_with_target_conflict)],
  ];
}

export function datasetCheckHeadline(result) {
  if (!result) return "";
  if (result.can_save) {
    return result.quality_report?.warnings?.length
      ? "The file can be saved. Read the notes below first."
      : "The file can be saved.";
  }
  return result.error?.message || "The file cannot be saved.";
}
