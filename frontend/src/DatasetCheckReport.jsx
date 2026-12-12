import React from "react";
import { datasetCheckHeadline, datasetCheckRows } from "./datasetCheckText.js";

// Result of "Check file" (rule U3): counts only, plus the server's reason or notes.
export default function DatasetCheckReport({ result }) {
  if (!result) return null;
  const report = result.quality_report || {};
  const rows = datasetCheckRows(report);
  const warnings = report.warnings || [];
  return (
    <section className={`dataset-check ${result.can_save ? "is-ready" : "is-blocked"}`} aria-live="polite">
      <strong>{datasetCheckHeadline(result)}</strong>
      {rows.length > 0 && (
        <dl>
          {rows.map(([label, value]) => (
            <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
          ))}
        </dl>
      )}
      {warnings.length > 0 && (
        <ul>
          {warnings.map((warning) => <li key={warning.code}>{warning.message}</li>)}
        </ul>
      )}
    </section>
  );
}
