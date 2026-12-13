import React from "react";
import { datasetCheckProblems, datasetCheckRows, datasetCheckSummary } from "./datasetCheckText.js";

// Result of the automatic check (rule U3).
// Cannot save: the reasons as bullets. Can save: "Ready to save" and one line, no bullets.
// The counts and notes stay in a closed "Details" section.
export default function DatasetCheckReport({ result }) {
  if (!result) return null;
  const report = result.quality_report || {};
  const problems = datasetCheckProblems(result);
  const summary = datasetCheckSummary(report);
  const rows = datasetCheckRows(report);
  const notes = report.warnings || [];
  return (
    <section className={`dataset-check ${result.can_save ? "is-ready" : "is-blocked"}`} aria-live="polite">
      {result.can_save ? (
        <>
          <strong>✓ Ready to save</strong>
          {summary && <p>{summary}</p>}
        </>
      ) : (
        <>
          <strong>This file cannot be saved yet:</strong>
          <ul className="dataset-check-problems">
            {problems.map((problem) => <li key={problem}>{problem}</li>)}
          </ul>
        </>
      )}
      {rows.length > 0 && (
        <details>
          <summary>Details</summary>
          <dl>
            {rows.map(([label, value]) => (
              <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
            ))}
          </dl>
          {notes.length > 0 && (
            <ul className="dataset-check-notes">
              {notes.map((note) => <li key={note.code}>{note.message}</li>)}
            </ul>
          )}
        </details>
      )}
    </section>
  );
}
