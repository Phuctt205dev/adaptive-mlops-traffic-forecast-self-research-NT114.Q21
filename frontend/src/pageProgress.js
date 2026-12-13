// Work an admin starts must not silently disappear on F5 (13/12/2026).
// Saving I-94 stayed at 100% for about two minutes and a refresh showed nothing.

const FINISHED_MONITOR_STATES = new Set(["completed", "failed", "cancelled"]);

function warnBeforeLeaving(event) {
  // Browsers show their own "Leave site?" question; the text cannot be changed.
  event.preventDefault();
  event.returnValue = "";
  return "";
}

// While active, the browser asks before the page is closed or refreshed.
// Returns the function that stops asking (an effect cleanup).
export function holdPage(active, target = globalThis.window) {
  if (!active || !target) return () => {};
  target.addEventListener("beforeunload", warnBeforeLeaving);
  return () => target.removeEventListener("beforeunload", warnBeforeLeaving);
}

// The run Training Monitor still shows as unfinished, or null.
export function runningTraining(items) {
  return (Array.isArray(items) ? items : []).find((item) => !FINISHED_MONITOR_STATES.has(item.state)) || null;
}

// A short note under a dataset's status: forecasts read prepared hours made after saving.
export function preparedNote(status) {
  if (status === "preparing") return "Preparing for forecasts… you can leave this page.";
  if (status === "failed") return "Could not be prepared ahead; the first forecast will take longer.";
  return "";
}

export function anyPreparing(datasets) {
  return (datasets || []).some((dataset) => dataset.prepared_status === "preparing");
}
