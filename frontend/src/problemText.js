// Words and dashboard levels for the number a region forecasts (added 21/12/2026).
// The server sends them as `problem` on regions, forecasts, Model Quality reports and
// dataset checks (src/problem_profiles.py ProblemProfile.display). Without it (a region
// with no dataset yet, or an older server) the problem is traffic, so the text is the
// same as before problems existed.
const TRAFFIC = {
  key: "traffic",
  contract_version: "traffic-training-csv/v1",
  target_column: "traffic_volume",
  unit: "vehicles/hour",
  unit_short: "vehicles",
  levels: [1800, 3600, 5200],
};

const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const known = (problem) => Boolean(problem && typeof problem.unit === "string" && problem.unit
  && typeof problem.unit_short === "string" && problem.unit_short);

export function problemWords(problem) {
  const source = known(problem) ? problem : TRAFFIC;
  // Traffic keeps its word "traffic" ("Actual traffic"); other problems use their count
  // ("Actual rentals").
  const noun = source.key === TRAFFIC.key ? "traffic" : source.unit_short;
  const levels = Array.isArray(source.levels) && source.levels.length === 3 ? source.levels : TRAFFIC.levels;
  return {
    key: source.key,
    contract: source.contract_version || TRAFFIC.contract_version,
    column: source.target_column || TRAFFIC.target_column,
    unit: source.unit,                              // "vehicles/hour"
    Unit: capital(source.unit),                     // "Vehicles/hour"
    perHour: source.unit.replace("/", " per "),     // "vehicles per hour"
    count: source.unit_short,                       // "vehicles"
    noun,                                           // "traffic"
    Noun: capital(noun),                            // "Traffic"
    levels,
  };
}
