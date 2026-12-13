import test from "node:test";
import assert from "node:assert/strict";
import { datasetCheckProblems, datasetCheckRows, datasetCheckSummary } from "../src/datasetCheckText.js";

const report = {
  start: "2012-10-02T09:00:00", end: "2018-09-30T23:00:00", observed_hours: 40575, missing_hours: 11976,
  missing_percent: 22.79, gap_count: 2581, longest_gap_hours: 7386, longest_gap_start: "2014-08-08 02:00:00",
  duplicate_extra_rows: 5161, duplicate_hour_groups: 3638, duplicate_hours_with_target_conflict: 0,
  warnings: [{ code: "many_missing_hours", message: "x" }],
};

test("details describe real hours, gaps and merged duplicates", () => {
  const rows = Object.fromEntries(datasetCheckRows(report));
  assert.equal(rows["Date range"], "2012-10-02 to 2018-09-30");
  assert.equal(rows["Real hours"], "40,575 hours (1690.6 days)");
  assert.equal(rows["Missing hours"], "11,976 (22.8%) in 2,581 gaps");
  assert.equal(rows["Longest gap"], "7,386 hours (307.8 days) from 2014-08-08 02:00:00");
  assert.equal(rows["Repeated rows"], "5,161 in 3,638 hours, merged on save");
  assert.deepEqual(datasetCheckRows({}), []);
});

test("a failed check lists every reason the server gave", () => {
  const problems = [{ code: "a", message: "Too short." }, { code: "b", message: "humidity is out of range." }];
  assert.deepEqual(datasetCheckProblems({ can_save: false, problems, error: problems[0] }), ["Too short.", "humidity is out of range."]);
  // An older server sends only the first reason.
  assert.deepEqual(datasetCheckProblems({ can_save: false, error: { message: "Too short." } }), ["Too short."]);
  assert.deepEqual(datasetCheckProblems({ can_save: false }), ["The file cannot be saved."]);
});

test("a passing check has no reasons and one plain summary line", () => {
  assert.deepEqual(datasetCheckProblems({ can_save: true, problems: [] }), []);
  assert.equal(
    datasetCheckSummary(report),
    "Hourly traffic from 2012-10-02 to 2018-09-30, about 1,691 days of data. Repeated hours will be combined when you save.",
  );
  assert.equal(
    datasetCheckSummary({ ...report, duplicate_extra_rows: 0 }),
    "Hourly traffic from 2012-10-02 to 2018-09-30, about 1,691 days of data.",
  );
});
