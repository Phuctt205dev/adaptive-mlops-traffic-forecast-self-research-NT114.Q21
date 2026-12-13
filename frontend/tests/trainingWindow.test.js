import test from "node:test";
import assert from "node:assert/strict";
import { defaultTrainingWindow, trainingDateLimits, trainingWindowProblem } from "../src/trainingConfiguration.js";

// An HN-like dataset: 2026-03-01 .. 2030-02-28 23:00 (stored in UTC).
const hn = { start_at: "2026-03-01T00:00:00Z", end_at: "2030-02-28T23:00:00Z" };
// A historical dataset such as Glasgow 2019-2023.
const glasgow = { start_at: "2019-01-01T00:00:00Z", end_at: "2023-12-31T23:00:00Z" };

test("limits leave 30 days after training", () => {
  assert.deepEqual(trainingDateLimits(glasgow), { first: "2019-01-01", last: "2023-12-31", latestEnd: "2023-12-01" });
});

test("default window ends yesterday when the dataset runs into the future", () => {
  assert.deepEqual(defaultTrainingWindow(hn, new Date(2026, 11, 13, 9)),
    { train_start_date: "2026-03-01", train_end_date: "2026-12-12" });
});

test("default window of a historical dataset stops 30 days before its end", () => {
  assert.deepEqual(defaultTrainingWindow(glasgow, new Date(2026, 11, 13, 9)),
    { train_start_date: "2019-01-01", train_end_date: "2023-12-01" });
});

test("the 12/12 HN window outside the dataset is refused with the dataset range", () => {
  const problem = trainingWindowProblem({ train_start_date: "2017-02-01", train_end_date: "2020-02-01" }, hn);
  assert.match(problem, /inside the dataset \(2026-03-01 to 2030-02-28\)/);
});

test("an end too close to the dataset end is refused", () => {
  assert.match(trainingWindowProblem({ train_start_date: "2019-01-01", train_end_date: "2023-12-02" }, glasgow),
    /2023-12-01 or earlier/);
  assert.equal(trainingWindowProblem({ train_start_date: "2019-01-01", train_end_date: "2023-12-01" }, glasgow), "");
});

test("a window shorter than 60 days is refused, 60 days passes", () => {
  assert.match(trainingWindowProblem({ train_start_date: "2026-03-01", train_end_date: "2026-04-29" }, hn), /at least 60 days/);
  assert.equal(trainingWindowProblem({ train_start_date: "2026-03-01", train_end_date: "2026-04-30" }, hn), "");
});

test("without a dataset nothing is refused here", () => {
  assert.equal(trainingWindowProblem({ train_start_date: "2026-03-01", train_end_date: "2026-04-30" }, null), "");
});
