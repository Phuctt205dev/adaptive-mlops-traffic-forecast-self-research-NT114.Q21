import test from "node:test";
import assert from "node:assert/strict";
import { anyPreparing, holdPage, preparedNote, runningTraining } from "../src/pageProgress.js";

function fakeWindow() {
  const listeners = new Set();
  return {
    listeners,
    addEventListener: (name, handler) => { if (name === "beforeunload") listeners.add(handler); },
    removeEventListener: (name, handler) => { if (name === "beforeunload") listeners.delete(handler); },
  };
}

test("the browser asks before leaving only while work is running", () => {
  const target = fakeWindow();
  const release = holdPage(true, target);
  assert.equal(target.listeners.size, 1);
  const event = { preventDefault() { this.prevented = true; }, returnValue: undefined };
  [...target.listeners][0](event);
  assert.equal(event.prevented, true);
  assert.equal(event.returnValue, "");
  release();
  assert.equal(target.listeners.size, 0);
  holdPage(false, target)();
  assert.equal(target.listeners.size, 0);
});

test("a refreshed page finds the run that is still training in Training Monitor", () => {
  const items = [
    { training_run_id: "old", state: "failed", dataset: "a.csv" },
    { training_run_id: "now", state: "running", dataset: "i94.csv" },
  ];
  assert.equal(runningTraining(items).training_run_id, "now");
  assert.equal(runningTraining([{ training_run_id: "x", state: "cancelled" }]), null);
  assert.equal(runningTraining(undefined), null);
});

test("the dataset list explains preparation in plain words", () => {
  assert.match(preparedNote("preparing"), /Preparing for forecasts/);
  assert.match(preparedNote("failed"), /first forecast/);
  assert.equal(preparedNote("ready"), "");
  assert.equal(preparedNote("unknown"), "");
  assert.equal(preparedNote(undefined), "");
  assert.equal(anyPreparing([{ prepared_status: "ready" }, { prepared_status: "preparing" }]), true);
  assert.equal(anyPreparing([{ prepared_status: "ready" }]), false);
});
