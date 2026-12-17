import test from "node:test";
import assert from "node:assert/strict";
import { createMemoryCache } from "../src/lib/cache.js";
import { debounce } from "../src/lib/debounce.js";
import { startVisiblePoll } from "../src/lib/visiblePoll.js";

const tick = () => new Promise((resolve) => setImmediate(resolve));

function fakeTimers() {
  let now = 0;
  let id = 0;
  const pending = new Map();
  return {
    setTimeout(fn, ms) { id += 1; pending.set(id, { fn, at: now + ms }); return id; },
    clearTimeout(handle) { pending.delete(handle); },
    async advance(ms) {
      const end = now + ms;
      for (;;) {
        const next = [...pending.entries()].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
        if (!next) break;
        pending.delete(next[0]);
        now = next[1].at;
        next[1].fn();
        await tick();
      }
      now = end;
    },
  };
}

test("debounce runs once with the last arguments", async () => {
  const timers = fakeTimers();
  const calls = [];
  const run = debounce((value) => calls.push(value), 400, timers);
  run("1"); run("10"); run("10.7");
  await timers.advance(399);
  assert.deepEqual(calls, []);
  await timers.advance(1);
  assert.deepEqual(calls, ["10.7"]);
  run("x"); run.cancel();
  await timers.advance(1000);
  assert.deepEqual(calls, ["10.7"]);
});

test("cache returns saved values, expires by age and drops the oldest when full", () => {
  let clock = 0;
  const cache = createMemoryCache({ maxEntries: 2, now: () => clock });
  cache.set("a", 1);
  clock = 10;
  cache.set("b", 2);
  assert.equal(cache.get("a"), 1);
  assert.equal(cache.get("a", 5), undefined, "older than 5 ms");
  cache.set("c", 3);
  cache.set("d", 4);
  assert.equal(cache.get("b"), undefined);
  assert.equal(cache.get("d"), 4);
  assert.equal(cache.size, 2);
  cache.clear();
  assert.equal(cache.size, 0);
});

function fakeDocument() {
  const listeners = new Set();
  return {
    hidden: false,
    addEventListener: (type, fn) => listeners.add(fn),
    removeEventListener: (type, fn) => listeners.delete(fn),
    fire() { for (const fn of listeners) fn(); },
    get listeners() { return listeners.size; },
  };
}

test("a poll waits for each run, pauses while hidden and resumes when visible", async () => {
  const timers = fakeTimers();
  const doc = fakeDocument();
  let runs = 0;
  let release;
  const stop = startVisiblePoll(() => { runs += 1; return new Promise((resolve) => { release = resolve; }); }, 4000, { doc, timers });
  await timers.advance(4000);
  assert.equal(runs, 1);
  await timers.advance(20000);
  assert.equal(runs, 1, "no second request while the first is still running");
  release();
  await tick();
  doc.hidden = true;
  doc.fire();
  await timers.advance(60000);
  assert.equal(runs, 1, "paused while the tab is hidden");
  doc.hidden = false;
  doc.fire();
  assert.equal(runs, 2, "runs at once when visible again");
  stop();
  release();
  await timers.advance(60000);
  assert.equal(runs, 2);
  assert.equal(doc.listeners, 0);
});

test("a poll delay can depend on the last result and a failing task keeps polling", async () => {
  const timers = fakeTimers();
  const doc = fakeDocument();
  const results = [];
  let count = 0;
  const stop = startVisiblePoll(async () => { count += 1; if (count === 1) throw new Error("x"); return count; },
    (last) => { results.push(last); return last === 3 ? null : 1000; }, { doc, timers, immediate: true });
  await tick();
  await timers.advance(10000);
  assert.deepEqual(results, [undefined, 2, 3]);
  assert.equal(count, 3, "a null delay stops the chain");
  stop();
});
