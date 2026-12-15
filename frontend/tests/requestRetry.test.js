import test from "node:test";
import assert from "node:assert/strict";
import { requestWithRetry, RequestFailure } from "../src/requestRetry.js";

class Answer extends Error {}
const parse = async (response) => { if (response.status >= 400) throw new Answer(`HTTP ${response.status}`); return response.body; };
const ok = (body) => ({ status: 200, body });
const options = { timeoutMs: 50, retryDelayMs: 1, isAnswer: (error) => error instanceof Answer };

function fakeFetch(steps) {
  const calls = [];
  const fetchImpl = (url, init) => {
    calls.push(init);
    const step = steps[Math.min(calls.length - 1, steps.length - 1)];
    if (step === "network") return Promise.reject(new TypeError("Failed to fetch"));
    if (step === "hang") return new Promise((_, reject) => init.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError"))));
    return Promise.resolve(step);
  };
  return { fetchImpl, calls };
}

test("a dropped connection is sent once more and the second answer is used", async () => {
  const { fetchImpl, calls } = fakeFetch(["network", ok("second")]);
  assert.equal(await requestWithRetry(fetchImpl, "/x", {}, parse, options), "second");
  assert.equal(calls.length, 2);
});

test("a hanging request gives up at the time limit and is retried once", async () => {
  const { fetchImpl, calls } = fakeFetch(["hang", ok("live pod")]);
  const started = Date.now();
  assert.equal(await requestWithRetry(fetchImpl, "/x", {}, parse, options), "live pod");
  assert.equal(calls.length, 2);
  assert.ok(Date.now() - started < 1000);
});

test("two failures end with one readable error, not a third try", async () => {
  const { fetchImpl, calls } = fakeFetch(["hang", "hang"]);
  await assert.rejects(requestWithRetry(fetchImpl, "/x", {}, parse, options),
    (error) => error instanceof RequestFailure && error.kind === "timeout" && /did not answer within/.test(error.message));
  assert.equal(calls.length, 2);
  const network = fakeFetch(["network"]);
  await assert.rejects(requestWithRetry(network.fetchImpl, "/x", {}, parse, options), /could not be reached/);
  assert.equal(network.calls.length, 2);
});

test("server answers and writes are never repeated", async () => {
  const answered = fakeFetch([{ status: 503, body: null }, ok("unused")]);
  await assert.rejects(requestWithRetry(answered.fetchImpl, "/x", {}, parse, options), Answer);
  assert.equal(answered.calls.length, 1);
  const write = fakeFetch(["network", ok("unused")]);
  await assert.rejects(requestWithRetry(write.fetchImpl, "/x", { method: "POST" }, parse, options), TypeError);
  assert.equal(write.calls.length, 1);
});

test("a request the page cancels stays cancelled", async () => {
  const controller = new AbortController();
  const { fetchImpl, calls } = fakeFetch(["hang", ok("unused")]);
  const pending = requestWithRetry(fetchImpl, "/x", { signal: controller.signal }, parse, { ...options, timeoutMs: 5000 });
  controller.abort();
  await assert.rejects(pending, (error) => error.name === "AbortError");
  assert.equal(calls.length, 1);
});
