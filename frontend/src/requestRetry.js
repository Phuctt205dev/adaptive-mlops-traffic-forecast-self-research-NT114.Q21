// V8 (K2 question 5.1): when a pod dies mid-request the browser waited 21-90 s and then
// showed an error. A read-only request now gives up after a time limit and is sent once
// more; the second try reaches a live pod. Writes and server answers are never repeated,
// so nothing runs twice and the ngrok request quota is not spent on normal errors.

export const GET_TIMEOUT_MS = 30000;
export const RETRY_DELAY_MS = 500;

export class RequestFailure extends Error {
  constructor(message, kind) {
    super(message);
    this.status = 0;
    this.kind = kind;  // "timeout" or "network"
  }
}

const isReadOnly = (init) => !init?.method || String(init.method).toUpperCase() === "GET";

function wait(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(signal.reason); return; }
    const timer = setTimeout(() => { signal?.removeEventListener("abort", stop); resolve(); }, ms);
    function stop() { clearTimeout(timer); reject(signal.reason); }
    signal?.addEventListener("abort", stop, { once: true });
  });
}

async function attempt(fetchImpl, url, init, parse, timeoutMs, isAnswer) {
  const outer = init.signal;
  const controller = new AbortController();
  let timedOut = false;
  const forward = () => controller.abort(outer.reason);
  if (outer?.aborted) controller.abort(outer.reason);
  else outer?.addEventListener("abort", forward, { once: true });
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
  try {
    // The body is read inside the time limit too: a pod can die after sending headers.
    return await parse(await fetchImpl(url, { ...init, signal: controller.signal }));
  } catch (error) {
    if (outer?.aborted) throw error;          // the page cancelled it; never retry
    if (isAnswer(error)) throw error;         // the server answered (4xx/5xx/bad body)
    throw timedOut
      ? new RequestFailure(`The server did not answer within ${Math.round(timeoutMs / 1000)} seconds. Please try again.`, "timeout")
      : new RequestFailure("The server could not be reached. Please check the connection and try again.", "network");
  } finally {
    clearTimeout(timer);
    outer?.removeEventListener("abort", forward);
  }
}

export async function requestWithRetry(fetchImpl, url, init, parse, {
  timeoutMs = GET_TIMEOUT_MS, retryDelayMs = RETRY_DELAY_MS, isAnswer = () => false,
} = {}) {
  if (!isReadOnly(init)) return parse(await fetchImpl(url, init));
  try {
    return await attempt(fetchImpl, url, init, parse, timeoutMs, isAnswer);
  } catch (error) {
    if (!(error instanceof RequestFailure)) throw error;
    await wait(retryDelayMs, init.signal);
    return attempt(fetchImpl, url, init, parse, timeoutMs, isAnswer);
  }
}
