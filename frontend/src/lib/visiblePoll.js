// Repeats task() while the tab is visible. The next run is scheduled only after the
// previous one has finished (no overlapping requests), the chain pauses while the tab
// is hidden and runs at once when it becomes visible again.
// delay may be a number or a function of the last result. Returns stop().
export function startVisiblePoll(task, delay, { doc = globalThis.document, timers = globalThis, immediate = false } = {}) {
  let stopped = false;
  let running = false;
  let timer = null;
  const hidden = () => Boolean(doc?.hidden);

  function schedule(result) {
    if (stopped || hidden()) return;
    const wait = typeof delay === "function" ? delay(result) : delay;
    if (wait == null || wait < 0) return;
    timer = timers.setTimeout(run, wait);
  }

  async function run() {
    timer = null;
    if (stopped || running || hidden()) return;
    running = true;
    let result;
    try {
      result = await task();
    } catch {
      result = undefined;
    } finally {
      running = false;
    }
    schedule(result);
  }

  function onVisibility() {
    if (stopped) return;
    if (timer !== null) timers.clearTimeout(timer);
    timer = null;
    if (!hidden()) run();
  }

  doc?.addEventListener?.("visibilitychange", onVisibility);
  if (immediate) run(); else schedule();
  return function stop() {
    stopped = true;
    if (timer !== null) timers.clearTimeout(timer);
    timer = null;
    doc?.removeEventListener?.("visibilitychange", onVisibility);
  };
}
