// Runs fn once, wait ms after the last call. cancel() drops a pending call.
export function debounce(fn, wait, timers = globalThis) {
  let timer = null;
  function debounced(...args) {
    if (timer !== null) timers.clearTimeout(timer);
    timer = timers.setTimeout(() => {
      timer = null;
      fn(...args);
    }, wait);
  }
  debounced.cancel = () => {
    if (timer !== null) timers.clearTimeout(timer);
    timer = null;
  };
  return debounced;
}
