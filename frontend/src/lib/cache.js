// A small in-memory cache shared by pages that show the same report again on the next
// visit (Model Quality, Feature Importance, Dashboard). It lives only as long as the tab;
// a manual Refresh replaces the entry. The oldest entry goes first when it is full.
export function createMemoryCache({ maxEntries = 30, now = () => Date.now() } = {}) {
  const entries = new Map();
  return {
    get(key, maxAgeMs = Infinity) {
      const entry = entries.get(key);
      if (!entry) return undefined;
      if (now() - entry.savedAt > maxAgeMs) {
        entries.delete(key);
        return undefined;
      }
      return entry.value;
    },
    set(key, value) {
      entries.delete(key);
      entries.set(key, { value, savedAt: now() });
      while (entries.size > maxEntries) entries.delete(entries.keys().next().value);
      return value;
    },
    delete(key) {
      entries.delete(key);
    },
    clear() {
      entries.clear();
    },
    get size() {
      return entries.size;
    },
  };
}

// One cache for the whole app; cleared on sign-out so another account never sees it.
export const reportCache = createMemoryCache();
