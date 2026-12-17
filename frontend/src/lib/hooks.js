import { useEffect, useState } from "react";

// The value, updated only after it has stopped changing for wait ms.
export function useDebouncedValue(value, wait = 400) {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(value), wait);
    return () => window.clearTimeout(timer);
  }, [value, wait]);
  return settled;
}
