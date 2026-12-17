// Traffic level, colour and hour/day label helpers for the dashboard.

export function trafficState(value) {
  if (value >= 5200) return { label: "Heavy", tone: "heavy" };
  if (value >= 3600) return { label: "Busy", tone: "busy" };
  if (value >= 1800) return { label: "Moderate", tone: "moderate" };
  return { label: "Light", tone: "light" };
}

export function formatHour(date) {
  return new Intl.DateTimeFormat("en", { hour: "2-digit", minute: "2-digit" }).format(date);
}

export function isSameHour(left, right) {
  return left.getFullYear() === right.getFullYear()
    && left.getMonth() === right.getMonth()
    && left.getDate() === right.getDate()
    && left.getHours() === right.getHours();
}

export function formatDayLabel(date, index) {
  if (index === 0) return "Today";
  if (index === 1) return "Tomorrow";
  return new Intl.DateTimeFormat("en", { weekday: "short", month: "short", day: "2-digit" }).format(date);
}

export function densityColor(value, maxValue) {
  const ratio = Math.max(0, Math.min(1, maxValue ? value / maxValue : 0));
  const stops = [
    [0, [34, 197, 94]],
    [0.38, [132, 204, 22]],
    [0.58, [250, 204, 21]],
    [0.78, [249, 115, 22]],
    [1, [239, 68, 68]],
  ];
  const upperIndex = stops.findIndex(([stop]) => ratio <= stop);
  const [startStop, startColor] = stops[Math.max(0, upperIndex - 1)];
  const [endStop, endColor] = stops[upperIndex < 0 ? stops.length - 1 : upperIndex];
  const span = Math.max(0.001, endStop - startStop);
  const localRatio = Math.max(0, Math.min(1, (ratio - startStop) / span));
  const [red, green, blue] = startColor.map((channel, index) => (
    Math.round(channel + (endColor[index] - channel) * localRatio)
  ));
  return `rgb(${red}, ${green}, ${blue})`;
}
