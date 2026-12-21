// Forecast level and colour helpers for the dashboard.

// `levels` are the values where an hour turns Moderate, Busy and Heavy; each problem
// declares its own (problemText.js). Without them the traffic levels apply.
export function trafficState(value, levels = [1800, 3600, 5200]) {
  const [moderate, busy, heavy] = levels;
  if (value >= heavy) return { label: "Heavy", tone: "heavy" };
  if (value >= busy) return { label: "Busy", tone: "busy" };
  if (value >= moderate) return { label: "Moderate", tone: "moderate" };
  return { label: "Light", tone: "light" };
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
