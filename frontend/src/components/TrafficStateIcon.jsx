import React from "react";

export default function TrafficStateIcon({ tone }) {
  const cars = { light: 1, moderate: 2, busy: 3, heavy: 4 }[tone] || 1;
  const common = {
    viewBox: "0 0 64 42",
    role: "img",
    "aria-hidden": "true",
    className: `traffic-state-icon traffic-state-icon-${tone}`,
  };

  return (
    <svg {...common}>
      {Array.from({ length: cars }).map((_, index) => {
        const x = 8 + index * 13;
        const y = index % 2 === 0 ? 16 : 6;
        return (
          <g className="traffic-car" key={index} transform={`translate(${x} ${y})`}>
            <path d="M3 12h18l-2-6H5l-2 6Z" />
            <path d="M7 6l2-3h6l2 3" />
            <circle cx="7" cy="15" r="2" />
            <circle cx="17" cy="15" r="2" />
          </g>
        );
      })}
    </svg>
  );
}
