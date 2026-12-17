import React from "react";

export function StatusBadge({ value }) {
  return <span className={`badge badge-${value}`}>{value ? String(value).replaceAll("_", " ") : "unknown"}</span>;
}

export function Card({ title, subtitle, children, action, className = "" }) {
  return (
    <section className={`card${className ? ` ${className}` : ""}`}>
      <div className="card-header">
        <div className="card-heading">
          <h2>{title}</h2>
          {subtitle && <p className="card-subtitle">{subtitle}</p>}
        </div>
        {action && <div className="card-actions">{action}</div>}
      </div>
      {children}
    </section>
  );
}

// columns: header labels; a column whose label starts with "#" is right-aligned (numbers).
export function Table({ columns, rows, emptyText = "No data yet.", className = "" }) {
  if (!rows.length) return <p className="muted empty-text">{emptyText}</p>;
  const numeric = columns.map((column) => column.startsWith("#"));
  return (
    <div className={`table-wrap${className ? ` ${className}` : ""}`}>
      <table>
        <thead>
          <tr>{columns.map((column, index) => <th key={column} className={numeric[index] ? "num" : undefined}>{numeric[index] ? column.slice(1) : column}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>{row.map((cell, cellIndex) => <td key={cellIndex} className={numeric[cellIndex] ? "num" : undefined}>{cell}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
