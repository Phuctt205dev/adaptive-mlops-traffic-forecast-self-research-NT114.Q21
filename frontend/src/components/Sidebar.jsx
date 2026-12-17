import React from "react";
import Icon from "./Icon.jsx";

export default function Sidebar({
  user,
  page,
  pages: visiblePages,
  collapsed,
  onToggle,
  onNavigate,
  onLogout,
  onProfile,
}) {
  return (
    <aside className={`sidebar ${collapsed ? "sidebar-collapsed" : ""}`}>
      <div className="sidebar-header">
        {!collapsed && <h1>Traffic Panel</h1>}
        <button className="sidebar-toggle" type="button" onClick={onToggle} aria-label="Toggle sidebar">
          <Icon name="chevron" />
        </button>
      </div>

      <button className={`profile-card ${page === "profile" ? "active" : ""}`} type="button" onClick={onProfile}>
        <span className="profile-avatar"><Icon name="user" /></span>
        {!collapsed && (
          <span className="profile-text">
            <strong>{user.display_name || user.email.split("@")[0]}</strong>
            <small>{user.email}</small>
          </span>
        )}
      </button>

      <nav className="sidebar-nav" aria-label="Main navigation">
        {visiblePages.map(([id, label]) => (
          <button className={page === id ? "active" : ""} key={id} onClick={() => onNavigate(id)} title={label}
            aria-label={label} aria-current={page === id ? "page" : undefined}>
            <Icon name={id} />
            {!collapsed && <span>{label}</span>}
          </button>
        ))}
      </nav>

      <div className="sidebar-footer">
        <button className="logout-button" type="button" onClick={onLogout} title="Logout">
          <Icon name="logout" />
          {!collapsed && <span>Logout</span>}
        </button>
      </div>
    </aside>
  );
}
