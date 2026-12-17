import React from "react";
import Icon from "./Icon.jsx";

// Desktop: a fixed column that can collapse to icons. Below 980px it becomes a slim
// bar; the menu button opens the navigation as a drop-down sheet.
export default function Sidebar({
  user,
  page,
  pages: visiblePages,
  collapsed,
  mobileOpen = false,
  onToggle,
  onMobileToggle,
  onNavigate,
  onLogout,
  onProfile,
}) {
  const showLabels = !collapsed || mobileOpen;
  return (
    <aside className={`sidebar${collapsed ? " sidebar-collapsed" : ""}${mobileOpen ? " sidebar-mobile-open" : ""}`}>
      <div className="sidebar-header">
        <span className="sidebar-brand">
          <span className="sidebar-logo" aria-hidden="true"><Icon name="drift" /></span>
          {showLabels && <span className="sidebar-title">Traffic Panel</span>}
        </span>
        <button className="sidebar-toggle" type="button" onClick={onToggle} aria-label="Toggle sidebar" title="Collapse sidebar">
          <Icon name="chevron" />
        </button>
        <button className="sidebar-menu-button" type="button" onClick={onMobileToggle} aria-expanded={mobileOpen}
          aria-controls="main-navigation" aria-label={mobileOpen ? "Close menu" : "Open menu"}>
          <Icon name={mobileOpen ? "close" : "menu"} />
        </button>
      </div>

      <div className="sidebar-body">
        <button className={`profile-card ${page === "profile" ? "active" : ""}`} type="button" onClick={onProfile}
          title={collapsed ? user.email : undefined} aria-current={page === "profile" ? "page" : undefined}>
          <span className="profile-avatar"><Icon name="user" /></span>
          {showLabels && (
            <span className="profile-text">
              <strong>{user.display_name || user.email.split("@")[0]}</strong>
              <small>{user.email}</small>
            </span>
          )}
        </button>

        <nav className="sidebar-nav" id="main-navigation" aria-label="Main navigation">
          {visiblePages.map(([id, label]) => (
            <button className={page === id ? "active" : ""} key={id} onClick={() => onNavigate(id)} title={label}
              aria-label={label} aria-current={page === id ? "page" : undefined}>
              <Icon name={id} />
              {showLabels && <span>{label}</span>}
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <button className="logout-button" type="button" onClick={onLogout} title="Logout">
            <Icon name="logout" />
            {showLabels && <span>Logout</span>}
          </button>
        </div>
      </div>
    </aside>
  );
}
