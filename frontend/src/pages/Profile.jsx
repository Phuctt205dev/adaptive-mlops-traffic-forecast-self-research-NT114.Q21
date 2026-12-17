import React, { useState } from "react";
import { api } from "../api.js";
import Icon from "../components/Icon.jsx";
import { Card } from "../components/ui.jsx";
import { formatDate } from "../lib/time.js";

export default function ProfilePage({ user, onChangePassword, onProfileUpdated }) {
  const [displayName, setDisplayName] = useState(user.display_name || "");
  const [message, setMessage] = useState("");
  const [messageType, setMessageType] = useState("info");
  const [saving, setSaving] = useState(false);

  async function saveProfile(event) {
    event.preventDefault();
    setMessage("");
    setSaving(true);
    try {
      const updated = await api.updateMe({ display_name: displayName });
      onProfileUpdated(updated);
      setMessageType("success");
      setMessage("Profile updated.");
    } catch (err) {
      setMessageType("error");
      setMessage(err.message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="profile-layout">
      <Card title="User Profile">
        <div className="profile-page">
          <div className="profile-hero">
            <span className="profile-page-avatar"><Icon name="user" /></span>
            <div>
              <h3>{user.display_name || user.email.split("@")[0]}</h3>
              <p className="muted">{user.email}</p>
            </div>
          </div>
          <form className="profile-form" onSubmit={saveProfile}>
            <label>
              Display name
              <input value={displayName} onChange={(event) => setDisplayName(event.target.value)} placeholder="Your name" />
            </label>
            <button disabled={saving}>{saving ? "Saving..." : "Save profile"}</button>
          </form>
          {message && <div className={`alert alert-${messageType}`}>{message}</div>}
          <div className="profile-details">
            <div>
              <span>Role</span>
              <strong>{user.role}</strong>
            </div>
            <div>
              <span>Status</span>
              <strong>{user.is_active ? "Active" : "Inactive"}</strong>
            </div>
            <div>
              <span>Last login</span>
              <strong>{formatDate(user.last_login_at)}</strong>
            </div>
            <div>
              <span>Created</span>
              <strong>{formatDate(user.created_at)}</strong>
            </div>
          </div>
          <button onClick={onChangePassword}>Change password</button>
        </div>
      </Card>
    </div>
  );
}
