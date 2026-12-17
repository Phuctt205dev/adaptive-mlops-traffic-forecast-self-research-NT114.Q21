import React, { useState } from "react";
import { api } from "../api.js";
import Icon from "../components/Icon.jsx";
import { Card, StatusBadge } from "../components/ui.jsx";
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
    <div className="grid two profile-layout">
      <Card title="Profile">
        <div className="profile-hero">
          <span className="profile-page-avatar"><Icon name="user" size={22} /></span>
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
          <button disabled={saving}>{saving ? "Saving…" : "Save"}</button>
        </form>
        {message && <div className={`alert alert-${messageType}`} role="status">{message}</div>}
      </Card>
      <Card title="Account" action={<button type="button" className="secondary compact-button" onClick={onChangePassword}>Change password</button>}>
        <dl className="profile-details">
          <div>
            <dt>Role</dt>
            <dd><StatusBadge value={user.role} /></dd>
          </div>
          <div>
            <dt>Status</dt>
            <dd>{user.is_active ? "Active" : "Inactive"}</dd>
          </div>
          <div>
            <dt>Last login</dt>
            <dd>{formatDate(user.last_login_at)}</dd>
          </div>
          <div>
            <dt>Created</dt>
            <dd>{formatDate(user.created_at)}</dd>
          </div>
        </dl>
      </Card>
    </div>
  );
}
