import React, { useRef, useState } from "react";
import { api, setStoredToken } from "../api.js";
import AppDialog from "../AppDialog.jsx";

export default function ChangePasswordModal({ onClose }) {
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [message, setMessage] = useState("");
  const [messageType, setMessageType] = useState("info");
  const [loading, setLoading] = useState(false);
  const firstFieldRef = useRef(null);

  async function submit(event) {
    event.preventDefault();
    setMessage("");
    if (newPassword !== confirmPassword) {
      setMessageType("error");
      setMessage("New passwords do not match.");
      return;
    }
    setLoading(true);
    try {
      const result = await api.changePassword({
        current_password: currentPassword,
        new_password: newPassword,
      });
      // The backend revokes every older token on a password change and returns a fresh one.
      if (result?.access_token) setStoredToken(result.access_token);
      setMessageType("success");
      setMessage("Password updated.");
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
    } catch (err) {
      setMessageType("error");
      setMessage(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <AppDialog as="form" onSubmit={submit} title="Change password" eyebrow="Profile" initialFocusRef={firstFieldRef}
      busy={loading} onClose={onClose}
      footer={<>
        <button className="secondary app-dialog-cancel" type="button" disabled={loading} onClick={onClose}>Close</button>
        <button type="submit" disabled={loading || !currentPassword || !newPassword || !confirmPassword}>
          {loading ? "Updating..." : "Update password"}
        </button>
      </>}>
      <div className="form">
        <label>
          Current password
          <input ref={firstFieldRef} type="password" autoComplete="current-password" value={currentPassword}
            onChange={(event) => setCurrentPassword(event.target.value)} />
        </label>
        <label>
          New password
          <input type="password" autoComplete="new-password" value={newPassword} onChange={(event) => setNewPassword(event.target.value)} />
        </label>
        <label>
          Confirm new password
          <input type="password" autoComplete="new-password" value={confirmPassword} onChange={(event) => setConfirmPassword(event.target.value)} />
        </label>
        {message && <div className={`alert alert-${messageType}`} role={messageType === "error" ? "alert" : "status"}>{message}</div>}
      </div>
    </AppDialog>
  );
}
