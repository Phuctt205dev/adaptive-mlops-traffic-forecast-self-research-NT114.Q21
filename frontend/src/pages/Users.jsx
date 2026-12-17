import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import { Card, StatusBadge, Table } from "../components/ui.jsx";
import { formatDate } from "../lib/time.js";

export default function UserManager() {
  const [users, setUsers] = useState([]);
  const [message, setMessage] = useState("");

  async function refresh() {
    const data = await api.users();
    setUsers(data.items || []);
  }

  useEffect(() => {
    refresh().catch((err) => setMessage(err.message));
  }, []);

  async function update(user, patch) {
    setMessage("");
    try {
      await api.updateUser(user.id, patch);
    } catch (err) {
      setMessage(`Could not update ${user.email}: ${err.message}`);
      return;
    }
    try {
      await refresh();
    } catch (err) {
      setMessage(`The change was saved, but the user list could not be refreshed: ${err.message}`);
    }
  }

  return (
    <Card title="User Management">
      {message && <div className="error">{message}</div>}
      <Table
        columns={["Email", "Role", "Active", "Last Login", "Actions"]}
        rows={users.map((user) => [
          user.email,
          <StatusBadge value={user.role} />,
          user.is_active ? "yes" : "no",
          formatDate(user.last_login_at),
          <div className="row-actions">
            <button onClick={() => update(user, { role: user.role === "admin" ? "user" : "admin" })}>Toggle role</button>
            <button onClick={() => update(user, { is_active: !user.is_active })}>{user.is_active ? "Disable" : "Enable"}</button>
          </div>,
        ])}
      />
    </Card>
  );
}
