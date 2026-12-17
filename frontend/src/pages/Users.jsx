import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import AppDialog from "../AppDialog.jsx";
import { Card, StatusBadge, Table } from "../components/ui.jsx";
import { formatDate } from "../lib/time.js";

// Changes that take access away (demote to user, disable) are confirmed first.
// An admin cannot demote or disable their own account here: doing it by mistake would
// lock them out, and the server would otherwise only refuse it for the last admin.
function describeChange(user, patch) {
  if ("role" in patch) {
    return patch.role === "admin"
      ? { title: "Make this user an admin?", verb: "Make admin", danger: false,
        text: "Admins can manage regions, datasets, models, drift settings and other users." }
      : { title: "Remove admin rights?", verb: "Make user", danger: true,
        text: "This person keeps their account but can only see the dashboard and predictions." };
  }
  return patch.is_active
    ? { title: "Enable this account?", verb: "Enable", danger: false, text: "The person can sign in again." }
    : { title: "Disable this account?", verb: "Disable", danger: true,
      text: "The person is signed out on their next request and cannot sign in until the account is enabled again." };
}

export default function UserManager({ currentUser }) {
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState(null);
  const [busy, setBusy] = useState(false);
  const [dialogError, setDialogError] = useState("");

  async function refresh(options) {
    const data = await api.users(options);
    setUsers(data.items || []);
  }

  useEffect(() => {
    const controller = new AbortController();
    refresh({ signal: controller.signal })
      .catch((err) => { if (!controller.signal.aborted) setMessage(err.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, []);

  async function confirmChange() {
    const { user, patch } = pending;
    setBusy(true);
    setDialogError("");
    try {
      await api.updateUser(user.id, patch);
    } catch (err) {
      setDialogError(`Could not update ${user.email}: ${err.message}`);
      setBusy(false);
      return;
    }
    setBusy(false);
    setPending(null);
    setMessage("");
    try {
      await refresh();
    } catch (err) {
      setMessage(`The change was saved, but the user list could not be refreshed: ${err.message}`);
    }
  }

  function ask(user, patch) {
    setDialogError("");
    setPending({ user, patch, ...describeChange(user, patch) });
  }

  const selfNote = "You cannot change your own role or disable your own account.";
  return (
    <Card title="Users" subtitle={users.length ? `${users.length} account${users.length === 1 ? "" : "s"}` : undefined}>
      {message && <div className="alert alert-error" role="alert">{message}</div>}
      <Table
        columns={["Email", "Role", "Status", "Last login", "Actions"]}
        emptyText={loading ? "Loading users…" : "No users yet."}
        rows={users.map((user) => {
          const self = user.id === currentUser?.id;
          return [
            <span className="cell-file">{user.email}{self && <span className="you-tag">You</span>}</span>,
            <StatusBadge value={user.role} />,
            <StatusBadge value={user.is_active ? "active" : "inactive"} />,
            formatDate(user.last_login_at),
            <div className="row-actions">
              <button type="button" className="secondary compact-button" disabled={self} title={self ? selfNote : undefined}
                onClick={() => ask(user, { role: user.role === "admin" ? "user" : "admin" })}>
                {user.role === "admin" ? "Make user" : "Make admin"}
              </button>
              <button type="button" className={`compact-button ${user.is_active ? "danger" : "secondary"}`} disabled={self}
                title={self ? selfNote : undefined} onClick={() => ask(user, { is_active: !user.is_active })}>
                {user.is_active ? "Disable" : "Enable"}
              </button>
            </div>,
          ];
        })}
      />
      {pending && (
        <AppDialog title={pending.title} description={pending.text} role="alertdialog" tone={pending.danger ? "danger" : "default"} eyebrow="Access change"
          busy={busy} onClose={() => setPending(null)}
          footer={<>
            <button type="button" className="secondary app-dialog-cancel" disabled={busy} onClick={() => setPending(null)}>Cancel</button>
            <button type="button" className={pending.danger ? "app-dialog-danger-button" : undefined} disabled={busy} onClick={confirmChange}>
              {busy ? "Saving…" : pending.verb}
            </button>
          </>}>
          <div className="app-dialog-subject"><strong>{pending.user.email}</strong></div>
          {dialogError && <div className="alert alert-error" role="alert">{dialogError}</div>}
        </AppDialog>
      )}
    </Card>
  );
}
