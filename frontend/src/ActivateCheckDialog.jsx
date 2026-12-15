import React, { useRef, useState } from "react";
import AppDialog from "./AppDialog.jsx";

// Asked only when the new model is worse, weaker than "same hour last week",
// or could not be compared. Keeping the current model is the default focus.
export default function ActivateCheckDialog({ decision, onConfirm, onClose }) {
  const keepRef = useRef(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function confirm() {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await onConfirm();
      onClose();
    } catch (err) {
      setError(err.message || "The model could not be activated. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  return <AppDialog title={decision.title} role="alertdialog" onClose={onClose} busy={busy}
    initialFocusRef={keepRef}
    footer={<>
      <button ref={keepRef} type="button" className="secondary app-dialog-cancel" disabled={busy} onClick={onClose}>
        Keep current model
      </button>
      <button type="button" className="activate-anyway-button" disabled={busy} onClick={confirm}>
        {busy ? "Activating…" : "Activate anyway"}
      </button>
    </>}>
    {decision.lines.map((line) => <p key={line} className="activate-check-line">{line}</p>)}
    {error && <div className="alert alert-error" role="alert">{error}</div>}
  </AppDialog>;
}
