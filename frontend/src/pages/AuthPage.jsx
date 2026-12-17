import React, { useState } from "react";
import { api, setStoredToken } from "../api.js";
import Icon from "../components/Icon.jsx";

export default function AuthPage({ onLogin, initialError = "" }) {
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("admin@example.com");
  const [password, setPassword] = useState("admin123456");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    try {
      if (mode === "register") {
        await api.register(email, password);
      }
      const result = await api.login(email, password);
      setStoredToken(result.access_token);
      await onLogin();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="auth-page">
      <form className="auth-card" onSubmit={submit}>
        <div className="auth-brand">
          <span className="sidebar-logo" aria-hidden="true"><Icon name="drift" /></span>
          <span className="eyebrow">Adaptive MLOps</span>
        </div>
        <h1>Traffic Management</h1>
        <p className="muted">
          Sign in to manage regions, datasets, models and traffic predictions.
        </p>
        <label>
          Email
          <input type="email" autoComplete="username" value={email} onChange={(event) => setEmail(event.target.value)} />
        </label>
        <label>
          Password
          <input
            type="password"
            autoComplete={mode === "login" ? "current-password" : "new-password"}
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
        </label>
        {(error || initialError) && <div className="alert alert-error" role="alert">{error || initialError}</div>}
        <button disabled={loading}>{loading ? "Working..." : mode === "login" ? "Login" : "Register"}</button>
        <button
          className="link-button"
          type="button"
          onClick={() => setMode(mode === "login" ? "register" : "login")}
        >
          {mode === "login" ? "Create user account" : "Back to login"}
        </button>
      </form>
    </main>
  );
}
