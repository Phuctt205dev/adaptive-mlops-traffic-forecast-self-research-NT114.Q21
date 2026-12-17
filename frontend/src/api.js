import { apiErrorMessage } from "./apiErrors.js";
import { requestWithRetry } from "./requestRetry.js";

function defaultApiBaseUrl() {
  if (globalThis.window?.location?.port === "30073") {
    return "http://localhost:30080/api/v1";
  }
  return "http://localhost:8000/api/v1";
}

const API_BASE_URL = import.meta.env?.VITE_API_BASE_URL || defaultApiBaseUrl();

function isNgrokUrl(url) {
  try {
    const hostname = new URL(url, globalThis.window?.location?.href || "http://localhost/").hostname;
    return hostname.endsWith(".ngrok-free.app") || hostname.endsWith(".ngrok-free.dev");
  } catch {
    return false;
  }
}

const IS_NGROK_API = isNgrokUrl(API_BASE_URL);

export class ApiError extends Error {
  constructor(message, status, payload) {
    super(message);
    this.status = status;
    this.payload = payload;
  }
}

export function getStoredToken() {
  try { return globalThis.localStorage?.getItem("traffic_token") || ""; }
  catch { return ""; }
}

export function setStoredToken(token) {
  try {
    if (token) globalThis.localStorage?.setItem("traffic_token", token);
    else globalThis.localStorage?.removeItem("traffic_token");
  } catch { /* The session then lasts only for this page. */ }
}

// A signed-in request answered 401 means the token expired or was revoked; a 403
// "inactive_user" means the account was disabled. Either way the session is over.
// Login and registration answer 401 for a wrong password, which is not an expiry.
export const SESSION_EXPIRED_MESSAGE = "Session expired, please sign in again.";
const SIGN_IN_PATHS = ["/auth/login", "/auth/register"];
let unauthorizedHandler = null;

export function onUnauthorized(handler) {
  unauthorizedHandler = handler;
  return () => { if (unauthorizedHandler === handler) unauthorizedHandler = null; };
}

export function endsSession(error, path, token) {
  if (!token || !(error instanceof ApiError) || SIGN_IN_PATHS.some((prefix) => path.startsWith(prefix))) return false;
  return error.status === 401 || (error.status === 403 && error.payload?.error?.code === "inactive_user");
}

// Called once per expired token: later requests that fail with the same token are ignored.
function reportUnauthorized(error, path, token) {
  if (!endsSession(error, path, token) || getStoredToken() !== token) return;
  setStoredToken("");
  unauthorizedHandler?.(error);
}

export async function parseResponse(response) {
  const text = await response.text();
  let payload = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      // A gateway error page is not JSON; fall back to the status below.
      if (response.ok) {
        throw new ApiError("The server returned an unreadable response.", response.status, null);
      }
    }
  }
  if (!response.ok) {
    throw new ApiError(apiErrorMessage(payload, response.status), response.status, payload);
  }
  return payload;
}

// Read-only requests give up after a time limit and are sent once more on a
// network failure (requestRetry.js); writes are sent exactly once.
export async function apiRequest(path, { timeoutMs, ...options } = {}) {
  const token = getStoredToken();
  const headers = {
    ...(options.body instanceof FormData
      ? {}
      : { "Content-Type": "application/json" }),
    ...(IS_NGROK_API ? { "ngrok-skip-browser-warning": "true" } : {}),
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...(options.headers || {}),
  };
  try {
    return await requestWithRetry((url, init) => globalThis.fetch(url, init), `${API_BASE_URL}${path}`, { ...options, headers },
      parseResponse, { ...(timeoutMs ? { timeoutMs } : {}), isAnswer: (error) => error instanceof ApiError });
  } catch (error) {
    reportUnauthorized(error, path, token);
    throw error;
  }
}

export const UPLOAD_TIMEOUT_MS = 15 * 60 * 1000;

function abortError(message) {
  const error = new ApiError(message, 0, null);
  error.name = "AbortError";
  return error;
}

// fetch cannot report upload progress, so a file upload uses XMLHttpRequest with the same
// headers and error handling as apiRequest. onProgress gets 0-100 while the file is sent.
// signal cancels the upload (the Cancel button); a cancelled upload rejects with name "AbortError".
export function uploadFile(path, file, onProgress, { signal, timeoutMs = UPLOAD_TIMEOUT_MS } = {}) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(abortError("The upload was cancelled.")); return; }
    const body = new FormData();
    body.append("file", file);
    const request = new XMLHttpRequest();
    request.open("POST", `${API_BASE_URL}${path}`);
    request.timeout = timeoutMs;
    const token = getStoredToken();
    if (IS_NGROK_API) request.setRequestHeader("ngrok-skip-browser-warning", "true");
    if (token) request.setRequestHeader("Authorization", `Bearer ${token}`);
    const cancel = () => request.abort();
    signal?.addEventListener("abort", cancel, { once: true });
    const settle = (fn, value) => { signal?.removeEventListener("abort", cancel); fn(value); };
    request.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(Math.round((event.loaded / event.total) * 100));
    };
    request.onerror = () => settle(reject, new ApiError("The file could not be sent. Check the connection and try again.", 0, null));
    request.onabort = () => settle(reject, abortError("The upload was cancelled."));
    request.ontimeout = () => settle(reject, new ApiError(
      `The server did not finish receiving the file within ${Math.round(timeoutMs / 60000)} minutes. Please try again.`, 0, null));
    request.onload = () => {
      const response = {
        ok: request.status >= 200 && request.status < 300,
        status: request.status,
        text: async () => request.responseText,
      };
      parseResponse(response).then((value) => settle(resolve, value), (error) => {
        reportUnauthorized(error, path, token);
        settle(reject, error);
      });
    };
    request.send(body);
  });
}

export const api = {
  login: (email, password) =>
    apiRequest("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  register: (email, password) =>
    apiRequest("/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  me: () => apiRequest("/auth/me"),
  updateMe: (payload) =>
    apiRequest("/auth/me", {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  changePassword: (payload) =>
    apiRequest("/auth/password", {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  users: (options = {}) => apiRequest("/admin/users?page_size=100", options),
  updateUser: (id, payload) =>
    apiRequest(`/admin/users/${id}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  publicRegions: () => apiRequest("/regions?page_size=100"),
  adminRegions: () => apiRequest("/admin/regions?page_size=100&include_inactive=true"),
  createRegion: (payload) =>
    apiRequest("/admin/regions", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  lookupRegion: (query) =>
    apiRequest(`/admin/regions/lookup?q=${encodeURIComponent(query)}`),
  updateRegion: (id, payload) =>
    apiRequest(`/admin/regions/${id}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteRegion: (id) =>
    apiRequest(`/admin/regions/${id}`, {
      method: "DELETE",
    }),
  cleanupStatus: (kind, id, options = {}) =>
    apiRequest(`/admin/${kind === "region" ? "regions" : "model-versions"}/${id}/cleanup-status`, options),
  deleteCleanupItem: (kind, id, options = {}) =>
    apiRequest(`/admin/${kind === "region" ? "regions" : "model-versions"}/${id}`, { ...options, method: "DELETE" }),
  datasets: (regionId) =>
    apiRequest(`/admin/regions/${regionId}/datasets?page_size=100`),
  dataset: (datasetId) => apiRequest(`/admin/datasets/${datasetId}`),
  checkDataset: (regionId, file, onProgress, options) =>
    uploadFile(`/admin/regions/${regionId}/datasets/check`, file, onProgress, options),
  uploadDataset: (regionId, file, onProgress, options) =>
    uploadFile(`/admin/regions/${regionId}/datasets`, file, onProgress, options),
  trainDataset: (datasetId, payload) =>
    apiRequest(`/admin/datasets/${datasetId}/training-runs`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  trainingRun: (trainingRunId) =>
    apiRequest(`/admin/training-runs/${trainingRunId}`),
  trainingCapabilities: (options = {}) => apiRequest('/admin/training-monitor/capabilities', options),
  trainingMonitor: (regionId, options = {}) => apiRequest(`/admin/regions/${regionId}/training-monitor`, options),
  dismissTrainingError: (runId) => apiRequest(`/admin/training-monitor/${runId}/dismiss`, { method: 'POST' }),
  cancelTrainingRun: (runId) => apiRequest(`/admin/training-monitor/${runId}/cancel`, { method: 'POST' }),
  retryTrainingRun: (runId, backend, requestId) => apiRequest(`/admin/training-monitor/${runId}/retry`, {
    method: 'POST', body: JSON.stringify({ training_backend: backend, request_id: requestId }),
  }),
  modelVersion: (modelVersionId) =>
    apiRequest(`/admin/model-versions/${modelVersionId}`),
  modelVersions: (regionId) =>
    apiRequest(`/admin/regions/${regionId}/model-versions?page_size=100`),
  modelQuality: (regionId, { modelVersionId, hours = 168 } = {}, options = {}) => {
    const params = new URLSearchParams({ window: "recent", mode: "reference", hours: String(hours) });
    if (modelVersionId) params.set("model_version_id", modelVersionId);
    return apiRequest(`/admin/regions/${regionId}/model-quality?${params.toString()}`, { timeoutMs: 60000, ...options });
  },
  featureImportance: (regionId, modelVersionId, options = {}) =>
    apiRequest(`/admin/regions/${regionId}/feature-importance${modelVersionId ? `?model_version_id=${encodeURIComponent(modelVersionId)}` : ""}`, options),
  driftRetrainPlan: (regionId, payload = {}) => {
    const params = new URLSearchParams();
    if (payload.currentEnd) {
      params.set("current_end", payload.currentEnd);
    }
    const suffix = params.toString() ? `?${params.toString()}` : "";
    return apiRequest(`/admin/regions/${regionId}/drift-retrain-plan${suffix}`);
  },
  driftChecks: (regionId, options = {}) =>
    apiRequest(`/admin/regions/${regionId}/drift-checks?limit=10`, options),
  driftSettings: (regionId, options = {}) =>
    apiRequest(`/admin/regions/${regionId}/drift-settings`, options),
  updateDriftSettings: (regionId, autoRetrain) =>
    apiRequest(`/admin/regions/${regionId}/drift-settings`, {
      method: "PATCH",
      body: JSON.stringify({ auto_retrain: autoRetrain }),
    }),
  deleteDriftCheck: (regionId, checkId) =>
    apiRequest(`/admin/regions/${regionId}/drift-checks/${checkId}`, {
      method: "DELETE",
    }),
  runDriftCheck: (regionId, payload = {}) => {
    const params = new URLSearchParams({
      auto_retrain: payload.autoRetrain ? "true" : "false",
      force_retrain: payload.forceRetrain ? "true" : "false",
    });
    if (payload.currentEnd) {
      params.set("current_end", payload.currentEnd);
    }
    return apiRequest(`/admin/regions/${regionId}/drift-checks/run?${params.toString()}`, {
      method: "POST",
    });
  },
  compareModel: (modelVersionId) =>
    apiRequest(`/admin/model-versions/${modelVersionId}/comparison`, { timeoutMs: 60000 }),
  activateModel: (modelVersionId) =>
    apiRequest(`/admin/model-versions/${modelVersionId}/activate`, {
      method: "POST",
    }),
  deleteModel: (modelVersionId) =>
    apiRequest(`/admin/model-versions/${modelVersionId}`, {
      method: "DELETE",
    }),
  predict: (regionId, payload) =>
    apiRequest(`/regions/${regionId}/predictions`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  predictionWindow: (regionId, options = {}) =>
    apiRequest(`/regions/${regionId}/prediction-window`, options),
  forecastDashboard: (regionId, options = {}) =>
    apiRequest(`/regions/${regionId}/forecast-dashboard`, options),
};
