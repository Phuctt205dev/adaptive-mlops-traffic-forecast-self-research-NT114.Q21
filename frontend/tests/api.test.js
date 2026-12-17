import test from "node:test";
import assert from "node:assert/strict";

// api.js reads the token from localStorage; give Node a small one.
const store = new Map();
globalThis.localStorage = {
  getItem: (key) => (store.has(key) ? store.get(key) : null),
  setItem: (key, value) => store.set(key, String(value)),
  removeItem: (key) => store.delete(key),
};

const { api, apiRequest, ApiError, endsSession, getStoredToken, onUnauthorized, parseResponse, setStoredToken, uploadFile } = await import("../src/api.js");

function respond(status, body) {
  return async () => ({ ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(body) });
}

test("an expired token ends the session once and clears it", async () => {
  setStoredToken("old-token");
  const calls = [];
  const stop = onUnauthorized((error) => calls.push(error.status));
  globalThis.fetch = respond(401, { error: { code: "token_expired", message: "Access token has expired." } });
  await assert.rejects(api.users(), (error) => error instanceof ApiError && error.status === 401);
  await assert.rejects(api.users());
  assert.deepEqual(calls, [401]);
  assert.equal(getStoredToken(), "");
  stop();
});

test("a wrong password on sign-in is an error, not an expired session", async () => {
  setStoredToken("token");
  let called = false;
  const stop = onUnauthorized(() => { called = true; });
  globalThis.fetch = respond(401, { error: { message: "Invalid email or password." } });
  await assert.rejects(api.login("a@b.c", "nope"), /Invalid email or password/);
  assert.equal(called, false);
  assert.equal(getStoredToken(), "token");
  stop();
});

test("a disabled account ends the session; other 403 answers do not", () => {
  const disabled = new ApiError("User account is inactive.", 403, { error: { code: "inactive_user" } });
  const forbidden = new ApiError("Admin role is required.", 403, { error: { code: "admin_required" } });
  assert.equal(endsSession(disabled, "/admin/users", "t"), true);
  assert.equal(endsSession(forbidden, "/admin/users", "t"), false);
  assert.equal(endsSession(new ApiError("x", 401, null), "/auth/me", ""), false, "no token, nothing to expire");
  assert.equal(endsSession(new ApiError("x", 500, null), "/auth/me", "t"), false);
});

test("server errors keep their message and status", async () => {
  await assert.rejects(parseResponse({ ok: false, status: 409, text: async () => JSON.stringify({ error: { message: "Region busy." } }) }),
    (error) => error.status === 409 && error.message === "Region busy.");
  await assert.rejects(parseResponse({ ok: false, status: 502, text: async () => "<html>Bad gateway</html>" }),
    (error) => error.status === 502 && /HTTP 502/.test(error.message));
  await assert.rejects(parseResponse({ ok: true, status: 200, text: async () => "<html>" }), /unreadable response/);
  assert.equal(await parseResponse({ ok: true, status: 204, text: async () => "" }), null);
});

test("requests carry the bearer token and JSON content type", async () => {
  setStoredToken("abc");
  let seen;
  globalThis.fetch = async (url, init) => { seen = { url, init }; return respond(200, { ok: true })(); };
  assert.deepEqual(await apiRequest("/auth/me"), { ok: true });
  assert.match(seen.url, /\/api\/v1\/auth\/me$/);
  assert.equal(seen.init.headers.Authorization, "Bearer abc");
  assert.equal(seen.init.headers["Content-Type"], "application/json");
});

class FakeXhr {
  static last = null;
  constructor() { this.upload = {}; this.headers = {}; FakeXhr.last = this; }
  open(method, url) { this.method = method; this.url = url; }
  setRequestHeader(key, value) { this.headers[key] = value; }
  send() { this.sent = true; }
  abort() { this.onabort?.(); }
}

test("an upload can be cancelled and rejects as AbortError", async () => {
  globalThis.XMLHttpRequest = FakeXhr;
  globalThis.FormData = class { append() {} };
  const controller = new AbortController();
  const pending = uploadFile("/admin/regions/r/datasets", { name: "a.csv" }, () => {}, { signal: controller.signal });
  controller.abort();
  await assert.rejects(pending, (error) => error.name === "AbortError");
  await assert.rejects(uploadFile("/x", {}, null, { signal: controller.signal }), (error) => error.name === "AbortError");
});

test("an upload reports progress, times out with a message and ends an expired session", async () => {
  globalThis.XMLHttpRequest = FakeXhr;
  globalThis.FormData = class { append() {} };
  setStoredToken("upload-token");
  const progress = [];
  const done = uploadFile("/x", {}, (value) => progress.push(value), { timeoutMs: 60000 });
  const xhr = FakeXhr.last;
  assert.equal(xhr.headers.Authorization, "Bearer upload-token");
  xhr.upload.onprogress({ lengthComputable: true, loaded: 50, total: 200 });
  xhr.ontimeout();
  await assert.rejects(done, /within 1 minutes/);
  assert.deepEqual(progress, [25]);

  let expired = 0;
  const stop = onUnauthorized(() => { expired += 1; });
  const rejected = uploadFile("/x", {}, null);
  Object.assign(FakeXhr.last, { status: 401, responseText: JSON.stringify({ error: { message: "Invalid access token." } }) });
  FakeXhr.last.onload();
  await assert.rejects(rejected, /Invalid access token/);
  assert.equal(expired, 1);
  assert.equal(getStoredToken(), "");
  stop();
});
