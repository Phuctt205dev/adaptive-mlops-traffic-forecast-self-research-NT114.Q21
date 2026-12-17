import test from "node:test";
import assert from "node:assert/strict";
import { hashForPage, initialPage, pageFromHash, pageTitle, rememberPage } from "../src/pageNavigation.js";

function storage() {
  const values = new Map();
  return { getItem: (key) => values.get(key) ?? null, setItem: (key, value) => values.set(key, value) };
}

test("hash routes round-trip for every page", () => {
  for (const page of ["dashboard", "predict", "regions", "datasets", "models", "training", "quality", "importance", "drift", "users", "profile"]) {
    assert.equal(pageFromHash(hashForPage(page)), page);
  }
  assert.equal(pageFromHash("#models"), "models");
  assert.equal(pageFromHash("#/Models/"), "models");
});

test("unknown or malformed hashes are ignored", () => {
  for (const hash of ["", "#", "#/", "#/nope", "#/models/extra", "#/__proto__", null, undefined, "#/<script>"]) {
    assert.equal(pageFromHash(hash), null, String(hash));
  }
});

test("a link wins over the remembered page but never opens an admin page for a user", () => {
  const store = storage();
  const admin = { id: "a", role: "admin" };
  rememberPage(admin, "drift", store);
  assert.equal(initialPage(admin, "#/models", store), "models");
  assert.equal(initialPage(admin, "", store), "drift");
  assert.equal(initialPage(admin, "#/unknown", store), "drift");
  assert.equal(initialPage({ id: "u", role: "user" }, "#/users", store), "dashboard");
  assert.equal(initialPage({ id: "u", role: "user" }, "#/predict", store), "predict");
});

test("page titles", () => {
  assert.equal(pageTitle("training"), "Training Monitor");
  assert.equal(pageTitle("profile"), "Profile");
  assert.equal(pageTitle("missing"), "Dashboard");
});
