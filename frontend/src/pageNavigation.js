export const pages = [
  ["dashboard", "Dashboard"], ["predict", "Prediction"], ["regions", "Regions"],
  ["datasets", "Datasets"], ["models", "Models"], ["training", "Training Monitor"],
  ["quality", "Model Quality"], ["importance", "Feature Importance"], ["drift", "Drift"], ["users", "Users"],
];

export function pageForUser(page, user) {
  const allowed = user?.role === "admin" ? pages.map(([id]) => id).concat("profile") : ["dashboard", "predict", "profile"];
  return allowed.includes(page) ? page : "dashboard";
}

export function rememberedPage(user, storage) {
  if (!user?.id) return "dashboard";
  try { return pageForUser((storage || globalThis.localStorage).getItem(`traffic_page_${user.id}`), user); }
  catch { return "dashboard"; }
}

export function rememberPage(user, page, storage) {
  const next = pageForUser(page, user);
  if (user?.id) {
    try { (storage || globalThis.localStorage).setItem(`traffic_page_${user.id}`, next); }
    catch { /* Navigation remains usable when storage is blocked. */ }
  }
  return next;
}

// Hash routes (#/models) make Back/Forward and shared links work without a server
// route per page; nginx and GitHub Pages only ever serve index.html.
export function pageFromHash(hash) {
  const match = /^#\/?([a-z-]+)\/?$/i.exec(String(hash || "").trim());
  if (!match) return null;
  const id = match[1].toLowerCase();
  return id === "profile" || pages.some(([page]) => page === id) ? id : null;
}

export function hashForPage(page) {
  return `#/${page}`;
}

// The page to open on sign-in: a valid link wins, then the page remembered for this account.
export function initialPage(user, hash, storage) {
  const linked = pageFromHash(hash);
  return linked ? pageForUser(linked, user) : rememberedPage(user, storage);
}

export function pageTitle(page) {
  return page === "profile" ? "Profile" : pages.find(([id]) => id === page)?.[1] || "Dashboard";
}
