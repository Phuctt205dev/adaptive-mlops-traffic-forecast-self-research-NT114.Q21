import React, { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, getStoredToken, onUnauthorized, SESSION_EXPIRED_MESSAGE, setStoredToken } from "./api.js";
import { hashForPage, initialPage, pageForUser, pageFromHash, pages, pageTitle, rememberPage } from "./pageNavigation.js";
import { createRequestGate, isScopeLoaded, itemsForRegion, scopedItems } from "./regionScope.js";
import { reportCache } from "./lib/cache.js";
import Sidebar from "./components/Sidebar.jsx";
import RegionDropdown from "./components/RegionDropdown.jsx";
import AuthPage from "./pages/AuthPage.jsx";

// Each page is its own chunk, downloaded the first time it is opened.
const Dashboard = lazy(() => import("./pages/Dashboard.jsx"));
const PredictionPage = lazy(() => import("./pages/Prediction.jsx"));
const RegionManager = lazy(() => import("./pages/Regions.jsx"));
const DatasetManager = lazy(() => import("./pages/Datasets.jsx"));
const ModelManager = lazy(() => import("./pages/Models.jsx"));
const ModelQualityPanel = lazy(() => import("./ModelQualityPanel.jsx"));
const FeatureImportancePanel = lazy(() => import("./FeatureImportancePanel.jsx"));
const TrainingMonitor = lazy(() => import("./TrainingMonitor.jsx"));
const DriftMonitor = lazy(() => import("./pages/Drift.jsx"));
const UserManager = lazy(() => import("./pages/Users.jsx"));
const ProfilePage = lazy(() => import("./pages/Profile.jsx"));
const ChangePasswordModal = lazy(() => import("./components/ChangePasswordModal.jsx"));

const EMPTY_SCOPE = { regionId: "", items: [] };

function rememberedRegion(userId) {
  try { return localStorage.getItem(`traffic_region_${userId}`) || ""; }
  catch { return ""; }
}

function setHash(page, replace = false) {
  const hash = hashForPage(page);
  if (window.location.hash === hash) return;
  if (replace) window.history.replaceState(window.history.state, "", hash);
  else window.location.hash = hash;
}

function PageFallback() {
  return <div className="page-loading" role="status"><span className="spinner" aria-hidden="true" />Loading…</div>;
}

export default function App() {
  const [user, setUser] = useState(null);
  const [page, setPage] = useState("dashboard");
  const [regions, setRegions] = useState([]);
  const [selectedRegionId, setSelectedRegionId] = useState("");
  // Rows are stored together with the region they were loaded for, so a slow
  // response from the previous region can never appear under the new one.
  const [datasetScope, setDatasetScope] = useState(EMPTY_SCOPE);
  const [modelScope, setModelScope] = useState(EMPTY_SCOPE);
  const [error, setError] = useState("");
  const [regionsError, setRegionsError] = useState("");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [showPasswordModal, setShowPasswordModal] = useState(false);
  // Only the open page is mounted. A page with unfinished work (a file being checked or
  // saved, a drift check running) asks to stay mounted, hidden, until the work is done.
  const [keepAlive, setKeepAlive] = useState({});
  const pageRef = useRef(page);
  pageRef.current = page;

  const selectedRegion = useMemo(
    () => regions.find((region) => region.id === selectedRegionId) || regions[0],
    [regions, selectedRegionId],
  );
  const datasets = scopedItems(datasetScope, selectedRegion?.id);
  const models = scopedItems(modelScope, selectedRegion?.id);
  const isAdmin = user?.role === "admin";
  const datasetsLoading = isAdmin && Boolean(selectedRegion) && !isScopeLoaded(datasetScope, selectedRegion.id);
  const modelsLoading = isAdmin && Boolean(selectedRegion) && !isScopeLoaded(modelScope, selectedRegion.id);
  // Async callbacks may run after a re-render; the refs always hold the latest choice.
  const selectedRegionIdRef = useRef("");
  const userRef = useRef(null);
  selectedRegionIdRef.current = selectedRegion?.id || "";
  userRef.current = user;
  const datasetGate = useRef(createRequestGate());
  const modelGate = useRef(createRequestGate());

  const endSession = useCallback((message = "") => {
    setStoredToken("");
    datasetGate.current.invalidate();
    modelGate.current.invalidate();
    reportCache.clear();
    setDatasetScope(EMPTY_SCOPE);
    setModelScope(EMPTY_SCOPE);
    setKeepAlive({});
    setShowPasswordModal(false);
    setMobileNavOpen(false);
    setRegions([]);
    setUser(null);
    setPage("dashboard");
    setError(message);
  }, []);

  // Any request answered "token expired" (or "account disabled") signs the user out.
  useEffect(() => onUnauthorized(() => endSession(SESSION_EXPIRED_MESSAGE)), [endSession]);

  const refreshRegions = useCallback(async (currentUser = userRef.current) => {
    const data = currentUser?.role === "admin" ? await api.adminRegions() : await api.publicRegions();
    const items = data.items || [];
    setRegions(items);
    if (!items.length) {
      setSelectedRegionId("");
      datasetGate.current.invalidate();
      modelGate.current.invalidate();
      setDatasetScope(EMPTY_SCOPE);
      setModelScope(EMPTY_SCOPE);
      return;
    }
    const savedRegionId = rememberedRegion(currentUser.id);
    setSelectedRegionId((currentId) => (
      items.find((region) => region.id === savedRegionId)?.id
        || (currentUser.id === userRef.current?.id && items.find((region) => region.id === currentId)?.id)
        || items[0].id
    ));
  }, []);
  const refreshRegionsForUser = useCallback(() => refreshRegions(userRef.current), [refreshRegions]);

  // Always load the region that is selected *now*, even when called from a handler
  // created before the admin switched regions. Stable identities, so effects and polls
  // that depend on them are not torn down on every render.
  const refreshDatasets = useCallback(async () => {
    const regionId = selectedRegionIdRef.current;
    const token = datasetGate.current.begin();
    if (!regionId || userRef.current?.role !== "admin") {
      setDatasetScope({ regionId, items: [] });
      return;
    }
    const data = await api.datasets(regionId);
    if (datasetGate.current.isCurrent(token) && selectedRegionIdRef.current === regionId) {
      setDatasetScope({ regionId, items: itemsForRegion(data.items, regionId) });
    }
  }, []);

  const refreshModels = useCallback(async () => {
    const regionId = selectedRegionIdRef.current;
    const token = modelGate.current.begin();
    if (!regionId || userRef.current?.role !== "admin") {
      setModelScope({ regionId, items: [] });
      return;
    }
    const data = await api.modelVersions(regionId);
    if (modelGate.current.isCurrent(token) && selectedRegionIdRef.current === regionId) {
      setModelScope({ regionId, items: itemsForRegion(data.items, regionId) });
    }
  }, []);

  // Pages load their list when they open; a failed load shows an empty list for this
  // region only if it is still selected.
  const loadDatasets = useCallback(() => {
    const regionId = selectedRegionIdRef.current;
    return refreshDatasets().catch(() => {
      if (selectedRegionIdRef.current === regionId) setDatasetScope({ regionId, items: [] });
    });
  }, [refreshDatasets]);
  const loadModels = useCallback(() => {
    const regionId = selectedRegionIdRef.current;
    return refreshModels().catch(() => {
      if (selectedRegionIdRef.current === regionId) setModelScope({ regionId, items: [] });
    });
  }, [refreshModels]);

  function selectRegion(regionId) {
    setSelectedRegionId(regionId);
    try { localStorage.setItem(`traffic_region_${user.id}`, regionId); }
    catch { /* Region selection still works when browser storage is unavailable. */ }
  }

  function navigate(nextPage) {
    const target = rememberPage(user, nextPage);
    setPage(target);
    setMobileNavOpen(false);
    setHash(target);
  }

  // Back/Forward and edited links: follow the hash, but only to pages this role may open.
  useEffect(() => {
    if (!user) return undefined;
    function followHash() {
      const linked = pageFromHash(window.location.hash);
      const allowed = linked ? pageForUser(linked, userRef.current) : null;
      if (!allowed) {
        setHash(pageRef.current, true);
        return;
      }
      setPage(rememberPage(userRef.current, allowed));
      if (allowed !== linked) setHash(allowed, true);
    }
    window.addEventListener("hashchange", followHash);
    return () => window.removeEventListener("hashchange", followHash);
  }, [user?.id, user?.role]);

  async function loadMe() {
    const current = await api.me();
    const first = initialPage(current, window.location.hash);
    setPage(rememberPage(current, first));
    setHash(first, true);
    setUser(current);
    return current;
  }

  // Only an authentication failure ends the session. A temporary problem while
  // loading the region list keeps the user signed in and offers a retry.
  async function loadRegions(current) {
    setRegionsError("");
    try {
      await refreshRegions(current);
    } catch (err) {
      setRegionsError(err.message || "The region list could not be loaded.");
    }
  }

  async function bootstrap() {
    setError("");
    setRegionsError("");
    let current;
    try {
      current = await loadMe();
    } catch (err) {
      const expired = err instanceof ApiError && (err.status === 401 || err.status === 403);
      if (expired) setStoredToken("");
      setUser(null);
      setError(expired ? SESSION_EXPIRED_MESSAGE : `Could not sign you in right now: ${err.message}`);
      return;
    }
    await loadRegions(current);
  }

  useEffect(() => {
    if (getStoredToken()) bootstrap();
  }, []);

  const keepPage = useCallback((id, keep) => {
    setKeepAlive((current) => (Boolean(current[id]) === keep ? current : { ...current, [id]: keep }));
  }, []);
  const keepDatasets = useCallback((keep) => keepPage("datasets", keep), [keepPage]);
  const keepDrift = useCallback((keep) => keepPage("drift", keep), [keepPage]);

  if (!user) return <AuthPage onLogin={bootstrap} initialError={error} />;

  const visiblePages = pages.filter(([id]) => user.role === "admin" || ["dashboard", "predict"].includes(id));
  const pageIds = [...visiblePages.map(([id]) => id), "profile"];
  const mountedPages = pageIds.filter((id) => id === page || keepAlive[id]);

  function renderPage(id, active) {
    switch (id) {
      case "dashboard":
        return <Dashboard selectedRegion={selectedRegion} />;
      case "predict":
        return <PredictionPage selectedRegion={selectedRegion} />;
      case "regions":
        return <RegionManager userId={user.id} regions={regions} selectedRegion={selectedRegion} refresh={refreshRegionsForUser} />;
      case "datasets":
        return (
          <DatasetManager
            active={active}
            selectedRegion={selectedRegion}
            datasets={datasets}
            datasetsLoading={datasetsLoading}
            loadDatasets={loadDatasets}
            refreshDatasets={refreshDatasets}
            refreshModels={refreshModels}
            refreshRegions={refreshRegionsForUser}
            onKeepAlive={keepDatasets}
          />
        );
      case "models":
        return (
          <ModelManager userId={user.id} selectedRegion={selectedRegion} models={models} modelsLoading={modelsLoading}
            loadModels={loadModels} refreshModels={refreshModels} refreshRegions={refreshRegionsForUser} />
        );
      case "quality":
        return <ModelQualityPanel region={selectedRegion} enabled={active} />;
      case "importance":
        return <FeatureImportancePanel region={selectedRegion} enabled={active} />;
      case "training":
        return <TrainingMonitor region={selectedRegion} enabled={active} />;
      case "drift":
        return (
          <DriftMonitor
            key={selectedRegion?.id || "no-region"}
            selectedRegion={selectedRegion}
            refreshModels={refreshModels}
            refreshRegions={refreshRegionsForUser}
            onKeepAlive={keepDrift}
          />
        );
      case "users":
        return <UserManager currentUser={user} />;
      case "profile":
        return <ProfilePage user={user} onProfileUpdated={setUser} onChangePassword={() => setShowPasswordModal(true)} />;
      default:
        return null;
    }
  }

  return (
    <div className={`app-shell ${sidebarCollapsed ? "app-shell-collapsed" : ""}`}>
      <Sidebar
        user={user}
        page={page}
        pages={visiblePages}
        collapsed={sidebarCollapsed}
        mobileOpen={mobileNavOpen}
        onToggle={() => setSidebarCollapsed((value) => !value)}
        onMobileToggle={() => setMobileNavOpen((value) => !value)}
        onNavigate={navigate}
        onProfile={() => navigate("profile")}
        onLogout={() => endSession("")}
      />
      <main>
        <header className="topbar">
          <h1>{pageTitle(page)}</h1>
          {page !== "profile" && (
            <RegionDropdown
              regions={regions}
              selectedRegion={selectedRegion}
              onChange={selectRegion}
            />
          )}
        </header>
        {regionsError && (
          <div className="alert alert-error" role="alert">
            Could not load the region list: {regionsError}{" "}
            <button type="button" className="secondary compact-button" onClick={() => loadRegions(user)}>Retry</button>
          </div>
        )}
        {mountedPages.map((id) => (
          <section className="page-panel" key={id} hidden={id !== page} data-page={id}>
            <Suspense fallback={<PageFallback />}>
              {renderPage(id, id === page)}
            </Suspense>
          </section>
        ))}
      </main>
      {showPasswordModal && (
        <Suspense fallback={null}>
          <ChangePasswordModal onClose={() => setShowPasswordModal(false)} />
        </Suspense>
      )}
    </div>
  );
}
