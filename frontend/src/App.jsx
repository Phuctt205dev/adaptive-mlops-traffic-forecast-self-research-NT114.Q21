import React, { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, getStoredToken, setStoredToken } from "./api.js";
import { pages, rememberedPage, rememberPage } from "./pageNavigation.js";
import { createRequestGate, isScopeLoaded, itemsForRegion, scopedItems } from "./regionScope.js";
import Sidebar from "./components/Sidebar.jsx";
import RegionDropdown from "./components/RegionDropdown.jsx";
import ChangePasswordModal from "./components/ChangePasswordModal.jsx";
import AuthPage from "./pages/AuthPage.jsx";
import ProfilePage from "./pages/Profile.jsx";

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

function rememberedRegion(userId) {
  try { return localStorage.getItem(`traffic_region_${userId}`) || ""; }
  catch { return ""; }
}

export default function App() {
  const [user, setUser] = useState(null);
  const [page, setPage] = useState("dashboard");
  const [regions, setRegions] = useState([]);
  const [selectedRegionId, setSelectedRegionId] = useState("");
  // Rows are stored together with the region they were loaded for, so a slow
  // response from the previous region can never appear under the new one.
  const [datasetScope, setDatasetScope] = useState({ regionId: "", items: [] });
  const [modelScope, setModelScope] = useState({ regionId: "", items: [] });
  const [error, setError] = useState("");
  const [regionsError, setRegionsError] = useState("");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [showPasswordModal, setShowPasswordModal] = useState(false);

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

  async function loadMe() {
    const current = await api.me();
    setPage(rememberedPage(current));
    setUser(current);
    return current;
  }

  async function refreshRegions(currentUser = user) {
    const data = currentUser?.role === "admin" ? await api.adminRegions() : await api.publicRegions();
    const items = data.items || [];
    setRegions(items);
    if (!items.length) {
      setSelectedRegionId("");
      datasetGate.current.invalidate();
      modelGate.current.invalidate();
      setDatasetScope({ regionId: "", items: [] });
      setModelScope({ regionId: "", items: [] });
      return;
    }
    const savedRegionId = rememberedRegion(currentUser.id);
    setSelectedRegionId((currentId) => (
      items.find((region) => region.id === savedRegionId)?.id
        || (currentUser.id === user?.id && items.find((region) => region.id === currentId)?.id)
        || items[0].id
    ));
  }

  function selectRegion(regionId) {
    setSelectedRegionId(regionId);
    try { localStorage.setItem(`traffic_region_${user.id}`, regionId); }
    catch { /* Region selection still works when browser storage is unavailable. */ }
  }

  function navigate(nextPage) {
    setPage(rememberPage(user, nextPage));
  }

  // Always loads the region that is selected *now*, even when called from a
  // handler created before the admin switched regions.
  async function refreshDatasets() {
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
  }

  async function refreshModels() {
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
      setError(expired ? err.message : `Could not sign you in right now: ${err.message}`);
      return;
    }
    await loadRegions(current);
  }

  useEffect(() => {
    if (getStoredToken()) bootstrap();
  }, []);

  useEffect(() => {
    if (user && selectedRegion) {
      const regionId = selectedRegion.id;
      // A failed load shows an empty list for this region only if it is still selected.
      refreshDatasets().catch(() => {
        if (selectedRegionIdRef.current === regionId) setDatasetScope({ regionId, items: [] });
      });
      refreshModels().catch(() => {
        if (selectedRegionIdRef.current === regionId) setModelScope({ regionId, items: [] });
      });
    }
  }, [user?.id, selectedRegion?.id]);

  if (!user) return <AuthPage onLogin={bootstrap} initialError={error} />;

  const visiblePages = pages.filter(([id]) => user.role === "admin" || ["dashboard", "predict"].includes(id));

  return (
    <div className={`app-shell ${sidebarCollapsed ? "app-shell-collapsed" : ""}`}>
      <Sidebar
        user={user}
        page={page}
        pages={visiblePages}
        collapsed={sidebarCollapsed}
        onToggle={() => setSidebarCollapsed((value) => !value)}
        onNavigate={navigate}
        onProfile={() => navigate("profile")}
        onLogout={() => {
          setStoredToken("");
          datasetGate.current.invalidate();
          modelGate.current.invalidate();
          setDatasetScope({ regionId: "", items: [] });
          setModelScope({ regionId: "", items: [] });
          setUser(null);
          setPage("dashboard");
        }}
      />
      <main>
        <header className="topbar">
          <div>
            <h1>{page === "profile" ? "Profile" : pages.find(([id]) => id === page)?.[1]}</h1>
          </div>
          {page !== "profile" && (
            <RegionDropdown
              regions={regions}
              selectedRegion={selectedRegion}
              onChange={selectRegion}
            />
          )}
        </header>
        <Suspense fallback={<div className="page-loading" role="status">Loading…</div>}>
        {regionsError && (
          <div className="alert alert-error" role="alert">
            Could not load the region list: {regionsError}{" "}
            <button type="button" className="secondary compact-button" onClick={() => loadRegions(user)}>Retry</button>
          </div>
        )}
        <section className="page-panel" hidden={page !== "dashboard"}>
          <Dashboard regions={regions} selectedRegion={selectedRegion} datasets={datasets} models={models} user={user} />
        </section>
        <section className="page-panel" hidden={page !== "predict"}>
          <PredictionPage selectedRegion={selectedRegion} />
        </section>
        {user.role === "admin" && (
          <>
            <section className="page-panel" hidden={page !== "regions"}>
              <RegionManager
                userId={user.id}
                regions={regions}
                selectedRegion={selectedRegion}
                refresh={() => refreshRegions(user)}
              />
            </section>
            <section className="page-panel" hidden={page !== "datasets"}>
              <DatasetManager
                selectedRegion={selectedRegion}
                datasets={datasets}
                datasetsLoading={datasetsLoading}
                refreshDatasets={refreshDatasets}
                refreshModels={refreshModels}
                refreshRegions={() => refreshRegions(user)}
              />
            </section>
            <section className="page-panel" hidden={page !== "models"}>
              <ModelManager userId={user.id} selectedRegion={selectedRegion} models={models} modelsLoading={modelsLoading} refreshModels={refreshModels} refreshRegions={() => refreshRegions(user)} />
            </section>
            <section className="page-panel" hidden={page !== "quality"}>
              <ModelQualityPanel region={selectedRegion} enabled={page === "quality"} />
            </section>
            <section className="page-panel" hidden={page !== "importance"}>
              <FeatureImportancePanel region={selectedRegion} enabled={page === "importance"} />
            </section>
            <section className="page-panel" hidden={page !== "training"}>
              <TrainingMonitor region={selectedRegion} enabled={page === "training"} />
            </section>
            <section className="page-panel" hidden={page !== "drift"}>
              <DriftMonitor
                key={selectedRegion?.id || "no-region"}
                selectedRegion={selectedRegion}
                refreshModels={refreshModels}
                refreshRegions={() => refreshRegions(user)}
              />
            </section>
            <section className="page-panel" hidden={page !== "users"}>
              <UserManager />
            </section>
          </>
        )}
        <section className="page-panel" hidden={page !== "profile"}>
          <ProfilePage
            user={user}
            onProfileUpdated={setUser}
            onChangePassword={() => setShowPasswordModal(true)}
          />
        </section>
        </Suspense>
      </main>
      {showPasswordModal && <ChangePasswordModal onClose={() => setShowPasswordModal(false)} />}
    </div>
  );
}
