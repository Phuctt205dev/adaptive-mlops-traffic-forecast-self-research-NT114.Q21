import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import CleanupDialog from "../CleanupDialog.jsx";
import { readPendingCleanup } from "../cleanupProgress.js";
import Icon from "../components/Icon.jsx";
import { Card, StatusBadge, Table } from "../components/ui.jsx";
import { mapPreviewUrl } from "../lib/time.js";

export default function RegionManager({ regions, selectedRegion, refresh, userId }) {
  const lookupSequence = useRef(0);
  const [lookupReady, setLookupReady] = useState(false);
  const [creating, setCreating] = useState(false);
  const [deletingRegionId, setDeletingRegionId] = useState(null);
  const [regionToDelete, setRegionToDelete] = useState(() => readPendingCleanup(userId, "region"));
  const [lookupQuery, setLookupQuery] = useState("");
  const [lookingUp, setLookingUp] = useState(false);
  const [form, setForm] = useState({
    name: "",
    description: "",
    latitude: "10.776900",
    longitude: "106.700900",
    timezone: "Asia/Ho_Chi_Minh",
  });
  const [message, setMessage] = useState("");
  const [toggleError, setToggleError] = useState("");
  const mapUrl = mapPreviewUrl(form.latitude, form.longitude);

  useEffect(() => {
    lookupSequence.current += 1;
    setLookupReady(false);
    setLookingUp(false);
    if (!selectedRegion) return;
    setForm({
      name: selectedRegion.name || "",
      description: selectedRegion.description || "",
      latitude: String(selectedRegion.latitude ?? ""),
      longitude: String(selectedRegion.longitude ?? ""),
      timezone: selectedRegion.timezone || "",
    });
    setLookupQuery("");
  }, [selectedRegion?.id]);

  async function createRegion(event) {
    event.preventDefault();
    if (!lookupReady || lookingUp || creating) return;
    setCreating(true);
    setMessage("");
    try {
      await api.createRegion({
        ...form,
        latitude: Number(form.latitude),
        longitude: Number(form.longitude),
      });
      setForm({ ...form, name: "", description: "" });
      setLookupReady(false);
      await refresh();
      setMessage("Region created.");
    } catch (err) {
      setMessage(err.message);
    } finally {
      setCreating(false);
    }
  }

  async function lookupLocation() {
    if (!lookupQuery.trim()) return;
    const sequence = ++lookupSequence.current;
    setLookupReady(false);
    setMessage("");
    setLookingUp(true);
    try {
      const result = await api.lookupRegion(lookupQuery);
      if (sequence !== lookupSequence.current) return;
      setForm({
        name: result.name,
        description: result.display_name,
        latitude: result.latitude,
        longitude: result.longitude,
        timezone: result.timezone,
      });
      setLookupReady(true);
    } catch (err) {
      if (sequence === lookupSequence.current) setMessage(err.message);
    } finally {
      if (sequence === lookupSequence.current) setLookingUp(false);
    }
  }

  async function toggleRegion(region) {
    setToggleError("");
    try {
      await api.updateRegion(region.id, { is_active: !region.is_active });
    } catch (err) {
      setToggleError(`Could not ${region.is_active ? "disable" : "enable"} ${region.name}: ${err.message}`);
      return;
    }
    try {
      await refresh();
    } catch (err) {
      setToggleError(`The change was saved, but the region list could not be refreshed: ${err.message}`);
    }
  }

  function activeModelLabel(region) {
    if (region.active_model_version && region.active_model_variant) {
      return `${region.active_model_version} (${region.active_model_variant})`;
    }
    return region.active_model_version_id || "-";
  }

  return (
    <div className="region-layout">
      <Card title="Create Region">
        <form className="form" onSubmit={createRegion}>
          <div className="region-create-layout">
            <div className="region-form-panel">
              <div className="lookup-row">
                <input
                  placeholder="Search city or place, e.g. Ho Chi Minh City"
                  value={lookupQuery}
                  onChange={(e) => {
                    lookupSequence.current += 1;
                    setLookupReady(false);
                    setLookingUp(false);
                    setLookupQuery(e.target.value);
                  }}
                  disabled={creating}
                />
                <button
                  type="button"
                  className="secondary"
                  disabled={creating || lookingUp || !lookupQuery.trim()}
                  onClick={lookupLocation}
                >
                  {lookingUp ? "Looking..." : "Lookup"}
                </button>
              </div>
              <div className="region-form-grid">
                <input aria-label="Location" placeholder="Location" value={form.description} readOnly />
                <input aria-label="Latitude" placeholder="Latitude" value={form.latitude} readOnly />
                <input aria-label="Longitude" placeholder="Longitude" value={form.longitude} readOnly />
                <input aria-label="Timezone" placeholder="Timezone" value={form.timezone} readOnly />
              </div>
              <button disabled={!lookupReady || lookingUp || creating}>{creating ? "Creating…" : "Create"}</button>
              {message && <p className="muted">{message}</p>}
            </div>
            {mapUrl && (
              <div className="map-preview region-map-preview">
                <iframe
                  title="Region map preview"
                  src={mapUrl}
                  loading="lazy"
                  referrerPolicy="no-referrer-when-downgrade"
                />
              </div>
            )}
          </div>
        </form>
      </Card>
      <Card title="Regions">
        {toggleError && <div className="alert alert-error" role="alert">{toggleError}</div>}
        <Table
          columns={["Name", "Timezone", "Status", "Active Model", "Action"]}
          rows={regions.map((region) => [
            region.name,
            region.timezone,
            <StatusBadge value={region.is_active ? "active" : "inactive"} />,
            activeModelLabel(region),
            <div className="row-actions">
              <label className="switch-control" title={region.is_active ? "Disable region" : "Enable region"}>
                <input
                  type="checkbox"
                  checked={region.is_active}
                  onChange={() => toggleRegion(region)}
                />
                <span />
              </label>
              <button className="icon-button danger-icon" title="Delete region" disabled={Boolean(deletingRegionId)} aria-busy={deletingRegionId === region.id} onClick={() => setRegionToDelete(region)}>
                <Icon name="trash" />
              </button>
            </div>,
          ])}
        />
      </Card>
      {regionToDelete && <CleanupDialog key={regionToDelete.id} kind="region" id={regionToDelete.id}
        userId={userId} subject={regionToDelete.subject || regionToDelete.name}
        description="The region and its datasets, models, training history, predictions, drift history, SHAP reports and stored files will be permanently deleted."
        onBusyChange={(busy) => setDeletingRegionId(busy ? regionToDelete.id : null)}
        onDeleted={async () => { setMessage("Region and its data deleted."); await refresh(); }}
        onClose={() => setRegionToDelete(null)} />}
    </div>
  );
}
