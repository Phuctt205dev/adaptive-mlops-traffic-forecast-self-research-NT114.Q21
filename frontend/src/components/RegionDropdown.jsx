import React, { useEffect, useRef, useState } from "react";
import Icon from "./Icon.jsx";

export default function RegionDropdown({ regions, selectedRegion, onChange }) {
  const [open, setOpen] = useState(false);
  const dropdownRef = useRef(null);

  useEffect(() => {
    function handlePointerDown(event) {
      if (!dropdownRef.current?.contains(event.target)) setOpen(false);
    }
    document.addEventListener("pointerdown", handlePointerDown);
    return () => document.removeEventListener("pointerdown", handlePointerDown);
  }, []);

  if (!regions.length) {
    return <div className="region-dropdown region-dropdown-empty">No regions</div>;
  }

  return (
    <div className={`region-dropdown ${open ? "region-dropdown-open" : ""}`} ref={dropdownRef}>
      <button
        type="button"
        className="region-dropdown-trigger"
        onClick={() => setOpen((value) => !value)}
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        <span>{selectedRegion?.name || "Select region"}</span>
        <Icon name="chevron" />
      </button>
      {open && (
        <div className="region-dropdown-menu" role="listbox">
          {regions.map((region) => (
            <button
              type="button"
              className={region.id === selectedRegion?.id ? "region-dropdown-option active" : "region-dropdown-option"}
              key={region.id}
              onClick={() => {
                onChange(region.id);
                setOpen(false);
              }}
              role="option"
              aria-selected={region.id === selectedRegion?.id}
            >
              <span>{region.name}</span>
              {region.id === selectedRegion?.id && <small>Selected</small>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
