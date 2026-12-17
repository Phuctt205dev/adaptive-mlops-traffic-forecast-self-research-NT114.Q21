import React, { useEffect, useId, useRef, useState } from "react";
import Icon from "./Icon.jsx";

// A select-only combobox (WAI-ARIA APG): focus stays on the button, the highlighted
// option is announced through aria-activedescendant.
// Keys: ArrowDown/ArrowUp open and move, Home/End jump, Enter/Space choose,
// Escape closes, Tab closes and moves on, typing a letter jumps to a matching region.
export default function RegionDropdown({ regions, selectedRegion, onChange }) {
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);
  const dropdownRef = useRef(null);
  const listRef = useRef(null);
  const id = useId();
  const selectedIndex = Math.max(0, regions.findIndex((region) => region.id === selectedRegion?.id));

  useEffect(() => {
    if (!open) return undefined;
    function handlePointerDown(event) {
      if (!dropdownRef.current?.contains(event.target)) setOpen(false);
    }
    document.addEventListener("pointerdown", handlePointerDown);
    return () => document.removeEventListener("pointerdown", handlePointerDown);
  }, [open]);

  useEffect(() => {
    if (!open || activeIndex < 0) return;
    listRef.current?.querySelector(`[data-index="${activeIndex}"]`)?.scrollIntoView({ block: "nearest" });
  }, [open, activeIndex]);

  if (!regions.length) {
    return <div className="region-dropdown region-dropdown-empty">No regions</div>;
  }

  function openAt(index) {
    setActiveIndex(index);
    setOpen(true);
  }

  function choose(index) {
    const region = regions[index];
    if (region && region.id !== selectedRegion?.id) onChange(region.id);
    setOpen(false);
  }

  function handleKeyDown(event) {
    const last = regions.length - 1;
    const current = activeIndex < 0 ? selectedIndex : activeIndex;
    switch (event.key) {
      case "ArrowDown":
        event.preventDefault();
        if (!open) openAt(selectedIndex);
        else setActiveIndex(Math.min(last, current + 1));
        break;
      case "ArrowUp":
        event.preventDefault();
        if (!open) openAt(selectedIndex);
        else setActiveIndex(Math.max(0, current - 1));
        break;
      case "Home":
        if (!open) return;
        event.preventDefault();
        setActiveIndex(0);
        break;
      case "End":
        if (!open) return;
        event.preventDefault();
        setActiveIndex(last);
        break;
      case "Enter":
      case " ":
        event.preventDefault();
        if (open) choose(current);
        else openAt(selectedIndex);
        break;
      case "Escape":
        if (open) {
          event.preventDefault();
          setOpen(false);
        }
        break;
      case "Tab":
        setOpen(false);
        break;
      default:
        if (event.key.length === 1 && /\S/.test(event.key)) {
          const letter = event.key.toLowerCase();
          const order = [...regions.keys()].map((offset) => (current + 1 + offset) % regions.length);
          const match = order.find((index) => regions[index].name.toLowerCase().startsWith(letter));
          if (match !== undefined) openAt(match);
        }
    }
  }

  const optionId = (index) => `${id}-option-${index}`;
  return (
    <div className={`region-dropdown ${open ? "region-dropdown-open" : ""}`} ref={dropdownRef}>
      <button
        type="button"
        className="region-dropdown-trigger"
        role="combobox"
        aria-label="Region"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={`${id}-list`}
        aria-activedescendant={open && activeIndex >= 0 ? optionId(activeIndex) : undefined}
        onClick={() => (open ? setOpen(false) : openAt(selectedIndex))}
        onKeyDown={handleKeyDown}
      >
        <Icon name="regions" size={16} />
        <span className="region-dropdown-value">{selectedRegion?.name || "Select region"}</span>
        <Icon name="chevron" size={16} />
      </button>
      {open && (
        <ul className="region-dropdown-menu" role="listbox" id={`${id}-list`} aria-label="Regions" ref={listRef} tabIndex={-1}>
          {regions.map((region, index) => {
            const selected = region.id === selectedRegion?.id;
            return (
              <li
                id={optionId(index)}
                key={region.id}
                data-index={index}
                role="option"
                aria-selected={selected}
                className={`region-dropdown-option${selected ? " active" : ""}${index === activeIndex ? " highlighted" : ""}`}
                onPointerMove={() => setActiveIndex(index)}
                onClick={() => choose(index)}
              >
                <span>{region.name}</span>
                {!region.is_active && <small className="region-dropdown-muted">Inactive</small>}
                {selected && <svg className="region-dropdown-check" viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 5 5 9-10" /></svg>}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
