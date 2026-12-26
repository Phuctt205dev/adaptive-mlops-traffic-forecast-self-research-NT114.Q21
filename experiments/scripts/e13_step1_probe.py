"""E13 step 1: compare the six ways on the probe group (LightGBM) and pick the ONE that may challenge "24 months".

Usage: e13_step1_probe.py [--time]     --time: one situation only, to know how long the rest takes (writes nothing)
Output: outputs/e13/step1_probe.csv, step1_choice.json
"""
import json
import sys
import time

import e13_common as e13


def main():
    started, trial = time.time(), "--time" in sys.argv
    probe = dict(list(e13.PROBE.items())[1:2]) if trial else e13.PROBE
    table, _ = e13.run_all([(name, spec, way, "LightGBM") for name, spec in probe.items() for way in e13.WAYS], 4)
    change = e13.against_now(table)
    print(table.pivot(index="scenario", columns="way", values="wape")[list(e13.WAYS)].round(2).to_string())
    print(change.mean().round(2).to_string())
    print(f"{time.time() - started:.0f} s", flush=True)
    if not trial:
        rivals = change.mean().drop(e13.NOW)
        choice = {"way": rivals.idxmin(), "mean_change_percent": round(float(rivals.min()), 3)}
        e13.save(table, "step1_probe.csv")
        (e13.OUT / "step1_choice.json").write_bytes(json.dumps(choice, ensure_ascii=False, indent=2).encode("utf-8"))
        print(choice)


if __name__ == "__main__":
    main()
