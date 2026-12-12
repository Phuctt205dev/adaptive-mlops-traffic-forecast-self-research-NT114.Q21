"""E5 helper — run the system's hourly preparation once per real dataset and keep the result.

Saves experiments/outputs/e5/cache/<key>_hourly.pkl and <key>_audit.pkl (pandas pickle, local only)
so steps 5.2–5.4 need not repeat the slow preparation. Also prints the full traceback of the
I-94 feature failure so the project line (not the pandas line) is known.
Usage: python -X utf8 experiments/scripts/e5_prepare_cache.py
"""
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.time_series_features import create_time_series_features  # noqa: E402
from src.time_series_preprocess import prepare_hourly_time_series  # noqa: E402

CACHE = ROOT / "experiments" / "outputs" / "e5" / "cache"
DATASETS = {
    "glasgow_gd0801": "data/real/glasgow/TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv",
    "i94_project": "data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv",
}
CACHE.mkdir(parents=True, exist_ok=True)
(CACHE / ".gitignore").write_text("*\n", encoding="utf-8")  # local cache, never committed
for key, path in DATASETS.items():
    started = time.perf_counter()
    hourly, audit, report = prepare_hourly_time_series(pd.read_csv(ROOT / path))
    hourly.to_pickle(CACHE / f"{key}_hourly.pkl")
    audit.to_pickle(CACHE / f"{key}_audit.pkl")
    print(time.strftime("%H:%M:%S"), key, "prepared in", round(time.perf_counter() - started, 1), "s", flush=True)
    try:
        create_time_series_features(hourly, audit)
        print(key, "features OK", flush=True)
    except Exception:
        print(key, "features FAILED", flush=True)
        traceback.print_exc(file=sys.stdout)
print("ALL DONE", flush=True)
