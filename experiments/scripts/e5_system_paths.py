"""E5 step 5.2 — pass each dataset through the code the system runs today, stage by stage.

No cluster call; it imports the project's own functions and records where each dataset stops.
  A. Upload check:        backend.app.services.datasets.validate_training_csv
  B. Tree branch data:    the data stage of src.pipeline.run_pipeline (load → preprocess → window → split)
  C. LSTM/GRU branch data: src.time_series_preprocess.prepare_hourly_time_series
                           → src.time_series_features.create_time_series_features
                           (what src.region_training_variants._prepare_region_time_series_inputs does)
Writes experiments/outputs/e5/system_paths.json and prints progress lines (for a background run).
Usage: python -X utf8 experiments/scripts/e5_system_paths.py
"""
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "outputs" / "e5"

from backend.app.core.errors import ApplicationError  # noqa: E402
from backend.app.services.datasets import validate_training_csv  # noqa: E402
from src.preprocess import load_observed_target_data, preprocess, split_data  # noqa: E402
from src.time_series_features import create_time_series_features  # noqa: E402
from src.time_series_preprocess import prepare_hourly_time_series  # noqa: E402

DATASETS = [
    ("Hà Nội (đối chứng)", "data/synthetic/TrafficVolumeData_Hanoi_2026_2030_synthetic.csv"),
    ("Glasgow GD0801", "data/real/glasgow/TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv"),
    ("Glasgow GD1351", "data/real/glasgow/TrafficVolumeData_Glasgow_GD1351_R_2019_2023.csv"),
    ("Glasgow GD1501", "data/real/glasgow/TrafficVolumeData_Glasgow_GD1501_A_2019_2023.csv"),
    ("I-94 (bản dự án đã đổi định dạng)", "data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv"),
    ("I-94 gốc tải về", "data/raw/TrafficVolumeData_original_2012_2017.csv"),
]


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def failure(error):
    frame = traceback.extract_tb(error.__traceback__)[-1]
    where = f"{Path(frame.filename).relative_to(ROOT) if ROOT in Path(frame.filename).parents else Path(frame.filename).name}:{frame.lineno}"
    message = error.message if isinstance(error, ApplicationError) else str(error)
    code = getattr(error, "code", None)
    return {"ok": False, "error_type": type(error).__name__, "code": code, "message": message[:300], "where": where}


def upload_stage(path):
    content = (ROOT / path).read_bytes()
    try:
        result = validate_training_csv(content)
    except ApplicationError as error:
        return failure(error)
    return {"ok": True, "rows": result.row_count, "size_mb": round(len(content) / 2**20, 1)}


def tree_stage(path):
    # Mirrors src/pipeline.py run_pipeline lines 303–330 with the default window the
    # admin form proposes (dataset start → dataset end). The audit file it looks for
    # (data/processed/...) is absent on Kaggle and here, so every row counts as observed.
    try:
        raw = load_observed_target_data(str(ROOT / path))
        start = pd.to_datetime(raw["date_time"]).min()
        end = pd.to_datetime(raw["date_time"]).max() + pd.Timedelta(hours=1)
        df = preprocess(raw)
        df = df[(df["date_time"] >= start) & (df["date_time"] < end)].copy()
        train, val, test = split_data(df)
    except Exception as error:  # record, don't stop the other datasets
        return failure(error)
    hours = df["date_time"]
    return {"ok": True, "rows_used": len(df), "duplicate_hours_kept": int(hours.duplicated().sum()),
            "rows_dropped_by_dropna": len(raw) - len(df), "train_val_test": [len(train), len(val), len(test)]}


def neural_stage(path):
    raw = pd.read_csv(ROOT / path)
    started = time.perf_counter()
    try:
        hourly, audit, _report = prepare_hourly_time_series(raw)
    except Exception as error:
        return {"prepare": failure(error)}
    prepared = {"ok": True, "seconds": round(time.perf_counter() - started, 1), "hourly_rows": len(hourly),
                "observed_hours": int(audit["target_observed"].sum()),
                "filled_hours": int((~audit["is_observed_hour"]).sum())}
    started = time.perf_counter()
    try:
        features, _ = create_time_series_features(hourly, audit)
    except Exception as error:
        return {"prepare": prepared, "features": failure(error)}
    return {"prepare": prepared, "features": {"ok": True, "seconds": round(time.perf_counter() - started, 1),
                                              "rows": len(features)}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (name, path) in enumerate(DATASETS, start=1):
        log(f"[{index}/{len(DATASETS)}] {name}: upload check")
        upload = upload_stage(path)
        log(f"[{index}/{len(DATASETS)}] {name}: tree branch data")
        tree = tree_stage(path)
        log(f"[{index}/{len(DATASETS)}] {name}: LSTM/GRU data (may take minutes)")
        neural = neural_stage(path)
        results.append({"dataset": name, "file": path, "upload": upload, "tree": tree, "neural": neural})
        log(f"[{index}/{len(DATASETS)}] {name}: done | upload {'OK' if upload['ok'] else upload['code']} | "
            f"tree {'OK' if tree['ok'] else tree['error_type']} | "
            f"neural {'OK' if neural.get('features', {}).get('ok') else 'FAIL'}")
        (OUT / "system_paths.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str),
                                               encoding="utf-8")
    log("ALL DONE")


if __name__ == "__main__":
    main()
