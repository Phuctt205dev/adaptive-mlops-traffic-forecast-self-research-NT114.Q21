"""E6 step 4: is the system's automatic SHAP feature selection worth it?

For each dataset and seed, run the system's own tree retraining (src.pipeline.run_pipeline, the
function the Kaggle tree branch calls) twice: feature selection off, and on exactly as drift
retraining requests it ({"enabled": True, "mode": "refresh"}: 95% SHAP share, at most 2% higher CV MAE).
Then, for every tree model, fit the final model on all Development data with all inputs and with the
inputs the selector proposed, and measure on the final test period (never used for selection):
MAE, fit seconds, peak extra RAM while fitting, predict milliseconds and saved model size.
Nothing touches the database, object storage or the cluster. MLflow is not installed locally, so the
pipeline uses its built-in no-op stand-in.

Usage (from the repository root):
    python experiments/scripts/e6_step4_system_selector.py WORK_DIR
    python experiments/scripts/e6_step4_system_selector.py --draw
Writes experiments/outputs/e6/step4_system_selector.json and experiments/figures/e6_step4_*.png.
"""
import json
import os
import pickle
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src" / "pipeline.py").is_file())
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

from src.feature_selection import MODEL_KEYS, columns_for_groups, feature_group  # noqa: E402
from src.model_variants import WEATHER_CALENDAR_TREES  # noqa: E402
from src.pipeline import run_pipeline, train_lightgbm, train_random_forest, train_xgboost  # noqa: E402
from src.preprocess import load_observed_target_data, preprocess, split_data  # noqa: E402

DATASETS = {
    "Glasgow": ("data/real/glasgow/TrafficVolumeData_Glasgow_GD1351_R_2019_2023.csv", "2019-10-01", "2023-10-01"),
    "I-94": ("data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv", "2012-10-02", "2018-10-01"),
}
SEEDS = (42, 7, 2026)
TREES = {"RandomForest": train_random_forest, "XGBoost": train_xgboost, "LightGBM": train_lightgbm}
SELECTION = {"enabled": True, "mode": "refresh"}   # what drift retraining sends (retain 95%, max +2% MAE)
OUT = ROOT / "experiments/outputs/e6"
RESULT = OUT / "step4_system_selector.json"
GROUP_NAMES = {"hour": "Time of day", "day_of_week": "Day of week", "month": "Month", "is_holiday": "Holiday",
               "temperature": "Temperature", "humidity": "Humidity", "air_pollution_index": "Air pollution",
               "wind_speed": "Wind speed", "wind_direction": "Wind direction", "visibility_in_miles": "Visibility",
               "dew_point": "Dew point", "rain_p_h": "Rainfall", "snow_p_h": "Snowfall", "clouds_all": "Cloud cover",
               "weather_type": "Weather conditions"}


def peak_fit(trainer, X, y, seed):
    """Fit while sampling this process's memory every 10 ms; return model, seconds, peak extra MiB."""
    process, peak, running = psutil.Process(), [0], [True]
    baseline = process.memory_info().rss

    def sample():
        while running[0]:
            peak[0] = max(peak[0], process.memory_info().rss - baseline)
            time.sleep(0.01)

    watcher = threading.Thread(target=sample, daemon=True)
    watcher.start()
    started = time.perf_counter()
    model = trainer(X, y, seed)
    seconds = time.perf_counter() - started
    running[0] = False
    watcher.join()
    return model, seconds, peak[0] / 2**20


def pipeline(name, path, start, end, seed, work, selection):
    folder = work / f"{name}-{seed}-{'select' if selection else 'full'}"
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)   # run_pipeline writes data_versions/ and models/ relative to the working directory
    started = time.perf_counter()
    info = run_pipeline(train_start_date=start, train_end_date=end, model_role="candidate", random_state=seed,
                        cv_splits=3, data_path=str(ROOT / path), final_test_ratio=0.15, artifact_root=str(folder),
                        region_id="offline", dataset_id="e6", selected_models=list(MODEL_KEYS.values())[:3],
                        shap_config=None, feature_selection=selection, training_run_id=f"e6-{seed}",
                        explain_all_models=False,
                        model_family=WEATHER_CALENDAR_TREES)   # the trees of the time of E6, before E10
    return info, time.perf_counter() - started


def main(work):
    work = Path(work).resolve()
    results = json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.exists() else {"runs": []}
    done = {(r["dataset"], r["seed"]) for r in results["runs"]}
    for name, (path, start, end) in DATASETS.items():
        df = preprocess(load_observed_target_data(str(ROOT / path)))
        df = df[(df["date_time"] >= start) & (df["date_time"] < end)].copy()
        train_part, val_part, test_part = split_data(df, final_test_ratio=0.15)
        development = pd.concat([train_part, val_part], ignore_index=True).sort_values("date_time")
        dropped = ["traffic_volume", "date_time"]
        X_dev, y_dev = development.drop(dropped, axis=1), development["traffic_volume"]
        X_test, y_test = test_part.drop(dropped, axis=1), test_part["traffic_volume"].to_numpy()
        names = list(X_dev.columns)
        for seed in SEEDS:
            if (name, seed) in done:
                continue
            print(f"[{time.strftime('%H:%M:%S')}] {name} seed {seed}: retrain without selection", flush=True)
            info_full, seconds_full = pipeline(name, path, start, end, seed, work, None)
            print(f"[{time.strftime('%H:%M:%S')}] {name} seed {seed}: retrain with selection ({seconds_full:.0f} s before)", flush=True)
            info_select, seconds_select = pipeline(name, path, start, end, seed, work, SELECTION)
            run = {"dataset": name, "seed": seed, "development_rows": len(development), "test_rows": len(test_part),
                   "retrain_seconds_without_selection": round(seconds_full, 1),
                   "retrain_seconds_with_selection": round(seconds_select, 1),
                   "winner_without_selection": info_full["best_model_name"],
                   "winner_with_selection": info_select["best_model_name"], "models": {}}
            for model_name, trainer in TREES.items():
                profile = info_select["feature_profiles"][MODEL_KEYS[model_name]]
                proposed = profile["folds"][-1].get("selected_groups") or sorted({feature_group(x) for x in names})
                variants = {"full": names, "proposed": columns_for_groups(names, proposed)}
                row = {"decision": profile["mode"], "full_cv_mae": profile["full_cv_mae"],
                       "reduced_cv_mae": profile["reduced_cv_mae"], "proposed_groups": proposed,
                       "dropped_groups": sorted({feature_group(x) for x in names} - set(proposed)),
                       "fold_groups": [fold.get("selected_groups") for fold in profile["folds"]]}
                for variant, columns in variants.items():
                    model, fit_seconds, fit_mib = peak_fit(trainer, X_dev[columns], y_dev, seed)
                    started = time.perf_counter()
                    predictions = model.predict(X_test[columns])
                    row[variant] = {"inputs": len(columns), "test_mae": round(float(np.mean(np.abs(y_test - predictions))), 3),
                                    "fit_seconds": round(fit_seconds, 2), "fit_peak_extra_mib": round(fit_mib, 1),
                                    "predict_ms": round(1000 * (time.perf_counter() - started), 1),
                                    "model_mib": round(len(pickle.dumps(model)) / 2**20, 2)}
                    del model
                print(f"[{time.strftime('%H:%M:%S')}] {name} seed {seed} {model_name:12s} {row['decision']:8s} "
                      f"drop {row['dropped_groups']}  MAE {row['full']['test_mae']:.2f} -> {row['proposed']['test_mae']:.2f}  "
                      f"fit {row['full']['fit_seconds']:.1f} -> {row['proposed']['fit_seconds']:.1f} s", flush=True)
                run["models"][model_name] = row
            results["runs"].append(run)
            OUT.mkdir(parents=True, exist_ok=True)
            RESULT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")   # resume point
    print(f"[{time.strftime('%H:%M:%S')}] done: {len(results['runs'])} runs", flush=True)


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    ink, muted, kept, lost = "#1f2328", "#6b7280", "#2a78d4", "#e0702a"
    runs = json.loads(RESULT.read_text(encoding="utf-8"))["runs"]
    columns = [(d, m) for d in DATASETS for m in TREES]
    first = {(r["dataset"], m): r["models"][m] for r in runs if r["seed"] == SEEDS[0] for m in TREES}
    groups = sorted(GROUP_NAMES, key=lambda g: (sum(g in first[c]["dropped_groups"] for c in columns), g))
    fig = plt.figure(figsize=(15, 6.2))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.1, 0.8])
    left, middle, right = (fig.add_subplot(grid[0, i]) for i in range(3))
    for x, column in enumerate(columns):
        for y, group in enumerate(groups):
            left.add_patch(plt.Rectangle((x + 0.06, y + 0.06), 0.88, 0.88,
                           color=lost if group in first[column]["dropped_groups"] else kept))
    left.set_xlim(0, len(columns))
    left.set_ylim(0, len(groups))
    left.set_yticks([y + 0.5 for y in range(len(groups))], [GROUP_NAMES[g] for g in groups])
    decisions = ["Nhận" if first[c]["decision"] == "reduced" else "Từ chối" for c in columns]
    left.set_xticks([x + 0.5 for x in range(len(columns))], [f"{m}\n{d}\n{s}" for (d, m), s in zip(columns, decisions)], fontsize=8)
    left.legend(handles=[Patch(color=kept, label="Giữ"), Patch(color=lost, label="SHAP đề xuất bỏ")], frameon=False,
                fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    left.set_title("Bộ chọn đề xuất bỏ gì? (seed 42; 3 seed như nhau)", fontsize=11, color=ink, loc="left")

    change = [[100 * (r["models"][m]["proposed"]["test_mae"] / r["models"][m]["full"]["test_mae"] - 1)
               for r in runs if r["dataset"] == d] for d, m in columns]
    means = [float(np.mean(c)) for c in change]
    colours = [kept if first[c]["decision"] == "reduced" else lost for c in columns]
    bars = middle.bar(range(len(columns)), means, color=colours, width=0.6,
                      yerr=[[m - min(c) for m, c in zip(means, change)], [max(c) - m for m, c in zip(means, change)]],
                      ecolor=muted, capsize=3)
    for bar, value in zip(bars, means):
        middle.text(bar.get_x() + bar.get_width() / 2, value + 0.6, f"{value:+.1f}%", ha="center", color=ink, fontsize=9)
    middle.axhline(2, color=muted, linestyle="--", linewidth=1)
    middle.text(len(columns) - 0.5, 2.3, "ngưỡng +2%", ha="right", color=muted, fontsize=9)
    middle.axhline(0, color=muted, linewidth=1)
    middle.set_xticks(range(len(columns)), [f"{m}\n{d}" for d, m in columns], fontsize=8)
    middle.set_ylabel("Sai số bản đề xuất so với bản đủ (%)", color=muted)
    middle.set_title("Nếu dùng bản đề xuất: sai số đổi bao nhiêu?\n(phần dữ liệu chưa thấy, 3 seed)", fontsize=11, color=ink, loc="left")

    names = list(DATASETS)
    off = [np.mean([r["retrain_seconds_without_selection"] for r in runs if r["dataset"] == d]) for d in names]
    on = [np.mean([r["retrain_seconds_with_selection"] for r in runs if r["dataset"] == d]) for d in names]
    width = 0.36
    for index, (values, name, colour) in enumerate(((off, "Tắt bộ chọn", "#9aa4b2"), (on, "Bật bộ chọn", kept))):
        shown = right.bar([k + (index - 0.5) * width for k in range(len(names))], values, width=width * 0.92, color=colour, label=name)
        for bar, value in zip(shown, values):
            right.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.0f} s", ha="center", color=ink, fontsize=9)
    right.set_xticks(range(len(names)), names)
    right.set_ylabel("Thời gian cả lượt retrain (giây)", color=muted)
    right.set_title("Cái giá: cả lượt retrain lâu hơn\n(trung bình 3 seed)", fontsize=11, color=ink, loc="left")
    right.legend(frameon=False, fontsize=9, loc="upper left")
    for axis in (left, middle, right):
        axis.tick_params(colors=ink)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.suptitle("Bộ chọn SHAP của hệ thống khi retrain (3 model cây, Glasgow và I-94)", fontsize=12, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "experiments/figures/e6_step4_system_selector.png", dpi=130)


if __name__ == "__main__":
    if sys.argv[1:] == ["--draw"]:
        draw()
    else:
        main(sys.argv[1])
