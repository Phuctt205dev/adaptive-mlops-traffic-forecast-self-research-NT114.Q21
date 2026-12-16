"""E6 step 3: hide one kind of input, retrain, and see how much worse the forecast gets.

Same system RandomForest and Glasgow split as step 2 (e6_step2_one_hour.py). For each variant the
hidden input group is removed from training and test inputs, the model is retrained on Development
with three seeds, and MAE is measured on the final test period (never used for training). The
"same hour last week" guess is shown as the reference every model must beat.
Nothing touches the database, object storage or the cluster.

Usage (from the repository root):
    python experiments/scripts/e6_step3_hide_inputs.py
Writes experiments/outputs/e6/step3_hide_inputs.json and experiments/figures/e6_step3_hide_inputs.png.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src" / "pipeline.py").is_file())
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.pipeline import train_random_forest  # noqa: E402
from src.preprocess import load_observed_target_data, preprocess, split_data  # noqa: E402

DATA = ROOT / "data/real/glasgow/TrafficVolumeData_Glasgow_GD1351_R_2019_2023.csv"
TRAIN_START, TRAIN_END, SEEDS = "2019-10-01", "2023-10-01", (42, 7, 2026)
OUT = ROOT / "experiments/outputs/e6"
FIGURE = ROOT / "experiments/figures/e6_step3_hide_inputs.png"
VARIANTS = (  # label shown to readers, columns removed
    ("Đủ thông tin (như hệ thống)", []),
    ("Che Snowfall + Visibility (xếp cuối)", ["snow_p_h", "visibility_in_miles"]),
    ("Che Temperature", ["temperature"]),
    ("Che Temperature + Dew point", ["temperature", "dew_point"]),
    ("Che Day of week", ["day", "is_weekend"]),
    ("Che Time of day (xếp đầu)", ["hour", "hour_sin", "hour_cos"]),
)


def last_week_mae(df, test):
    """MAE of guessing each test hour with the same hour one week earlier (only hours that have it)."""
    history = df.set_index("date_time")["traffic_volume"]
    previous = history.reindex(test["date_time"] - pd.Timedelta(hours=168)).to_numpy()
    actual = test["traffic_volume"].to_numpy()
    keep = ~np.isnan(previous)
    return float(np.mean(np.abs(actual[keep] - previous[keep]))), int(keep.sum())


def main():
    df = preprocess(load_observed_target_data(str(DATA)))
    df = df[(df["date_time"] >= TRAIN_START) & (df["date_time"] < TRAIN_END)].copy()
    train_part, val_part, test_part = split_data(df, final_test_ratio=0.15)
    development = pd.concat([train_part, val_part], ignore_index=True).sort_values("date_time")
    dropped = ["traffic_volume", "date_time"]
    X_dev, y_dev = development.drop(dropped, axis=1), development["traffic_volume"]
    X_test, y_test = test_part.drop(dropped, axis=1), test_part["traffic_volume"].to_numpy()

    rows = []
    for name, hidden in VARIANTS:
        maes, seconds = [], []
        for seed in SEEDS:
            started = time.perf_counter()
            model = train_random_forest(X_dev.drop(columns=hidden), y_dev, seed)
            seconds.append(time.perf_counter() - started)
            maes.append(float(np.mean(np.abs(y_test - model.predict(X_test.drop(columns=hidden))))))
            print(f"{name:40s} seed {seed:5d}  MAE {maes[-1]:6.2f}  train {seconds[-1]:5.1f} s", flush=True)
        rows.append({"variant": name, "hidden_columns": hidden, "inputs": X_dev.shape[1] - len(hidden),
                     "mae_mean": round(float(np.mean(maes)), 2), "mae_min": round(min(maes), 2),
                     "mae_max": round(max(maes), 2), "train_seconds_mean": round(float(np.mean(seconds)), 1)})
    full = rows[0]["mae_mean"]
    for row in rows:
        row["vs_full_percent"] = round(100 * (row["mae_mean"] - full) / full, 1)
    naive, naive_hours = last_week_mae(df, test_part)
    summary = {"data": str(DATA.relative_to(ROOT)), "model": "RandomForest (system tree branch)", "seeds": list(SEEDS),
               "final_test": [str(test_part["date_time"].min()), str(test_part["date_time"].max()), len(test_part)],
               "last_week_guess_mae": round(naive, 2), "last_week_guess_hours": naive_hours, "variants": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step3_hide_inputs.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draw(rows, naive)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def draw(rows, naive):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bar, base, ink, muted = "#2a78d4", "#9aa4b2", "#1f2328", "#6b7280"
    fig, ax = plt.subplots(figsize=(11, 4.8))
    names = [row["variant"] for row in rows][::-1]
    means = [row["mae_mean"] for row in rows][::-1]
    lows = [row["mae_mean"] - row["mae_min"] for row in rows][::-1]
    highs = [row["mae_max"] - row["mae_mean"] for row in rows][::-1]
    colours = [base if row["hidden_columns"] == [] else bar for row in rows][::-1]
    ax.barh(names, means, color=colours, height=0.6, xerr=[lows, highs], ecolor=muted, capsize=3)
    full = rows[0]["mae_mean"]
    for index, row in enumerate(rows[::-1]):
        note = "mốc so" if not row["hidden_columns"] else f"{row['vs_full_percent']:+.1f}%"
        ax.text(row["mae_max"] + 1.5, index, f"{row['mae_mean']:.1f} xe  ({note})", va="center", color=ink, fontsize=10)
    ax.axvline(naive, color="#e0702a", linestyle="--", linewidth=1.5)
    ax.text(naive, -0.75, f" Đoán bằng cùng giờ tuần trước: {naive:.1f} xe", color="#e0702a", fontsize=10, va="center")
    ax.axvline(full, color=muted, linestyle=":", linewidth=1)
    ax.set_xlim(0, max(max(r["mae_max"] for r in rows), naive) * 1.3)
    ax.set_xlabel("Sai số trung bình mỗi giờ (MAE, số xe) — thấp hơn là tốt hơn", color=muted)
    ax.set_ylim(-1.2, len(rows) - 0.4)
    ax.set_title("Che một loại thông tin rồi train lại: model đoán sai thêm bao nhiêu?\n"
                 "RandomForest, Glasgow, 3 seed; vạch nhỏ ở đầu thanh = dao động giữa các seed",
                 fontsize=12, color=ink, loc="left")
    ax.tick_params(colors=ink, labelsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130)


if __name__ == "__main__":
    if sys.argv[1:] == ["--draw"]:  # redraw from the saved results without retraining
        saved = json.loads((OUT / "step3_hide_inputs.json").read_text(encoding="utf-8"))
        draw(saved["variants"], saved["last_week_guess_mae"])
    else:
        main()
