"""E6 step 3b: why does "same hour last week" beat the RandomForest on Glasgow?

Shows one final-test week with three lines (actual, RandomForest, same hour last week) and the yearly
mean traffic, to see what the RandomForest cannot know. Same model and split as steps 2-3.
Nothing touches the database, object storage or the cluster.

Usage (from the repository root):
    python experiments/scripts/e6_step3b_last_week.py
Writes experiments/outputs/e6/step3b_last_week.json and experiments/figures/e6_step3b_last_week.png.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src" / "pipeline.py").is_file())
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.pipeline import train_random_forest  # noqa: E402
from src.preprocess import load_observed_target_data, preprocess, split_data  # noqa: E402

DATA = ROOT / "data/real/glasgow/TrafficVolumeData_Glasgow_GD1351_R_2019_2023.csv"
TRAIN_START, TRAIN_END, SEED = "2019-10-01", "2023-10-01", 42
WEEK = ("2023-06-12", "2023-06-19")   # the week of the two hours explained in step 2
OUT = ROOT / "experiments/outputs/e6"
FIGURE = ROOT / "experiments/figures/e6_step3b_last_week.png"


def main():
    df = preprocess(load_observed_target_data(str(DATA)))
    df = df[(df["date_time"] >= TRAIN_START) & (df["date_time"] < TRAIN_END)].copy()
    train_part, val_part, test_part = split_data(df, final_test_ratio=0.15)
    development = pd.concat([train_part, val_part], ignore_index=True).sort_values("date_time")
    dropped = ["traffic_volume", "date_time"]
    model = train_random_forest(development.drop(dropped, axis=1), development["traffic_volume"], SEED)
    test = test_part[["date_time", "traffic_volume"]].copy()
    test["random_forest"] = model.predict(test_part.drop(dropped, axis=1))
    history = df.set_index("date_time")["traffic_volume"]
    test["last_week"] = history.reindex(test["date_time"] - pd.Timedelta(hours=168)).to_numpy()

    yearly = df.groupby(df["date_time"].dt.year)["traffic_volume"].mean().round(1)
    week = test[(test["date_time"] >= WEEK[0]) & (test["date_time"] < WEEK[1])]
    both = week.dropna()
    summary = {
        "week": list(WEEK), "hours": len(week),
        "week_mae_random_forest": round(float(np.mean(np.abs(both["traffic_volume"] - both["random_forest"]))), 1),
        "week_mae_last_week": round(float(np.mean(np.abs(both["traffic_volume"] - both["last_week"]))), 1),
        "week_mean_actual": round(float(week["traffic_volume"].mean()), 1),
        "week_mean_random_forest": round(float(week["random_forest"].mean()), 1),
        "yearly_mean_traffic": {str(k): float(v) for k, v in yearly.items()},
        "development_mean_traffic": round(float(development["traffic_volume"].mean()), 1),
        "final_test_mean_traffic": round(float(test["traffic_volume"].mean()), 1),
        "final_test_mean_random_forest": round(float(test["random_forest"].mean()), 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step3b_last_week.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draw(week, yearly, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def draw(week, yearly, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    actual, forest, last, ink, muted = "#1f2328", "#2a78d4", "#e0702a", "#1f2328", "#6b7280"
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [3, 1]})
    ax.plot(week["date_time"], week["traffic_volume"], color=actual, linewidth=2, label="Số xe thật")
    ax.plot(week["date_time"], week["random_forest"], color=forest, linewidth=2,
            label=f"RandomForest đoán (sai TB {summary['week_mae_random_forest']:.0f} xe)")
    ax.plot(week["date_time"], week["last_week"], color=last, linewidth=1.6, linestyle="--",
            label=f"Cùng giờ tuần trước (sai TB {summary['week_mae_last_week']:.0f} xe)")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%d/%m"))
    ax.set_ylabel("Số xe mỗi giờ", color=muted)
    ax.set_title("Một tuần trong phần dữ liệu model chưa thấy (Glasgow, 12–18/06/2023)", fontsize=12, color=ink, loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    years = [str(y) for y in yearly.index]
    shown = bars.bar(years, yearly.values, color=["#9aa4b2"] * (len(years) - 1) + [actual], width=0.6)
    for bar, value in zip(shown, yearly.values):
        bars.text(bar.get_x() + bar.get_width() / 2, value + 3, f"{value:.0f}", ha="center", color=ink, fontsize=10)
    bars.set_title("Số xe trung bình mỗi giờ, theo năm", fontsize=12, color=ink, loc="left")
    bars.set_ylim(0, max(yearly.values) * 1.2)
    for axis in (ax, bars):
        axis.tick_params(colors=ink, labelsize=10)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130)


if __name__ == "__main__":
    main()
