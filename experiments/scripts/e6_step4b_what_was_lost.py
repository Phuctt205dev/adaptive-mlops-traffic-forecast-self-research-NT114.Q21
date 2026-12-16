"""E6 step 4b: on I-94 the selector refused its own proposal. Which dropped input was the costly one?

Hypothesis (from step 4): SHAP is an average over all hours, so a rare but strong input such as Holiday
(about 3% of hours) gets a low score and lands in the dropped tail. Test it two ways, per tree model and
seed, on the final test period (never used for selection):
  1. MAE on holiday hours and on normal hours for: all inputs / the proposal / the proposal + Holiday.
  2. Give back each dropped group alone and see how much of the lost accuracy it recovers.
The proposal for each model and seed is read from step 4 (step4_system_selector.json).
Nothing touches the database, object storage or the cluster.

Usage (from the repository root, after step 4 has finished):
    python experiments/scripts/e6_step4b_what_was_lost.py
Writes experiments/outputs/e6/step4b_what_was_lost.json and experiments/figures/e6_step4b_what_was_lost.png.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src" / "pipeline.py").is_file())
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.feature_selection import columns_for_groups, feature_group  # noqa: E402
from src.pipeline import train_lightgbm, train_random_forest, train_xgboost  # noqa: E402
from src.preprocess import load_observed_target_data, preprocess, split_data  # noqa: E402

PATH, START, END = "data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv", "2012-10-02", "2018-10-01"
TREES = {"RandomForest": train_random_forest, "XGBoost": train_xgboost, "LightGBM": train_lightgbm}
OUT = ROOT / "experiments/outputs/e6"
FIGURE = ROOT / "experiments/figures/e6_step4b_what_was_lost.png"
GROUP_NAMES = {"hour": "Time of day", "day_of_week": "Day of week", "month": "Month", "is_holiday": "Holiday",
               "temperature": "Temperature", "humidity": "Humidity", "air_pollution_index": "Air pollution",
               "wind_speed": "Wind speed", "wind_direction": "Wind direction", "visibility_in_miles": "Visibility",
               "dew_point": "Dew point", "rain_p_h": "Rainfall", "snow_p_h": "Snowfall", "clouds_all": "Cloud cover",
               "weather_type": "Weather conditions"}


def main():
    step4 = json.loads((OUT / "step4_system_selector.json").read_text(encoding="utf-8"))
    runs = [run for run in step4["runs"] if run["dataset"] == "I-94"]
    df = preprocess(load_observed_target_data(str(ROOT / PATH)))
    df = df[(df["date_time"] >= START) & (df["date_time"] < END)].copy()
    train_part, val_part, test_part = split_data(df, final_test_ratio=0.15)
    development = pd.concat([train_part, val_part], ignore_index=True).sort_values("date_time")
    dropped = ["traffic_volume", "date_time"]
    X_dev, y_dev = development.drop(dropped, axis=1), development["traffic_volume"]
    X_test, y_test = test_part.drop(dropped, axis=1), test_part["traffic_volume"].to_numpy()
    holiday = (test_part["is_holiday"] == 1).to_numpy()
    names = list(X_dev.columns)

    def score(trainer, groups, seed):
        columns = columns_for_groups(names, groups)
        error = np.abs(y_test - trainer(X_dev[columns], y_dev, seed).predict(X_test[columns]))
        return {"all": float(error.mean()), "holiday": float(error[holiday].mean()), "normal": float(error[~holiday].mean())}

    rows = []
    for run in runs:
        for model_name, trainer in TREES.items():
            info = run["models"][model_name]
            proposed, lost = info["proposed_groups"], info["dropped_groups"]
            everything = sorted({feature_group(x) for x in names})
            row = {"seed": run["seed"], "model": model_name, "decision": info["decision"], "dropped": lost,
                   "full": score(trainer, everything, run["seed"]), "proposed": score(trainer, proposed, run["seed"])}
            gap = row["proposed"]["all"] - row["full"]["all"]
            row["give_back"] = {}
            for group in lost:
                result = score(trainer, proposed + [group], run["seed"])
                result["recovered_share"] = (row["proposed"]["all"] - result["all"]) / gap if gap > 0 else None
                row["give_back"][group] = result
            print(f"seed {run['seed']:5d} {model_name:12s} full {row['full']['all']:7.1f}  proposal {row['proposed']['all']:7.1f}  "
                  + "  ".join(f"+{g} {v['recovered_share']:.0%}" for g, v in row["give_back"].items() if v["recovered_share"] is not None),
                  flush=True)
            rows.append(row)
    summary = {"data": PATH, "test_rows": int(len(test_part)), "holiday_test_hours": int(holiday.sum()), "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step4b_what_was_lost.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draw(summary)


def draw(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#1f2328", "#6b7280"
    rows = summary["rows"]
    groups = sorted({g for r in rows for g in r["give_back"]})
    share = {g: [r["give_back"][g]["recovered_share"] * 100 for r in rows if g in r["give_back"]
                 and r["give_back"][g]["recovered_share"] is not None] for g in groups}
    order = sorted(groups, key=lambda g: np.mean(share[g]) if share[g] else 0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    means = [np.mean(share[g]) for g in order]
    left.barh([GROUP_NAMES.get(g, g) for g in order], means, color="#2a78d4", height=0.6,
              xerr=[[m - min(share[g]) for g, m in zip(order, means)], [max(share[g]) - m for g, m in zip(order, means)]],
              ecolor=muted, capsize=3)
    for index, value in enumerate(means):
        left.text(max(value, 0) + 3, index, f"{value:.0f}%", va="center", color=ink, fontsize=10)
    left.axvline(0, color=muted, linewidth=1)
    left.set_xlabel("Phần sai số lấy lại được khi trả lại riêng nhóm này (100% = về bằng bản đủ)", color=muted)
    left.set_title("Trả lại từng nhóm bị bỏ: nhóm nào cứu được nhiều nhất?", fontsize=11, color=ink, loc="left")

    labels = (("full", "Đủ thông tin", "#9aa4b2"), ("proposed", "Bản SHAP đề xuất", "#e0702a"))
    keys = (("normal", "Ngày thường"), ("holiday", "Ngày lễ"))
    width = 0.36
    for index, (variant, name, colour) in enumerate(labels):
        values = [np.mean([r[variant][key] for r in rows]) for key, _ in keys]
        bars = right.bar([k + (index - 0.5) * width for k in range(len(keys))], values, width=width * 0.92, color=colour, label=name)
        for bar, value in zip(bars, values):
            right.text(bar.get_x() + bar.get_width() / 2, value * 1.01 + 5, f"{value:.0f}", ha="center", color=ink, fontsize=10)
    right.set_xticks(range(len(keys)), [name for _, name in keys])
    right.set_ylabel("Sai số trung bình mỗi giờ (MAE, số xe)", color=muted)
    right.set_title(f"Sai số ngày thường và ngày lễ ({summary['holiday_test_hours']} giờ lễ trong phần chấm)",
                    fontsize=11, color=ink, loc="left")
    right.legend(frameon=False, fontsize=10, loc="upper left")
    for axis in (left, right):
        axis.tick_params(colors=ink, labelsize=10)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.suptitle("I-94: bộ chọn đã bỏ nhầm thông tin gì? (3 model cây × 3 seed)", fontsize=12, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=130)


if __name__ == "__main__":
    main()
