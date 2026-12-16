"""E6 step 3c: give the RandomForest one more input, "traffic at the same hour last week".

Tests the user's idea from step 3b: start near last week's number, then adjust by hour/day/weather.
Same system RandomForest, data preparation and split as steps 2-3; two inputs are added:
  last_week_traffic  - traffic_volume 168 hours earlier (known when forecasting up to one week ahead)
  last_week_holiday  - whether that hour last week was a holiday
A fourth method follows the user's wording literally: start from last week's number and let the model
learn only the change (target = traffic - last_week_traffic; forecast = last week + predicted change).
Hours whose previous week is missing are left out of training and of every score below, so the
three methods are compared on exactly the same hours. Nothing touches the database, storage or cluster.

Usage (from the repository root):
    python experiments/scripts/e6_step3c_add_last_week.py
Writes experiments/outputs/e6/step3c_add_last_week.json and experiments/figures/e6_step3c_add_last_week.png.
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
TRAIN_START, TRAIN_END, SEEDS = "2019-10-01", "2023-10-01", (42, 7, 2026)
EXPLAIN = "2023-06-12 08:00"   # the Monday 8 am of step 2
OUT = ROOT / "experiments/outputs/e6"
FIGURE = ROOT / "experiments/figures/e6_step3c_add_last_week.png"
EXTRA = ["last_week_traffic", "last_week_holiday"]
LABELS = {"hour": "Time of day", "hour_sin": "Time of day", "hour_cos": "Time of day", "day": "Day of week",
          "is_weekend": "Day of week", "month": "Month", "is_holiday": "Holiday", "temperature": "Temperature",
          "humidity": "Humidity", "air_pollution_index": "Air pollution", "wind_speed": "Wind speed",
          "wind_direction": "Wind direction", "visibility_in_miles": "Visibility", "dew_point": "Dew point",
          "rain_p_h": "Rainfall", "snow_p_h": "Snowfall", "clouds_all": "Cloud cover",
          "last_week_traffic": "Traffic last week (mới)", "last_week_holiday": "Holiday last week (mới)"}


def label(column):
    return "Weather conditions" if column.startswith("weather_type_") else LABELS.get(column, column)


def main():
    import shap
    df = preprocess(load_observed_target_data(str(DATA)))
    df = df[(df["date_time"] >= TRAIN_START) & (df["date_time"] < TRAIN_END)].copy()
    traffic = df.set_index("date_time")["traffic_volume"]
    holiday = df.set_index("date_time")["is_holiday"]
    previous = df["date_time"] - pd.Timedelta(hours=168)
    df["last_week_traffic"] = traffic.reindex(previous).to_numpy()
    df["last_week_holiday"] = holiday.reindex(previous).to_numpy()
    # Split first (same rows and boundaries as steps 2-3), then drop hours without a previous week.
    train_part, val_part, test_part = split_data(df, final_test_ratio=0.15)
    development = pd.concat([train_part, val_part], ignore_index=True).sort_values("date_time").dropna(subset=EXTRA)
    test = test_part.dropna(subset=EXTRA)
    dropped = ["traffic_volume", "date_time"]
    y_dev, y_test = development["traffic_volume"], test["traffic_volume"].to_numpy()
    affected = ((test["is_holiday"] == 1) | (test["last_week_holiday"] == 1)).to_numpy()

    def scores(predictions):
        error = np.abs(y_test - predictions)
        return {"all": float(error.mean()), "holiday_weeks": float(error[affected].mean()),
                "normal": float(error[~affected].mean())}

    methods = {"Chép cùng giờ tuần trước": [scores(test["last_week_traffic"].to_numpy())]}
    models = {}
    for name, columns in (("RandomForest hiện tại", [c for c in development.columns if c not in dropped + EXTRA]),
                          ("RandomForest + số xe tuần trước", [c for c in development.columns if c not in dropped])):
        methods[name] = []
        for seed in SEEDS:
            model = train_random_forest(development[columns], y_dev, seed)
            methods[name].append(scores(model.predict(test[columns])))
            print(f"{name:34s} seed {seed:5d}  MAE {methods[name][-1]['all']:6.2f}", flush=True)
        models[name] = (model, columns)
    name, columns = "RandomForest đoán phần chênh so với tuần trước", [c for c in development.columns if c not in dropped]
    methods[name] = []
    for seed in SEEDS:
        change = train_random_forest(development[columns], y_dev - development["last_week_traffic"], seed)
        methods[name].append(scores(test["last_week_traffic"].to_numpy() + change.predict(test[columns])))
        print(f"{name:34s} seed {seed:5d}  MAE {methods[name][-1]['all']:6.2f}", flush=True)
    table = []
    for name, runs in methods.items():
        row = {"method": name}
        for key in ("all", "normal", "holiday_weeks"):
            values = [run[key] for run in runs]
            row[key] = round(float(np.mean(values)), 1)
            row[key + "_range"] = [round(min(values), 2), round(max(values), 2)]
        table.append(row)

    model, columns = models["RandomForest + số xe tuần trước"]
    explainer = shap.TreeExplainer(model)
    row = test[test["date_time"] == pd.Timestamp(EXPLAIN)]
    X = row[columns].astype(float)
    values = explainer.shap_values(X, check_additivity=True)[0]
    groups = {}
    for column, value in zip(columns, values):
        groups[label(column)] = groups.get(label(column), 0.0) + float(value)
    explained = {"time": EXPLAIN, "average_prediction": round(float(np.ravel(explainer.expected_value)[0]), 1),
                 "prediction": round(float(model.predict(X)[0]), 1), "actual": int(row["traffic_volume"].iloc[0]),
                 "last_week_traffic": int(row["last_week_traffic"].iloc[0]),
                 "contributions": dict(sorted(((k, round(v, 1)) for k, v in groups.items()), key=lambda i: -abs(i[1])))}
    summary = {"data": str(DATA.relative_to(ROOT)), "seeds": list(SEEDS), "extra_inputs": EXTRA,
               "test_hours": int(len(test)), "holiday_week_hours": int(affected.sum()),
               "development_rows": int(len(development)), "mae": table, "explained_hour": explained}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step3c_add_last_week.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draw(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def draw(summary, shown=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, up, down = "#1f2328", "#6b7280", "#2a78d4", "#e0702a"
    colours = {"Chép cùng giờ tuần trước": "#e0702a", "RandomForest hiện tại": "#9aa4b2",
               "RandomForest + số xe tuần trước": "#7fb2ea",
               "RandomForest đoán phần chênh so với tuần trước": "#1f5fae"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    groups = (("all", "Mọi giờ"), ("normal", "Tuần bình thường"), ("holiday_weeks", "Tuần có ngày lễ"))
    width = 0.2
    for index, row in enumerate(summary["mae"]):
        xs = [g + (index - 1.5) * width for g in range(len(groups))]
        heights = [row[key] for key, _ in groups]
        bars = left.bar(xs, heights, width=width * 0.92, color=colours[row["method"]], label=row["method"])
        for bar, value in zip(bars, heights):
            left.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value:.0f}", ha="center", color=ink, fontsize=8)
    left.set_xticks(range(len(groups)), [name for _, name in groups])
    left.set_ylabel("Sai số trung bình mỗi giờ (MAE, số xe)", color=muted)
    left.set_title("Sai số trên phần dữ liệu model chưa thấy — thấp hơn là tốt hơn", fontsize=11, color=ink, loc="left")
    left.legend(frameon=False, fontsize=9, loc="upper left")
    left.set_ylim(0, max(max(r["holiday_weeks"], r["all"]) for r in summary["mae"]) * 1.45)

    case = summary["explained_hour"]
    items = list(case["contributions"].items())
    top, rest = items[:shown], items[shown:]
    if rest:
        top.append((f"{len(rest)} thông tin khác", sum(v for _, v in rest)))
    names, values = [n for n, _ in top][::-1], [v for _, v in top][::-1]
    limit = max(abs(v) for v in values) * 1.35
    bars = right.barh(names, values, color=[up if v >= 0 else down for v in values], height=0.6)
    for bar, value in zip(bars, values):
        right.text(value + (limit * 0.02 if value >= 0 else -limit * 0.02), bar.get_y() + bar.get_height() / 2,
                   f"{value:+.0f} xe", va="center", ha="left" if value >= 0 else "right", color=ink, fontsize=10)
    right.axvline(0, color=muted, linewidth=1)
    right.set_xlim(-limit, limit)
    right.set_title(f"Thứ Hai 12/06/2023, 8 giờ — model mới giải thích\nTrung bình {case['average_prediction']:.0f} xe → đoán "
                    f"{case['prediction']:.0f} xe (thật {case['actual']}, tuần trước {case['last_week_traffic']})",
                    fontsize=11, color=ink, loc="left")
    right.set_xlabel("Số xe cộng thêm (xanh) / trừ đi (cam) so với mức trung bình", color=muted)
    for axis in (left, right):
        axis.tick_params(colors=ink, labelsize=10)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.suptitle("Thêm \"số xe cùng giờ tuần trước\" cho RandomForest (Glasgow, 3 seed)", fontsize=12, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130)


if __name__ == "__main__":
    main()
