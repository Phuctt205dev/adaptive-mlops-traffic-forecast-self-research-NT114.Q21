"""E6 step 2: why did the model predict this number for one hour?

Trains the system's RandomForest (src.pipeline data preparation + src.train, same as the website's
tree branch; see e1_run_models.py) on Glasgow, then asks SHAP to split two predictions from the final
test period into "average prediction + what each input added or removed".
Nothing touches the database, object storage or the cluster.

Usage (from the repository root):
    python experiments/scripts/e6_step2_one_hour.py
Writes experiments/outputs/e6/step2_one_hour.json and experiments/figures/e6_step2_one_hour.png.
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
OUT = ROOT / "experiments/outputs/e6"
FIGURE = ROOT / "experiments/figures/e6_step2_one_hour.png"
# Same names as the website's Feature Importance page (backend/app/services/feature_importance.py).
LABELS = {"hour": "Time of day", "hour_sin": "Time of day", "hour_cos": "Time of day",
          "day": "Day of week", "is_weekend": "Day of week", "month": "Month", "is_holiday": "Holiday",
          "temperature": "Temperature", "humidity": "Humidity", "air_pollution_index": "Air pollution",
          "wind_speed": "Wind speed", "wind_direction": "Wind direction", "visibility_in_miles": "Visibility",
          "dew_point": "Dew point", "rain_p_h": "Rainfall", "snow_p_h": "Snowfall", "clouds_all": "Cloud cover"}
DAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật"]


def label(column):
    return "Weather conditions" if column.startswith("weather_type_") else LABELS.get(column, column)


def pick(test, weekday, hour):
    """The matching hour nearest the middle of the final test period, skipping holidays."""
    rows = test[(test["date_time"].dt.dayofweek == weekday) & (test["date_time"].dt.hour == hour) & (test["is_holiday"] == 0)]
    middle = test["date_time"].min() + (test["date_time"].max() - test["date_time"].min()) / 2
    return rows.iloc[(rows["date_time"] - middle).abs().argsort().iloc[0]]


def main():
    import shap
    df = preprocess(load_observed_target_data(str(DATA)))
    df = df[(df["date_time"] >= TRAIN_START) & (df["date_time"] < TRAIN_END)].copy()
    train_part, val_part, test_part = split_data(df, final_test_ratio=0.15)
    development = pd.concat([train_part, val_part], ignore_index=True).sort_values("date_time")
    dropped = ["traffic_volume", "date_time"]
    X_dev, y_dev = development.drop(dropped, axis=1), development["traffic_volume"]
    model = train_random_forest(X_dev, y_dev, SEED)
    explainer = shap.TreeExplainer(model)
    base = float(np.ravel(explainer.expected_value)[0])

    cases = []
    for weekday, hour in ((0, 8), (6, 3)):
        row = pick(test_part, weekday, hour)
        X = row.drop(dropped).to_frame().T.astype(float)[X_dev.columns]
        values = explainer.shap_values(X, check_additivity=True)[0]
        groups = {}
        for column, value in zip(X_dev.columns, values):
            groups[label(column)] = groups.get(label(column), 0.0) + float(value)
        prediction = float(model.predict(X)[0])
        cases.append({"time": row["date_time"].strftime("%Y-%m-%d %H:%M"),
                      "title": f"{DAYS[weekday]} {row['date_time']:%d/%m/%Y}, {hour} giờ",
                      "temperature_c": round(float(row["temperature"]) - 273.15, 1),
                      "average_prediction": round(base, 1), "prediction": round(prediction, 1),
                      "actual": int(row["traffic_volume"]),
                      "contributions": dict(sorted(((k, round(v, 1)) for k, v in groups.items()),
                                                   key=lambda item: -abs(item[1])))})

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"data": str(DATA.relative_to(ROOT)), "model": "RandomForest (system tree branch: calendar + weather inputs)",
               "inputs": list(X_dev.columns), "development_rows": len(development),
               "final_test": [str(test_part["date_time"].min()), str(test_part["date_time"].max())], "seed": SEED,
               "cases": cases}
    (OUT / "step2_one_hour.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draw(cases)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def draw(cases, shown=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    up, down, ink, muted = "#2a78d4", "#e0702a", "#1f2328", "#6b7280"   # blue adds cars, orange removes cars
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    limit = max(abs(v) for case in cases for v in case["contributions"].values()) * 1.35
    for ax, case in zip(axes, cases):
        items = list(case["contributions"].items())
        top, rest = items[:shown], items[shown:]
        if rest:
            top.append((f"{len(rest)} thông tin khác", sum(v for _, v in rest)))
        names = [name for name, _ in top][::-1]
        values = [value for _, value in top][::-1]
        bars = ax.barh(names, values, color=[up if v >= 0 else down for v in values], height=0.6)
        for bar, value in zip(bars, values):
            ax.text(value + (limit * 0.02 if value >= 0 else -limit * 0.02), bar.get_y() + bar.get_height() / 2,
                    f"{value:+.0f} xe", va="center", ha="left" if value >= 0 else "right", color=ink, fontsize=10)
        ax.axvline(0, color=muted, linewidth=1)
        ax.set_xlim(-limit, limit)
        ax.set_title(f"{case['title']}\nTrung bình {case['average_prediction']:.0f} xe → model đoán "
                     f"{case['prediction']:.0f} xe (thật: {case['actual']})", fontsize=11, color=ink, loc="left")
        ax.tick_params(colors=ink, labelsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_xlabel("Số xe cộng thêm (xanh) / trừ đi (cam) so với mức trung bình", color=muted)
    axes[1].set_xlabel("Số xe cộng thêm (xanh) / trừ đi (cam) so với mức trung bình", color=muted)
    fig.suptitle("Vì sao RandomForest đoán ra con số này? (Glasgow, dữ liệu thật, giờ model chưa thấy khi train)",
                 fontsize=12, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130)


if __name__ == "__main__":
    main()
