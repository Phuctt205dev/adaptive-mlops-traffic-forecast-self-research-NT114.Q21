"""E8 figures: bike-rental forecasts of the active GRU on December 2012 (Washington).

Reads outputs/e8/replay_dec2012.json (Model Quality replay measured on production) and the
bike CSV in data/real/ for the "same hour last week" baseline. Writes figures/E8-*.png and
prints the month's numbers used in E8-bai-toan-thue-xe.md.
Run from the repo root: python experiments/scripts/e8_figures.py
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.dates  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPLAY = ROOT / "experiments/outputs/e8/replay_dec2012.json"
CSV = ROOT / "data/real/bike-sharing-dc/BikeRentals_Washington_DC_2011_2012.csv"
FIGURES = ROOT / "experiments/figures"
ACTUAL, MODEL, BASELINE = "#191919", "#257de0", "#f47230"  # text ink; series slots 1 and 2
MUTED = "#666666"


def load_points() -> pd.DataFrame:
    replay = json.loads(REPLAY.read_text(encoding="utf-8"))
    points = [point for window in replay["windows"].values() for point in window["points"]]
    frame = pd.DataFrame(points).dropna(subset=["reference", "prediction"])
    frame["local"] = pd.to_datetime(frame["forecast_for"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    rentals = pd.read_csv(CSV, parse_dates=["date_time"]).set_index("date_time")["rentals"]
    frame["last_week"] = (frame["local"] - pd.Timedelta(hours=168)).map(rentals)
    return frame.sort_values("local").reset_index(drop=True)


def style(axis, ylabel):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#bbbbbb")
    axis.tick_params(colors=MUTED, labelsize=9)
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_ylabel(ylabel, color=MUTED, fontsize=9)


def week_figure(frame: pd.DataFrame):
    week = frame[(frame["local"] >= "2012-12-03") & (frame["local"] < "2012-12-10")]
    figure, axis = plt.subplots(figsize=(10, 4.2), dpi=150)
    axis.plot(week["local"], week["reference"], color=ACTUAL, linewidth=2, label="Thực tế")
    axis.plot(week["local"], week["prediction"], color=MODEL, linewidth=2, label="GRU (hệ thống dự báo)")
    axis.plot(week["local"], week["last_week"], color=BASELINE, linewidth=2, linestyle=(0, (4, 2)),
              label="Giờ này tuần trước")
    style(axis, "Lượt thuê / giờ")
    axis.set_ylim(bottom=0)
    days = ("T2", "T3", "T4", "T5", "T6", "T7", "CN")
    axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda value, _: (lambda day: f"{days[day.weekday()]} {day:%d/%m}")(matplotlib.dates.num2date(value))))
    axis.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    mae = (week["prediction"] - week["reference"]).abs().mean()
    base = (week["last_week"] - week["reference"]).abs().mean()
    axis.set_title(f"Tuần 03–09/12/2012: MAE GRU {mae:.1f}, giờ này tuần trước {base:.1f} lượt/giờ",
                   loc="left", fontsize=11, color=ACTUAL)
    figure.tight_layout()
    figure.savefig(FIGURES / "E8-1-tuan-03-09-12-2012.png")
    plt.close(figure)
    return mae, base


def daily_figure(frame: pd.DataFrame):
    frame = frame.dropna(subset=["last_week"]).copy()
    frame["day"] = frame["local"].dt.normalize()
    daily = frame.groupby("day").apply(lambda day: pd.Series({
        "model": (day["prediction"] - day["reference"]).abs().mean(),
        "baseline": (day["last_week"] - day["reference"]).abs().mean(),
    }), include_groups=False)
    figure, axis = plt.subplots(figsize=(10, 3.8), dpi=150)
    axis.plot(daily.index, daily["model"], color=MODEL, linewidth=2, marker="o", markersize=4)
    axis.plot(daily.index, daily["baseline"], color=BASELINE, linewidth=2, marker="o", markersize=4,
              linestyle=(0, (4, 2)))
    last = daily.index[-1]
    axis.annotate("GRU", (last, daily["model"].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                  color=ACTUAL, fontsize=9, va="center")
    axis.annotate("Giờ này tuần trước", (last, daily["baseline"].iloc[-1]), xytext=(6, 0),
                  textcoords="offset points", color=ACTUAL, fontsize=9, va="center")
    style(axis, "MAE trong ngày (lượt / giờ)")
    axis.set_ylim(bottom=0)
    axis.set_xlim(right=last + pd.Timedelta(days=4))
    axis.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
    better = int((daily["model"] < daily["baseline"]).sum())
    axis.set_title(f"Sai số từng ngày tháng 12/2012: GRU tốt hơn cách đoán tuần trước {better}/{len(daily)} ngày",
                   loc="left", fontsize=11, color=ACTUAL)
    figure.tight_layout()
    figure.savefig(FIGURES / "E8-2-sai-so-tung-ngay-12-2012.png")
    plt.close(figure)
    return better, len(daily)


def main():
    frame = load_points()
    paired = frame.dropna(subset=["last_week"])
    error = (frame["prediction"] - frame["reference"]).abs()
    print("hours", len(frame), "MAE %.2f" % error.mean(),
          "WAPE %.1f%%" % (error.sum() / frame["reference"].abs().sum() * 100),
          "mean actual %.1f" % frame["reference"].mean())
    model = (paired["prediction"] - paired["reference"]).abs().mean()
    base = (paired["last_week"] - paired["reference"]).abs().mean()
    print("paired", len(paired), "GRU %.2f" % model, "last week %.2f" % base, "change %.1f%%" % ((model - base) / base * 100))
    print("bounded to 0:", int((frame["prediction"] == 0).sum()), "hours")
    print("week 03-09/12 MAE GRU %.1f, last week %.1f" % week_figure(frame))
    print("days GRU better: %d/%d" % daily_figure(frame))


if __name__ == "__main__":
    main()
