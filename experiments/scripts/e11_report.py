"""E11 figures, drawn from the saved results; nothing is trained.

The example week comes from the exploration group (Glasgow GD1501_A, stable year): the ordinary week whose errors are
closest to those of the whole year, so it is not picked by eye. It needs outputs/e11/fits (e11_fits.py --group probe);
without them the saved week is drawn.
Output: outputs/e11/example_week.csv, figures/E11-1..E11-3
"""
import pandas as pd

import e11_common as e11
from e10_report import BLUE, GREY, INK, MUTED, ORANGE, clean, comma, plt, save_figure
from e11_common import e10

GREEN, PINK = "#00b894", "#c2378b"
WAYS = (("week", "Cùng giờ tuần trước", GREY, "s"), ("old", "Mạng cũ, tự đoán cả ngày", ORANGE, "D"),
        ("lightgbm", "LightGBM", GREEN, "^"), ("new", "Mạng mới", BLUE, "o"))
EXAMPLE = ("GD1501_A ổn định", "GRU")
SEEN = ("Mạng cũ, được biết số xe thật của giờ ngay trước", "Mạng cũ, tự đoán cả ngày từ 00:00", "Mạng mới, đoán cả ngày từ 00:00")


def example_week():
    from e11_step2_score import HOUR, OLD, forecasts, seed_way
    situation, network = EXAMPLE
    dataset, start, end = e10.PROBE[situation]
    data = e10.load(dataset)
    hours = e10.scored_hours(data, start, end)
    table = forecasts("probe", situation, network, "day").pivot(index="date_time", columns="name", values="forecast").loc[hours]
    table = table[[HOUR, OLD, seed_way(e10.SEED)]].set_axis(["knowing", "old", "new"], axis=1)
    table.insert(0, "actual", data.tables["new"].loc[hours, data.target].astype(float))
    error, monday = table.sub(table.actual, axis=0).abs().drop(columns="actual"), hours.normalize() - pd.to_timedelta(hours.dayofweek, unit="D")
    weekly = error.groupby(monday).sum().div(table.actual.groupby(monday).sum(), axis=0) * 100
    whole = weekly[(hours.to_series().groupby(monday).size() == 168)]
    year = 100 * error.sum() / table.actual.sum()
    week = (whole / year).sub(1).abs().max(axis=1).idxmin()
    print("whole year", year.round(1).to_dict(), "week of", week.date(), whole.loc[week].round(1).to_dict())
    e11.save(table.loc[week:week + 7 * e10.DAY - pd.Timedelta(hours=1)].reset_index(), "example_week.csv", digits=1)


def figure_example(table):
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True, sharey=True)
    for ax, way, title, color in zip(axes, ("knowing", "old", "new"), SEEN, (GREY, ORANGE, BLUE)):
        ax.plot(table.index, table.actual, color=INK, lw=1.8, label="Thực tế")
        ax.plot(table.index, table[way], color=color, lw=2, label="Dự báo")
        ax.set_title(f"{title}: sai {comma(e10.wape(table.actual, table[way]))}%", loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.16))
        ax.set_ylim(0, None)
        ax.set_xlim(table.index[0], table.index[-1])
        clean(ax)
    days = pd.date_range(table.index[0], periods=7)
    for ax in axes:
        for day in days[1:]:
            ax.axvline(day, color="#e0e0e0", lw=0.8, zorder=0)
    axes[-1].set_xticks(days + pd.Timedelta(hours=12), [f"{name}\n{day:%d/%m}" for name, day in zip(
        ("Thứ hai", "Thứ ba", "Thứ tư", "Thứ năm", "Thứ sáu", "Thứ bảy", "Chủ nhật"), days)])
    axes[1].set_ylabel("Số xe mỗi giờ", color=INK)
    fig.suptitle(f"Glasgow GD1501_A, tuần {days[0]:%d/%m/%Y}, {EXAMPLE[1]}", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    save_figure(fig, "E11-1-hai-bai-toan.png")


def figure_scores(table):
    situations = list(e10.SCORING)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, sharex=True)
    for ax, network in zip(axes, e11.NETWORKS):
        part = table[table.network == network].set_index("situation").loc[situations]
        for y, (_, row) in enumerate(part.iterrows()):
            values = [row[f"{way}_wape"] for way, *_ in WAYS]
            ax.plot([min(values), max(values)], [y, y], color="#dddddd", lw=2, zorder=1)
            ax.annotate(comma(row.new_wape), (row.new_wape, y), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=8.5, color=INK)
        for way, label, color, marker in WAYS:
            ax.scatter(part[f"{way}_wape"], range(len(part)), s=64, color=color, marker=marker, edgecolor="white",
                       linewidth=1.2, label=label, zorder=4 if way == "new" else 3)
        ax.set_title(network, loc="left", fontsize=11, color=INK)
        ax.set_yticks(range(len(part)), part.index, color=INK)
        ax.set_ylim(-0.5, len(part) - 0.35)
        ax.set_xlim(0, None)
        ax.set_xlabel("WAPE (%), càng thấp càng tốt", color=INK)
        clean(ax, "x")
    fig.suptitle("Dữ liệu thật của nhóm chấm, mọi cách đều dự báo cả ngày lúc 00:00 (số ghi trên hình là mạng mới)", x=0.01,
                 ha="left", fontsize=11, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(fig, "E11-2-nhom-cham.png")


def figure_horizon(table):
    lines = (("week", "Lặp lại tuần trước", GREY, "--"), ("lightgbm", "LightGBM", GREEN, "-"), ("LSTM", "LSTM mới", PINK, "-"), ("GRU", "GRU mới", BLUE, "-"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for ax, situation in zip(axes.flat, e10.SCORING):
        part = table[table.situation == situation]
        wide = part.pivot(index="day_ahead", columns="network", values="new_wape")
        wide[["week", "lightgbm"]] = part[part.network == "GRU"].set_index("day_ahead")[["week_wape", "lightgbm_wape"]]
        ax.axvspan(0.5, 7.5, color="#f4f4f4", zorder=0)
        for way, label, color, style in lines:
            ax.plot(wide.index, wide[way], color=color, lw=1.8, ls=style, label=label)
        ax.set_ylim(0, 1.12 * wide.to_numpy().max())
        ax.set_xlim(0.5, 30.5)
        ax.set_xticks([1, 7, 14, 21, 30])
        ax.yaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
        ax.set_title(situation, loc="left", fontsize=10.5, color=INK)
        clean(ax)
    axes[0, 0].text(8.2, 1.2, "← nền xám: 7 ngày nối tiếp", fontsize=8.5, color=MUTED)
    fig.text(0.52, 0.052, "Dự báo cho ngày thứ mấy (1 = hôm nay, dự báo lúc 00:00)", ha="center", fontsize=10, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("WAPE (%), thấp là tốt", color=INK)
    fig.suptitle("Dự báo xa 1 đến 30 ngày", x=0.01, ha="left", fontsize=11, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    save_figure(fig, "E11-3-du-bao-xa.png")


def main():
    if any((e11.OUT / "fits").glob("GD1501_A_ổn_định.*")):
        example_week()
    figure_example(pd.read_csv(e11.OUT / "example_week.csv", parse_dates=["date_time"]).set_index("date_time"))
    for name, draw in (("step2_score.csv", figure_scores), ("step3_horizon.csv", figure_horizon)):
        if (e11.OUT / name).exists():
            draw(pd.read_csv(e11.OUT / name))


if __name__ == "__main__":
    main()
