"""E10 figures, drawn from the saved results of steps 2 and 3; only the example week is computed here.

The example week is the one the design quotes: GD1351_R from 06/04/2020, two weeks after the lockdown, with LightGBM
models trained on the data before 01/03/2020, so neither has learned a single day of the lockdown.
Output: outputs/e10/example_week.csv, figures/E10-1..E10-3
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import e10_common as e10

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
WAYS = (("week", "Cùng giờ tuần trước", GREY, "s"), ("old", "Cây cũ", ORANGE, "D"), ("new", "Cây mới", BLUE, "o"))


def clean(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)


def comma(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def save_figure(fig, name):
    fig.savefig(e10.FIG / name, dpi=150)
    plt.close(fig)
    print(f"wrote figures/{name}")


def example_week(start="2020-04-06", trained="2020-03-01"):
    data, day = e10.load("GD1351_R"), pd.Timestamp(trained)
    hours = e10.scored_hours(data, start, pd.Timestamp(start) + 7 * e10.DAY)
    table = pd.DataFrame({"actual": data.tables["new"].loc[hours, data.target],
                          "week": data.tables["new"].loc[hours, data.last_week],
                          **{kind: e10.predict(data, kind, e10.fit(data, kind, "LightGBM", day), hours) for kind in ("old", "new")}},
                         index=pd.DatetimeIndex(hours, name="date_time"))
    e10.save(table.reset_index(), "example_week.csv", digits=1)
    print(table.loc["2020-04-06 17:00"].round(0).to_dict(),
          {way: round(e10.wape(table.actual, table[way]), 1) for way, *_ in WAYS})
    return table


def figure_example(table):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    table = table.reindex(pd.date_range(table.index[0], table.index[-1], freq="h"))   # a missing hour is a gap
    ax.plot(table.index, table.actual, color=INK, lw=2, label="Thực tế")
    for way, label, color, _ in WAYS:
        ax.plot(table.index, table[way], color=color, lw=2, ls="--" if way == "week" else "-", label=label)
    days = pd.date_range(table.index[0], periods=7)
    ax.set_xticks(days + pd.Timedelta(hours=12), [f"{name}\n{day:%d/%m}" for name, day in zip(
        ("Thứ hai", "Thứ ba", "Thứ tư", "Thứ năm", "Thứ sáu", "Thứ bảy", "Chủ nhật"), days)])
    for day in days[1:]:
        ax.axvline(day, color="#e0e0e0", lw=0.8, zorder=0)
    ax.set_ylim(0, None)
    ax.set_ylabel("Số xe mỗi giờ", color=INK)
    ax.set_title("Glasgow GD1351_R, tuần 06/04/2020 (hai tuần sau phong tỏa); hai mô hình chỉ học đến hết 29/02/2020",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    clean(ax)
    fig.tight_layout()
    save_figure(fig, "E10-1-tuan-06-04-2020.png")


def figure_scores(table):
    algorithms, situations = ("LightGBM", "XGBoost", "RandomForest"), list(e10.SCORING)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, sharex=True)
    for ax, algorithm in zip(axes, algorithms):
        part = table[table.algorithm == algorithm].set_index("situation").loc[situations]
        for y, (_, row) in enumerate(part.iterrows()):
            values = [row[f"{way}_wape"] for way, *_ in WAYS]
            ax.plot([min(values), max(values)], [y, y], color="#dddddd", lw=2, zorder=1)
            ax.annotate(comma(row.new_wape), (row.new_wape, y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK)
        for way, label, color, marker in WAYS:
            ax.scatter(part[f"{way}_wape"], range(len(part)), s=64, color=color, marker=marker, edgecolor="white",
                       linewidth=1.2, label=label, zorder=3)
        ax.set_title(algorithm, loc="left", fontsize=11, color=INK)
        ax.set_yticks(range(len(part)), part.index, color=INK)
        ax.set_ylim(-0.5, len(part) - 0.35)
        ax.set_xlim(0, None)
        clean(ax, "x")
    axes[1].set_xlabel("WAPE (%), càng thấp càng tốt", color=INK)
    fig.suptitle("Dữ liệu thật của nhóm chấm: đầu vào mới (số ghi trên hình) so với hai cách còn lại", x=0.01, ha="left",
                 fontsize=11, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(fig, "E10-2-nhom-cham.png")


def figure_horizon(table):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for ax, situation in zip(axes.flat, e10.SCORING):
        part = table[table.situation == situation].set_index("day_ahead")
        ax.axvspan(0.5, 7.5, color="#f4f4f4", zorder=0)
        for way, label, color, _ in WAYS:
            ax.plot(part.index, part[f"{way}_wape"], color=color, lw=2.4 if way == "new" else 1.8,
                    ls="--" if way == "week" else "-", label=label)
        ax.set_ylim(0, 1.12 * max(part[f"{way}_wape"].max() for way, *_ in WAYS))
        ax.set_xlim(0.5, 30.5)
        ax.set_xticks([1, 7, 14, 21, 30])
        ax.set_title(situation, loc="left", fontsize=10.5, color=INK)
        clean(ax)
    axes[0, 0].text(8.2, 1.2, "← nền xám: 7 ngày nối tiếp", fontsize=8.5, color=MUTED)
    fig.text(0.52, 0.052, "Dự báo cho ngày thứ mấy (1 = hôm nay, dự báo lúc 00:00)", ha="center", fontsize=10, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("WAPE (%), thấp là tốt", color=INK)
    fig.suptitle("Dự báo xa 1 đến 30 ngày, LightGBM (cây cũ được biết trước thời tiết thật của cả 30 ngày)", x=0.01,
                 ha="left", fontsize=11, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    save_figure(fig, "E10-3-du-bao-xa.png")


def main():
    figure_example(example_week())
    figure_scores(pd.read_csv(e10.OUT / "step2_score.csv"))
    figure_horizon(pd.read_csv(e10.OUT / "step3_horizon.csv"))


if __name__ == "__main__":
    main()
