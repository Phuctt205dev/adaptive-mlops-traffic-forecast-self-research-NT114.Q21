"""E14 figures: what a wider fallback schedule costs and saves, and on which days the system retrains.
Reads outputs/e14/step3_LightGBM.csv and step3_XGBoost.csv, the two types of model that ran with every schedule.
Output: figures/E14-1-danh-doi.png, figures/E14-2-ngay-train.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

import e14_common as e14
from e14_common import LEVELS, NOW, SCHEDULE, e10
from e14_step3_score import COVID, MEAN_LIMIT, chosen
from e14_step6_confirm import EVERY

INK, MUTED, BLUE, GRAY, GRID = "#1f2328", "#59636e", "#2a78d6", "#9aa3ad", "#e4e7eb"
LOCKDOWN = pd.Timestamp("2020-03-24")
plt.rcParams["font.family"] = "DejaVu Sans"


def percent(value):
    return f"{value:+.1f}%".replace(".", ",").replace("-", "−")


def clean(ax):
    ax.tick_params(length=0, colors=MUTED)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def trade_off(table):
    """Error against retrains, one point a schedule: the whole year, and the 11 weeks after the lockdown."""
    above, below, right = ((5, 6), "left", "bottom"), ((0, -9), "center", "top"), ((9, 0), "left", "center")     # where a label goes
    notes = {NOW: "trước đây", EVERY: "mới", chosen(): "trượt"}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), dpi=160)
    panels = ((axes[0], "Cả năm (7 tình huống)", table, "wape", {168: above, 112: right, 84: ((9, 5), "left", "center"), 56: above, 42: above, 28: above}, {28: below}),
              (axes[1], "Riêng 11 tuần sau phong tỏa (2 trạm Glasgow)", table[table.situation.isin(COVID)], "wape_after_lockdown", {56: above, 42: above, 28: above},
               {168: below, 112: above, 84: below, 56: above, 42: above, 28: above}))
    for ax, text, part, column, on_blue, on_gray in panels:
        change = e14.change(part, column=column).mean().drop(0, level="every")          # 0 = no schedule, far outside
        count = part.groupby(["way", "every"]).retrains.mean().drop(0, level="every")
        for way, color, name, labels in ((SCHEDULE, GRAY, "chỉ có lịch cố định", on_gray), (LEVELS, BLUE, "ba mức + lịch dự phòng", on_blue)):
            ax.plot(count[way], change[way], color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, zorder=3, label=name)
            for days, (offset, ha, va) in labels.items():
                noted = way == LEVELS and days in notes and ax is axes[0]
                ax.annotate(f"{days} ngày ({notes[days]})" if noted else f"{days} ngày", (count[way][days], change[way][days]), xytext=offset, textcoords="offset points",
                            ha=ha, va=va, color=INK if way == LEVELS else MUTED, fontsize=9, fontweight="bold" if noted else "normal", zorder=5)
        top = change[[LEVELS, SCHEDULE]].max()
        ax.set(xlim=(0, 20), xticks=range(0, 21, 4), ylim=(-.1 * top, 1.13 * top))
        ax.yaxis.set_major_formatter(lambda value, _: percent(value).replace(",0", "") if value else "0%")
        ax.axhline(0, color=INK, lw=1)
        ax.set_title(text, loc="left", color=INK, fontsize=10.5, pad=8)
        ax.set_xlabel("Số lần train lại mỗi năm", color=MUTED, fontsize=9.5)
        ax.grid(axis="y", color=GRID, lw=.8)
        clean(ax)
    axes[0].axhline(MEAN_LIMIT, color=MUTED, lw=1, ls=(0, (4, 3)))
    axes[0].text(20, MEAN_LIMIT + .06, f"giới hạn {percent(MEAN_LIMIT)}", ha="right", va="bottom", color=MUTED, fontsize=9)
    axes[0].set_ylabel("Sai số tăng thêm so với ba mức + lịch 28 ngày", color=MUTED, fontsize=9.5)
    axes[1].annotate("84, 112 và 168 ngày", (count[LEVELS][84], change[LEVELS][84]), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", color=INK, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="upper right")
    fig.suptitle("Cả năm, ba mức ngang một lịch cố định; ngay sau biến cố, ba mức sai ít hơn rõ", x=.012, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(.012, .9, "Mỗi chấm là một lịch. Trung bình LightGBM và XGBoost trên nhóm chấm. Càng xuống dưới và càng sang trái càng tốt.", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, .945), w_pad=3)
    fig.savefig(e10.FIG / "E14-1-danh-doi.png")


def retrain_days(table):
    """The days on which a LightGBM would have been trained again, in a year with the lockdown and in a stable year."""
    table = table[(table.algorithm == "LightGBM") & (table.turn == e14.TURNS)].set_index(["situation", "way", "every"])
    ways = ((LEVELS, EVERY, f"Ba mức + lịch {EVERY} ngày\n(mới)"), (LEVELS, NOW, f"Ba mức + lịch {NOW} ngày\n(trước đây)"), (SCHEDULE, NOW, f"Chỉ lịch {NOW} ngày"))
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 5.3), dpi=160)
    for ax, situation, text in zip(axes, ("GD1351_R COVID", "GD1351_R ổn định"), ("năm có phong tỏa", "năm ổn định")):
        start, end = map(pd.Timestamp, e14.SCORING[situation][1:])
        for y, (way, days, _) in enumerate(ways):
            record = table.loc[(situation, way, days)]
            ax.plot([start, end], [y, y], color=GRID, lw=1.5, zorder=1)
            for day in record.days.split():
                by_levels = day.endswith("*")
                ax.scatter(pd.Timestamp(day.rstrip("*")), y, s=95 if by_levels else 60, color=BLUE if by_levels else GRAY, edgecolors="white", linewidths=1.2, zorder=4 if by_levels else 3)
            ax.text(end + pd.Timedelta(days=9), y, f"{record.retrains} lần", va="center", color=INK, fontsize=10, fontweight="bold")
        if start < LOCKDOWN < end:
            ax.axvline(LOCKDOWN, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
            ax.text(LOCKDOWN + pd.Timedelta(days=3), len(ways) - .42, "phong tỏa từ 24/03", color=MUTED, fontsize=9, va="center")
        ax.set_yticks(range(len(ways)), [name for *_, name in ways], fontsize=9.5)
        ax.set(ylim=(-.5, len(ways) - .2), xlim=(start - pd.Timedelta(days=4), end + pd.Timedelta(days=40)))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
        ax.set_title(f"Trạm GD1351_R, {text}", loc="left", color=INK, fontsize=10.5, pad=4)
        clean(ax)
        ax.tick_params(axis="y", colors=INK)
    marks = [plt.Line2D([], [], marker="o", ls="", ms=size, color=color, mec="white") for size, color in ((10, BLUE), (8, GRAY))]
    fig.legend(marks, ["do ba mức phát hiện biến động", "do lịch"], frameon=False, fontsize=9.5, labelcolor=INK, ncols=2, loc="upper right", bbox_to_anchor=(.99, .935))
    fig.suptitle("Ba mức dồn các lần train lại vào lúc có biến động", x=.012, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(e10.FIG / "E14-2-ngay-train.png")


if __name__ == "__main__":
    both = pd.concat([pd.read_csv(e14.OUT / f"step3_{a}.csv") for a in ("LightGBM", "XGBoost")], ignore_index=True)
    trade_off(both)
    retrain_days(both)
    print("wrote figures/E14-1-danh-doi.png, figures/E14-2-ngay-train.png")
