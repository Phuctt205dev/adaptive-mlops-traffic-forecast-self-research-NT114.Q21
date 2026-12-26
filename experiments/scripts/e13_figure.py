"""E13 figure: how much the error changes when the model learns other rows than the last 24 months.
Reads outputs/e13/step2_*.csv. Output: figures/E13-1-chon-du-lieu.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import e13_common as e13
from e13_step2_score import interval

INK, MUTED, BLUE, GRID = "#1f2328", "#59636e", "#2a78d6", "#e4e7eb"


def main():
    table = pd.read_csv(e13.OUT / "step2_scores.csv")
    weekly = pd.concat([pd.read_csv(e13.OUT / f"step2_weekly_{a}.csv") for a in e13.EVERY], ignore_index=True)
    change = e13.against_now(table).groupby("scenario", sort=False).mean().drop(columns=e13.NOW)
    order = change.mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=160)
    plt.rcParams["font.family"] = "DejaVu Sans"
    for y, way in enumerate(order):
        low, high = interval(weekly, way)
        mean = change[way].mean()
        ax.scatter(change[way], [y - 0.22] * len(change), s=26, color="#b9c0c8", zorder=2, linewidths=0)
        ax.plot([low, high], [y + 0.1] * 2, color=BLUE, lw=2, zorder=3)
        ax.scatter([mean], [y + 0.1], s=80, color=BLUE, zorder=4, edgecolors="white", linewidths=1.5)
        ax.text(mean, y + 0.27, "≈ 0" if abs(mean) < 0.1 else f"{mean:+.1f}%".replace(".", ",").replace("-", "−"), ha="center", va="bottom", color=INK, fontsize=10, fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=5)
    ax.axvline(0, color=INK, lw=1)
    ax.axvline(-3, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(-3.15, len(order) - 0.35, "mức phải đạt\nmới đổi (−3%)", ha="right", va="top", color=MUTED, fontsize=9)
    ax.set_yticks(range(len(order)), order, color=INK, fontsize=10)
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.set_xlabel("Sai số thay đổi so với học 24 tháng gần nhất (%)    ← tốt hơn  |  kém hơn →", color=MUTED, fontsize=9.5)
    ax.set_title("Không cách nào tốt hơn rõ so với học 24 tháng gần nhất", loc="left", color=INK, fontsize=13, fontweight="bold", pad=26)
    ax.text(0, 1.03, "Chấm xanh: trung bình 8 tình huống, vạch: khoảng tin cậy 95%. Chấm xám: từng tình huống.", transform=ax.transAxes, color=MUTED, fontsize=9.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    ax.tick_params(axis="y", colors=INK)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(e13.e10.FIG / "E13-1-chon-du-lieu.png")
    print("wrote figures/E13-1-chon-du-lieu.png")


if __name__ == "__main__":
    main()
