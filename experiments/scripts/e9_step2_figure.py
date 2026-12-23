"""E9 step 2 figure: how much lower the 28-day error is when the final model learns 100% of the window.

Reads outputs/e9/step2_summary.csv; writes figures/E9-2-final-fit.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import e9_common as e9

BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
t = pd.read_csv(e9.OUT / "step2_summary.csv").iloc[::-1]
fig, ax = plt.subplots(figsize=(8.5, 3.4))
ax.barh(t.scenario, -t["change_%"], height=0.55, color=BLUE)
for y, (gain, old, new) in enumerate(zip(-t["change_%"], t.mae_85, t.mae_100)):
    text = f"{gain:.1f}%   ({old:.0f} → {new:.0f} xe/giờ)".replace(".", ",")
    ax.text(gain + 0.3, y, text, va="center", fontsize=9, color=INK)
ax.set_xlim(0, 28)
ax.set_xlabel("MAE 28 ngày tới giảm (%) khi model cuối học 100% thay vì 85% cửa sổ", color=INK, fontsize=9)
ax.set_title("Học cả phần dữ liệu mới nhất thì đoán đúng hơn ở cả 5 tình huống", loc="left", fontsize=11, color=INK)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.grid(axis="x", color="#eeeeee", lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, left=False)
ax.tick_params(axis="y", labelcolor=INK)
fig.tight_layout()
fig.savefig(e9.FIG / "E9-2-final-fit.png", dpi=150)
