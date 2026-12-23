"""E9 step 3 figure: false alarms against caught changes for every set of numbers (tuning group).

Reads outputs/e9/step3_sets.csv and step3_choice.json; writes figures/E9-3-tuning.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import e9_common as e9

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#c9c9c9", "#191919", "#666666"
sets = pd.read_csv(e9.OUT / "step3_sets.csv")
choice = json.loads((e9.OUT / "step3_choice.json").read_text(encoding="utf-8"))
three, now, new = sets[sets.group == "3b all three"], choice["current"], choice["3b all three"]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for mask, color, label in ((~three.allowed, GREY, "Bị loại vì báo nhầm quá mức"), (three.allowed, BLUE, "Qua được giới hạn báo nhầm")):
    ax.scatter(three[mask].false_mean, three[mask].catch, s=42, color=color, edgecolor="white", linewidth=1,
               label=f"{label} ({int(mask.sum())} bộ)")
ax.scatter(now["false_mean"], now["catch"], s=80, marker="s", color=INK, edgecolor="white", linewidth=1.5, zorder=3)
ax.scatter(new["false_mean"], new["catch"], s=95, marker="D", color=ORANGE, edgecolor="white", linewidth=1.5, zorder=4)
for point, text, at, align in ((now, "Cách đang chạy", (now["false_mean"] + 2.2, 94.35), "left"),
                               (new, "Bộ được chọn", (new["false_mean"] - .4, 94.9), "center")):
    ax.annotate(text, (point["false_mean"], point["catch"]), xytext=at, fontsize=10, color=INK, ha=align,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkB": 6})
ax.set_ylim(83, 95.6)
ax.set_xlim(left=0)
ax.set_xlabel("Báo nhầm trung bình (%), thấp là tốt", color=INK)
ax.set_ylabel("Bắt kịp giảm 30% và 50%\n(% số model), cao là tốt", color=INK)
ax.set_title("Hạ ngưỡng cảnh báo chỉ làm báo nhầm tăng, không bắt thêm được lần nào", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, loc="lower right", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#eeeeee", lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED)
fig.tight_layout()
fig.savefig(e9.FIG / "E9-3-tuning.png", dpi=150)
