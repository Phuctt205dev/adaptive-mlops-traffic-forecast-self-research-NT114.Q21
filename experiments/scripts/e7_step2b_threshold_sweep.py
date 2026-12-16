"""E7 step 2b: is there any threshold that passes both 1.3 and 1.4? (reads outputs/e7/step2_checks.csv)

For the deployed PSI (A) and the smoothed PSI (E), sweep the threshold and plot, per threshold:
  - false alarms when traffic changes by +-10% (worse of up/down, worse of Glasgow/I-94): 1.3 needs <= 10%
  - normal-week false alarms (worse region): 1.2 needs <= 5%
  - models alarmed within 7 days of a sudden -30% (Glasgow and I-94 separately): 1.4 needs >= 90%
Caution: the threshold is read off the same replay it is scored on, so any value picked here must be
re-checked on data it was not chosen on before it can be trusted.
Output: experiments/outputs/e7/step2b_sweep.json, experiments/figures/e7_step2b_threshold_sweep.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir() and (p / "experiments").is_dir())
OUT, FIG = ROOT / "experiments/outputs/e7", ROOT / "experiments/figures"
NAMES = {"glasgow_GD0801": "Glasgow", "i94": "I-94"}


def curves(checks, column, thresholds):
    after = checks[(checks.days_after_change >= 0) & (checks.status == "checked")]
    rows = []
    for t in thresholds:
        share = {(n, s): float((after[(after.dataset == k) & (after.scenario == s)][column] > t).mean())
                 for k, n in NAMES.items() for s in ("normal", "up_10", "down_10")}
        caught = {}
        for k, n in NAMES.items():
            week = checks[(checks.dataset == k) & (checks.scenario == "down_30") & checks.days_after_change.between(0, 7)]
            caught[n] = float(week.assign(x=week[column] > t).groupby("train_end").x.any().mean())
        rows.append({"threshold": float(t),
                     "normal_worst": max(share[(n, "normal")] for n in NAMES.values()),
                     "small_change_worst": max(share[(n, s)] for n in NAMES.values() for s in ("up_10", "down_10")),
                     "sudden_30_glasgow": caught["Glasgow"], "sudden_30_i94": caught["I-94"]})
    return rows


def main():
    checks = pd.read_csv(OUT / "step2_checks.csv")
    plain = curves(checks, "psi", np.round(np.arange(0.3, 2.51, 0.05), 2))
    smooth = curves(checks, "psi_e", np.round(np.arange(0.1, 1.21, 0.025), 3))
    (OUT / "step2b_sweep.json").write_text(json.dumps({"A_plain_psi": plain, "E_smoothed_psi": smooth}, indent=2),
                                           encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, rows, title, current in ((axes[0], plain, "PSI hiện tại (A)", 1.0),
                                     (axes[1], smooth, "PSI không để nhóm trống (E)", None)):
        t = [r["threshold"] for r in rows]
        ax.plot(t, [r["small_change_worst"] for r in rows], color="#c0392b", linewidth=2,
                label="Báo nhầm khi đổi ±10% (cần ≤ 10%)")
        ax.plot(t, [r["normal_worst"] for r in rows], color="#c0392b", linewidth=1.5, linestyle=":",
                label="Báo nhầm tuần bình thường (cần ≤ 5%)")
        ax.plot(t, [r["sudden_30_glasgow"] for r in rows], color="#2f6db5", linewidth=2,
                label="Glasgow: giảm 30% được báo trong 7 ngày (cần ≥ 90%)")
        ax.plot(t, [r["sudden_30_i94"] for r in rows], color="#d9822b", linewidth=2,
                label="I-94: giảm 30% được báo trong 7 ngày (cần ≥ 90%)")
        ax.axhline(0.10, color="#c0392b", linewidth=0.8, linestyle="--", alpha=.6)
        ax.axhline(0.90, color="#555", linewidth=0.8, linestyle="--", alpha=.6)
        ok = [r["threshold"] for r in rows if r["small_change_worst"] <= .10 and r["normal_worst"] <= .05]
        if ok:
            ax.axvspan(min(ok), max(t), color="#c0392b", alpha=.06)
            ax.text(min(ok), 0.35, " vùng không báo nhầm\n (từ đây sang phải)", fontsize=8.5, color="#922", va="center")
        if current:
            ax.axvline(current, color="#333", linewidth=1)
            ax.text(current, 1.02, "đang dùng 1,0", ha="center", fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Ngưỡng PSI")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylim(0, 1.08)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Tỉ lệ")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "e7_step2b_threshold_sweep.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
