"""E7 step 1: why K2 questions 1.3 and 1.4 still fail, read from the saved drift replay (no new runs).

Input: experiments/outputs/k2b3/drift_replay_checks_151.csv (k2b3_drift_replay.py 151, the deployed rule:
PSI of traffic volume, current 7 days vs the 30 days before train_end, drift when PSI > 1.0, skip a week
with fewer than 151 of 168 hours).
  1.3: share of daily checks after the change day that alarm, for +-10% (should be <= 10%).
  1.4: share of models that alarm within 7 days of a sudden -30% / -50% (should be >= 90%); each miss is
       labelled "PSI below the line" or "no week had enough hours".
Output: experiments/outputs/e7/step1_why_fail.json and experiments/figures/e7_step1_why_fail.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir() and (p / "experiments").is_dir())
CHECKS = ROOT / "experiments/outputs/k2b3/drift_replay_checks_151.csv"
OUT, FIG = ROOT / "experiments/outputs/e7", ROOT / "experiments/figures"
DATASETS = {"glasgow_GD0801": "Glasgow", "i94": "I-94"}
SCENARIOS = {"normal": "Bình thường", "up_10": "+10%", "down_10": "−10%", "down_30": "−30%", "down_50": "−50%"}
THRESHOLD = 1.0
COLORS = {"Glasgow": "#2f6db5", "I-94": "#d9822b"}


def main():
    checks = pd.read_csv(CHECKS)
    checks = checks[checks.dataset.isin(DATASETS)]
    after = checks[checks.days_after_change > 0]
    psi = {}
    for scenario in SCENARIOS:
        for key, name in DATASETS.items():
            rows = after[(after.scenario == scenario) & (after.dataset == key)]
            psi[(scenario, name)] = {"checks": int(len(rows)), "alarm_share": float((rows.status == "drift").mean()),
                                     "p10": float(rows.psi.quantile(.1)), "median": float(rows.psi.median()),
                                     "p90": float(rows.psi.quantile(.9))}
    misses = {}
    for scenario in ("down_30", "down_50"):
        for key, name in DATASETS.items():
            week = checks[(checks.scenario == scenario) & (checks.dataset == key) & checks.days_after_change.between(1, 7)]
            counts = {"detected": 0, "psi_below": 0, "no_data": 0}
            for _, model in week.groupby("train_end"):
                if (model.status == "drift").any():
                    counts["detected"] += 1
                elif (model.status == "skipped_rows").all():
                    counts["no_data"] += 1
                else:
                    counts["psi_below"] += 1
            misses[(scenario, name)] = counts
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step1_why_fail.json").write_text(json.dumps({
        "source": str(CHECKS.relative_to(ROOT)), "threshold": THRESHOLD,
        "psi_after_change": {f"{s}/{n}": v for (s, n), v in psi.items()},
        "sudden_change_models": {f"{s}/{n}": v for (s, n), v in misses.items()}}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    draw(psi, misses)


def draw(psi, misses):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1]})
    # Left: only the "small change" scenarios, where an alarm is a false alarm (1.2 normal, 1.3 +-10%).
    small = {"normal": ("Bình thường", .05), "up_10": ("Tăng 10%", .10), "down_10": ("Giảm 10%", .10)}
    for offset, name in ((-0.18, "Glasgow"), (0.18, "I-94")):
        values = [psi[(s, name)]["alarm_share"] for s in small]
        left.bar([i + offset for i in range(len(small))], values, width=0.34, color=COLORS[name], label=name,
                 edgecolor="white", linewidth=2)
        for i, value in enumerate(values):
            left.text(i + offset, value + 0.006, f"{value:.0%}", ha="center", va="bottom", fontsize=10)
    for i, (_, limit) in enumerate(small.values()):
        left.plot([i - 0.42, i + 0.42], [limit] * 2, color="#555", linestyle="--", linewidth=1)
        left.text(i + 0.42, limit + 0.004, f"tối đa {limit:.0%}", ha="right", va="bottom", fontsize=8.5, color="#555")
    left.set_xticks(range(len(small)), [label for label, _ in small.values()])
    left.set_ylim(0, 0.25)
    left.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    left.set_ylabel("Số lần kiểm bị báo Drift (%)")
    left.set_title("Số xe đổi ít: không nên báo, nhưng I-94 giảm 10% bị báo 20%", fontsize=11)
    left.legend(frameon=False, loc="upper left")
    left.spines[["top", "right"]].set_visible(False)

    parts = (("detected", "Phát hiện", "#2a7f62"), ("psi_below", "PSI chưa vượt ngưỡng", "#e3b23c"),
             ("no_data", "Không tuần nào đủ giờ để kiểm", "#9a9a9a"))
    labels = [f"{n}\n{s.replace('down_', '−')}%" for s, n in misses]
    bottom = [0.0] * len(misses)
    for key, text, color in parts:
        values = [c[key] / sum(c.values()) for c in misses.values()]
        right.bar(range(len(misses)), values, bottom=bottom, color=color, label=text, width=0.6,
                  edgecolor="white", linewidth=2)
        for i, (value, base, counts) in enumerate(zip(values, bottom, misses.values())):
            if value > 0.04:
                right.text(i, base + value / 2, str(counts[key]), ha="center", va="center", fontsize=9,
                           color="white" if key == "detected" else "#222")
        bottom = [b + v for b, v in zip(bottom, values)]
    right.axhline(0.9, color="#555", linestyle="--", linewidth=1, label="Yêu cầu: ≥ 90% được báo")
    right.set_xticks(range(len(misses)), labels)
    right.set_ylim(0, 1.0)
    right.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    right.set_title("Giảm đột ngột: model nào được báo trong 7 ngày", fontsize=11)
    right.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2, fontsize=9)
    right.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "e7_step1_why_fail.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
