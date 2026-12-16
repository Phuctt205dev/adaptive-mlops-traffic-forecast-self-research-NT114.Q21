"""E7 step 4: score the full daily replay with 151 and with 126 minimum hours, side by side.

Inputs: experiments/outputs/k2b3/drift_replay_checks_{151,126}.csv from k2b3_drift_replay.py
(the system's rule: both the 30-day reference and the 7-day current window need MIN_ROWS rows).
Scoring is E4's: shares use checks from the change day on (days_after_change >= 0) that were not
skipped; 1.4 / 1.5 count models with any alarm on days 0-7 / 0-63; 1.6 counts Glasgow sensors
alarming by 30/03/2020; 1.7 compares the worst gap scenario with normal.
Writes outputs/e7/step4_min_hours.json and figures/e7_step4_min_hours.png. Offline only.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "feature_drift.py").is_file())
REPLAY = ROOT / "experiments" / "outputs" / "k2b3"
OUT = ROOT / "experiments" / "outputs" / "e7"
FIG = ROOT / "experiments" / "figures" / "e7_step4_min_hours.png"
HOURS = (151, 126)
NAMES = {"glasgow_GD0801": "Glasgow", "i94": "I-94"}


def score(checks):
    checks = checks.assign(alarm=checks.status == "drift")
    after = checks[(checks.days_after_change >= 0) & (checks.status != "skipped_rows")]
    result = {}
    for key, name in NAMES.items():
        def share(scenario):
            return float(after[(after.dataset == key) & (after.scenario == scenario)].alarm.mean())

        def caught(scenario, last_day):
            window = checks[(checks.dataset == key) & (checks.scenario == scenario)
                            & checks.days_after_change.between(0, last_day)]
            hits = window.groupby("train_end").alarm.any()
            return float(hits.mean()), int(hits.sum()), int(len(hits))

        normal = checks[(checks.dataset == key) & (checks.scenario == "normal")]
        result[name] = {
            "1.2 normal": share("normal"), "1.3 up 10%": share("up_10"), "1.3 down 10%": share("down_10"),
            "1.4 down 30%": caught("down_30", 7), "1.4 down 50%": caught("down_50", 7),
            "1.5 gradual 30%": caught("gradual_30", 63),
            "1.7 worst gap minus normal": max(share(g) for g in ("gap_3", "gap_7", "gap_14")) - share("normal"),
            "skipped normal days": float((normal.status == "skipped_rows").mean()),
        }
    covid = checks[(checks.scenario == "covid") & checks.days_after_change.between(-22, 7)]
    result["1.6 covid sensors by 30/03"] = int(covid.assign(alarm=covid.status == "drift")
                                                .groupby("dataset").alarm.any().sum())
    return result


def passes(row):
    marks = {}
    for name in NAMES.values():
        r = row[name]
        marks[name] = {"1.2": r["1.2 normal"] <= .05,
                       "1.3": max(r["1.3 up 10%"], r["1.3 down 10%"]) <= .10,
                       "1.4": min(r["1.4 down 30%"][0], r["1.4 down 50%"][0]) >= .90,
                       "1.5": r["1.5 gradual 30%"][0] >= .90,
                       "1.7": r["1.7 worst gap minus normal"] <= .05}
    marks["1.6"] = row["1.6 covid sensors by 30/03"] == 3
    marks["passed"] = sum(v for d in NAMES.values() for v in marks[d].values()) + int(marks["1.6"])
    return marks


def draw(results):
    old, new = "#b8b8b8", "#2f6db5"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1]})
    panels = [
        (axes[0], "Báo nhầm khi KHÔNG nên báo (càng thấp càng tốt)",
         [("Bình thường", "1.2 normal", .05), ("Tăng 10%", "1.3 up 10%", .10), ("Giảm 10%", "1.3 down 10%", .10)]),
        (axes[1], "Phát hiện khi NÊN báo (càng cao càng tốt)",
         [("Giảm đột ngột 30%\n(trong 7 ngày)", "1.4 down 30%", .90),
          ("Giảm đột ngột 50%\n(trong 7 ngày)", "1.4 down 50%", .90),
          ("Giảm dần 30%\n(trong 63 ngày)", "1.5 gradual 30%", .90)]),
    ]
    width = .18
    for ax, title, items in panels:
        top = 35 if ax is axes[0] else 110
        for i, (label, key, limit) in enumerate(items):
            for j, name in enumerate(NAMES.values()):
                for k, hours in enumerate(HOURS):
                    value = results[hours][name][key]
                    value = value[0] if isinstance(value, list) else value
                    x = i + (j - .5) * 2.3 * width + (k - .5) * width * 1.08
                    ax.bar(x, value * 100, width, color=(old, new)[k], zorder=2)
                    text = f"{value * 100:.1f}" if ax is axes[0] else f"{value * 100:.0f}"
                    ax.text(x, value * 100 + top * .012, text.replace(".", ","), ha="center", va="bottom",
                            fontsize=8, color="#333333")
                ax.text(i + (j - .5) * 2.3 * width, -.025, name, ha="center", va="top", fontsize=8.5,
                        color="#555555", transform=ax.get_xaxis_transform())
            ax.hlines(limit * 100, i - .5, i + .5, colors="#c0392b", linestyles="--", linewidth=1.4, zorder=3)
        ax.set_xticks(range(len(items)), [label for label, _, _ in items])
        ax.tick_params(axis="x", pad=20, length=0)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("% lần kiểm có báo Drift" if ax is axes[0] else "% model được báo")
        ax.set_ylim(0, top)
        ax.grid(axis="y", color="#e5e5e5", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=old), plt.Rectangle((0, 0), 1, 1, color=new),
               plt.Line2D([0], [0], color="#c0392b", linestyle="--")]
    fig.legend(handles, ["Cần 151 giờ (đang chạy)", "Cần 126 giờ (đề xuất)", "Mức yêu cầu của K2"],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .94))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)


def main():
    results = {h: score(pd.read_csv(REPLAY / f"drift_replay_checks_{h}.csv")) for h in HOURS}
    results = json.loads(json.dumps(results))   # tuples -> lists, int keys -> str
    results = {int(h): r for h, r in results.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step4_min_hours.json").write_text(
        json.dumps({str(h): {"scores": r, "passes": passes(r)} for h, r in results.items()},
                   indent=2, ensure_ascii=False, default=bool), encoding="utf-8")
    draw(results)
    for h, r in results.items():
        print(h, json.dumps(r, ensure_ascii=False))
        print("   passes", json.dumps(passes(r), default=bool))


if __name__ == "__main__":
    sys.exit(main())
