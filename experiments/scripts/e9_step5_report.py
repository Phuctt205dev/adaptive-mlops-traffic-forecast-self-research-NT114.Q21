"""E9 step 5: extra tables and figures from the saved step 4 results (no new scoring).

  - WAPE of Glasgow COVID from the lockdown (2020-03-23) to 2020-05-31, the period E7 already used, and after it
  - fit seconds measured one at a time (the seconds inside step 4 ran next to other processes and are not usable)
Output: outputs/e9/step5_covid_periods.csv, step5_fit_seconds.json, figures/E9-4..E9-6
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import e9_common as e9

BLUE, ORANGE, GREEN, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
OLD, NEW = "Tham khảo: trước cải tiến (85%)", "Ba mức"


def clean(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)


def covid_periods(weekly):
    dataset, m0_end, end = e9.REAL["Glasgow COVID"]
    df, start = e9.features(dataset), pd.Timestamp(m0_end)
    df = df[(df.date_time >= start) & (df.date_time < pd.Timestamp(end))]
    cars = df.groupby(start + ((df.date_time - start).dt.days // 7) * 7 * e9.DAY)[e9.TARGET].sum()
    part = weekly[weekly.scenario == "Glasgow COVID"].assign(cars=lambda t: t.week_start.map(cars))
    rows = {}
    for name, a, b in (("Từ tuần phong tỏa đến hết tháng 5 (22/03–06/06/2020)", "2020-03-22", "2020-05-31"),
                       ("Phần còn lại của năm (07/06/2020–28/02/2021)", "2020-06-07", "2021-02-28")):
        p = part[(part.week_start >= a) & (part.week_start <= b)]
        rows[name] = (p.wape * p.cars).groupby(p.policy).sum() / p.cars.groupby(p.policy).sum()
    table = pd.DataFrame(rows).round(1)
    table.to_csv(e9.OUT / "step5_covid_periods.csv", lineterminator="\n")
    print(table.to_string())


def fit_seconds():
    result = {}
    for dataset, day in (("GD1351_R", "2022-10-01"), ("i94", "2017-07-01")):
        df, times = e9.features(dataset), []
        for _ in range(6):
            started = time.perf_counter()
            e9.fit(df, dataset, pd.Timestamp(day))
            times.append(time.perf_counter() - started)
        times = pd.Series(times[1:])   # the first call loads libraries
        result[dataset] = {"mean": round(times.mean(), 3), "std": round(times.std(), 3), "runs": len(times)}
    (e9.OUT / "step5_fit_seconds.json").write_bytes(json.dumps(result, indent=2).encode())
    print(result)


def figure_time(weekly, retrains):
    part = weekly[weekly.scenario == "Glasgow COVID"].pivot(index="week_start", columns="policy", values="wape")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axvspan(pd.Timestamp("2020-03-23"), pd.Timestamp("2020-06-06"), color="#f4f4f4", zorder=0)
    ax.text(pd.Timestamp("2020-03-26"), 120, "Phong tỏa, từ 23/03", fontsize=9, color=INK)
    for policy, color, width, style in (("Không cập nhật", GREY, 2, "-"), ("Theo lịch 28 ngày", BLUE, 2, "-"),
                                        ("Cập nhật ngay", GREEN, 2, "--"), (NEW, ORANGE, 2.6, "-")):
        ax.plot(part.index, part[policy], color=color, lw=width, ls=style, label=policy)
    days = pd.to_datetime(retrains[(retrains.scenario == "Glasgow COVID") & (retrains.policy == NEW)].day)
    ax.plot(days, [3] * len(days), "^", color=ORANGE, ms=7, markeredgecolor="white", label=f"Ba mức retrain ({len(days)} lần)")
    ax.set_ylim(0, 128)
    ax.set_ylabel("WAPE từng tuần (%), thấp là tốt", color=INK)
    ax.set_title("Glasgow năm COVID: sai số theo thời gian của bốn cách xử lý", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    clean(ax)
    fig.tight_layout()
    fig.savefig(e9.FIG / "E9-4-error-over-time.png", dpi=150)


def figure_levels(signals, rule, model="2023-03-07"):
    one = signals[(signals.kind == "gradual_30") & (signals.train_end == model)].sort_values("day")
    watch, rows = e9.Watcher(*rule), []
    for row in one.itertuples():
        level = watch.level(row.psi, row.growth)
        rows.append((row.after, row.psi, level))
        if level.startswith("retrain") and row.after >= 0:
            break
    fig, ax = plt.subplots(figsize=(10, 4.2))
    look = {"normal": (BLUE, "o", "Bình thường"), "warning": ("#f2a600", "s", "Cảnh báo"), "retrain": (ORANGE, "D", "Retrain")}
    days, values = [r[0] for r in rows], [r[1] for r in rows]
    ax.plot(days, values, color="#cccccc", lw=1.5, zorder=1)
    for key, (color, marker, label) in look.items():
        pick = [r for r in rows if r[2].startswith(key)]
        ax.scatter([r[0] for r in pick], [r[1] for r in pick], s=70 if key != "normal" else 34, color=color, marker=marker,
                   edgecolor="white", linewidth=1, label=f"{label} ({len(pick)} ngày)", zorder=3)
    for value, text in ((rule[0], "Ngưỡng cảnh báo 1,0"), (rule[1], "Ngưỡng rất lớn 1,5")):
        ax.axhline(value, color=INK, lw=1, ls="--")
        ax.text(days[0], value + 0.03, text, fontsize=9, color=INK)
    ax.axvline(0, color=MUTED, lw=1, ls=":")
    ax.text(0.4, 0.72, "Số xe bắt đầu giảm dần", fontsize=9, color=INK)
    ax.set_xlabel("Số ngày kể từ khi số xe bắt đầu giảm", color=INK)
    ax.set_ylabel("PSI số xe", color=INK)
    ax.set_title("Số xe giảm dần 30% trong 8 tuần (Glasgow GD0801, mô phỏng): cảnh báo trước, retrain sau", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="center", bbox_to_anchor=(.62, .52))
    clean(ax)
    fig.tight_layout()
    fig.savefig(e9.FIG / "E9-5-three-levels-example.png", dpi=150)
    print("example", model, rows[-4:])


def figure_before_after(policies):
    wide = policies.pivot(index="scenario", columns="policy", values="wape").loc[list(e9.REAL)[::-1]]
    fig, ax = plt.subplots(figsize=(9, 4))
    for shift, policy, color, label in ((0.2, OLD, GREY, "Trước: PSI > 1,0, học 85% dữ liệu"), (-0.2, NEW, ORANGE, "Sau: ba mức, học 100% dữ liệu")):
        y = [i + shift for i in range(len(wide))]
        ax.barh(y, wide[policy], height=0.36, color=color, label=label)
        for at, value in zip(y, wide[policy]):
            ax.text(value + 0.4, at, f"{value:.1f}%".replace(".", ","), va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(wide)), wide.index)
    ax.set_xlim(0, 39)
    ax.set_xlabel("WAPE cả năm (%), thấp là tốt", color=INK)
    ax.set_title("Trước và sau hai cải tiến", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    clean(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", left=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(e9.FIG / "E9-6-before-after.png", dpi=150)


def main():
    weekly = pd.read_csv(e9.OUT / "step4_weekly.csv", parse_dates=["week_start"])
    rule = tuple(json.loads((e9.OUT / "step4_verdict.json").read_text(encoding="utf-8"))["rule"])
    covid_periods(weekly)
    fit_seconds()
    figure_time(weekly, pd.read_csv(e9.OUT / "step4_retrains.csv"))
    figure_levels(pd.read_csv(e9.OUT / "step4_signals.csv"), rule)
    figure_before_after(pd.read_csv(e9.OUT / "step4_policies.csv"))


if __name__ == "__main__":
    main()
