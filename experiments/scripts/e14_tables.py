"""E14: print the tables of sections 4.2-4.6 straight from outputs/e14, ready to paste into the report.
The criteria themselves are judged by e14_step3_score.py and e14_step6_confirm.py (verdict)."""
import json

import numpy as np
import pandas as pd

import e14_common as e14
from e14_common import EVENLY, LEVELS, NOW, SCHEDULE
from e14_step3_score import COVID
from e14_step6_confirm import EVERY, read

BOTH = ("LightGBM", "XGBoost")                        # the two types of model that ran with every schedule


def num(value, digits=1, sign=False):
    text = "0" if round(abs(value), digits) == 0 else f"{value:{'+' if sign else ''}.{digits}f}"
    return text.replace(".", ",").replace("-", "−")


def markdown(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(cell).replace("I-94", "I‑94") for cell in line) + " |" for line in lines)


def schedules(table, weekly=None):
    """One row a schedule: retrains a year and the change of the error against three levels + 28 days."""
    change = e14.change(table).groupby("situation", sort=False).mean()
    count = table.groupby(["way", "every"]).retrains.mean()
    rows = [["28 ngày (mốc)", num(count[LEVELS, NOW]), *["—"] * (len(change) + 1 + (weekly is not None))]]
    for every in (e or 0 for e in e14.EVERY if e != NOW):
        way = LEVELS, every
        rows.append([f"{every} ngày" if every else "Không có lịch", num(count[way]), *[num(v, 1, True) for v in change[way]], f"**{num(change[way].mean(), 1, True)}**"])
        if weekly is not None:
            rows[-1].append(" đến ".join(num(v) for v in e14.interval(weekly, way)))
    return markdown(["Lịch dự phòng", "Số lần train mỗi năm", *change.index, "Trung bình", *(["Khoảng tin cậy 95%"] if weekly is not None else [])], rows)


def new_data():
    table = read("step6_fresh_{}.csv")
    change = e14.change(table).groupby("situation", sort=False).mean()[LEVELS, EVERY]
    mean = table.groupby(["situation", "algorithm", "way", "every"], sort=False)[["wape", "retrains"]].mean().groupby(["way", "every", "situation"]).mean()
    old, new = mean.loc[LEVELS, NOW], mean.loc[LEVELS, EVERY]
    return markdown(["Tình huống mới", f"WAPE lịch {NOW} ngày", f"WAPE lịch {EVERY} ngày", "Thay đổi (%)", "Số lần train lại"],
                    [[n, f"{num(old.wape[n])}%", f"{num(new.wape[n])}%", num(change[n], 1, True), f"{num(old.retrains[n])} → {num(new.retrains[n])}"] for n in change.index])


def ways(table):
    """Three levels against fixed schedules: the whole year, and the 11 weeks after the lockdown."""
    year = e14.change(table).mean()
    after = e14.change(table[table.situation.isin(COVID)], column="wape_after_lockdown").mean()
    count = table.groupby(["way", "every"]).retrains.mean()
    named = ((f"Ba mức + lịch {NOW} ngày (trước đây)", (LEVELS, NOW)), (f"**Ba mức + lịch {EVERY} ngày (mới)**", (LEVELS, EVERY)), ("Lịch đều, cùng số lần với dòng trên", (EVENLY, EVERY)),
             (f"Chỉ lịch {NOW} ngày", (SCHEDULE, NOW)), ("Chỉ lịch 42 ngày", (SCHEDULE, 42)), (f"Chỉ lịch {EVERY} ngày", (SCHEDULE, EVERY)))
    return markdown(["Cách quyết định", "Số lần train mỗi năm", "Sai số cả năm (%)", "Riêng 11 tuần sau phong tỏa (%)"],
                    [[text, num(count[way]), num(year[way], 1, True), num(after[way], 1, True)] for text, way in named])


def aging(ages=(4, 8, 12, 16, 24)):
    """How much more a model of a given age errs than the newest one, on the same four weeks."""
    table = read("step3_aging_{}.csv", BOTH)
    kinds = {"COVID": "Glasgow, năm phong tỏa", "hồi phục": "Glasgow, năm hồi phục", "ổn định": "Glasgow, năm ổn định", "I-94": "I-94"}
    table["kind"] = table.situation.map(lambda name: next(text for word, text in kinds.items() if word in name))
    total = table.groupby(["kind", "age_weeks"])[["error", "error_of_newest"]].sum()
    more = 100 * (total.error / total.error_of_newest - 1)
    return markdown(["Mô hình cũ hơn bao nhiêu tuần", *ages], [[kind, *[num(more[kind, age], 1, True) for age in ages]] for kind in kinds.values()])


def lockdown_year(weekly):
    """Three levels + 56 days against the same number of retrains at equal distances, part by part of the lockdown year."""
    part = weekly[weekly.situation.isin(COVID) & (weekly.every == EVERY)].copy()
    first = pd.Timestamp(e14.SCORING[COVID[0]][1]) + pd.to_timedelta(7 * part.week, unit="D")
    names = ["Trước phong tỏa", "11 tuần sau phong tỏa", "06/2020 → 09/2020", "10/2020 → 02/2021"]
    part["part"] = np.select([first < e14.AFTER_LOCKDOWN[0], first < e14.AFTER_LOCKDOWN[1], first < "2020-10-01"], names[:3], names[3])
    total = part.groupby(["situation", "algorithm", "part", "way"]).error.sum().unstack("way")
    more = (100 * (total[LEVELS] / total[EVENLY] - 1)).groupby(["part", "situation"]).mean().unstack()
    return markdown(["Khoảng", *[name.split()[0] for name in COVID], "Trung bình"], [[n, *[num(more.loc[n, s], 1, True) for s in COVID], num(more.loc[n].mean(), 1, True)] for n in names])


def tables():
    scoring, weekly = read("step3_{}.csv", BOTH), read("step3_weekly_{}.csv", BOTH)
    return {"PROBE": schedules(pd.read_csv(e14.OUT / "step2_probe.csv")), "TRADE": schedules(scoring, weekly), "FRESH": new_data(),
            "WAYS": ways(scoring), "AGING": aging(), "PARTS": lockdown_year(weekly)}


if __name__ == "__main__":
    for name, table in tables().items():
        print(f"{name}\n\n{table}\n")
    print("criteria, round 1:", *json.loads((e14.OUT / "step3_verdict.json").read_text(encoding="utf-8"))["criteria"].items(), sep="\n  ")
    print("criteria, round 2:", *json.loads((e14.OUT / "step6_verdict.json").read_text(encoding="utf-8"))["criteria"].items(), sep="\n  ")
