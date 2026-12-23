"""E9 step 2: train the final model on 85% (deployed) or 100% of the 24-month window? (E9 design 3.9, step 2)

On every Monday of the five E3 scenarios (same decision days as E3's answer key) train both ways and compare
the MAE of the next 28 days. Rule fixed before running: choose 100% when its mean MAE is lower in at least 4 of 5
scenarios and no scenario is worse by more than 2%.
It also recomputes E3's "is retraining worth it" (gain >= 15%) with 85%, because E3 always trained on 100%.
Output: experiments/outputs/e9/step2_final_fit.csv and step2_summary.csv
"""
import time

import pandas as pd

import e9_common as e9

SHARES = (0.85, 1.0)


def main():
    rows, started = [], time.time()
    for name, (dataset, m0_end, eval_end) in e9.REAL.items():
        df, m0_end, eval_end = e9.features(dataset), pd.Timestamp(m0_end), pd.Timestamp(eval_end)
        m0 = {share: e9.fit(df, dataset, m0_end, share) for share in SHARES}
        for day in pd.date_range(m0_end + 7 * e9.DAY, eval_end - e9.HORIZON, freq="W-MON"):
            following = df[(df.date_time >= day) & (df.date_time < day + e9.HORIZON)]
            if len(following) < 14 * 24:   # same rule as E3
                continue
            row = {"scenario": name, "decision": day.date()}
            for share in SHARES:
                tag = f"{share:.0%}".rstrip("%")
                row[f"old_{tag}"] = e9.mae(m0[share], following)
                row[f"fresh_{tag}"] = e9.mae(e9.fit(df, dataset, day, share), following)
            rows.append(row)
        print(f"[{time.time() - started:4.0f}s] {name}: {sum(r['scenario'] == name for r in rows)} Mondays", flush=True)
    table = pd.DataFrame(rows)
    e9.OUT.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(e9.OUT / "step2_final_fit.csv", index=False, lineterminator="\n")
    summary = []
    for name, part in table.groupby("scenario", sort=False):
        gain = {t: 1 - part[f"fresh_{t}"] / part[f"old_{t}"] for t in ("85", "100")}
        summary.append({"scenario": name, "mondays": len(part), "mae_85": part.fresh_85.mean(), "mae_100": part.fresh_100.mean(),
                        "change_%": 100 * (part.fresh_100.mean() / part.fresh_85.mean() - 1),
                        "mondays_100_better_%": 100 * (part.fresh_100 < part.fresh_85).mean(),
                        "worth_retraining_85": int((gain["85"] >= e9.GAIN).sum()),
                        "worth_retraining_100": int((gain["100"] >= e9.GAIN).sum()),
                        "median_gain_85_%": 100 * gain["85"].median(), "median_gain_100_%": 100 * gain["100"].median()})
    summary = pd.DataFrame(summary)
    summary.round(2).to_csv(e9.OUT / "step2_summary.csv", index=False, lineterminator="\n")
    print(summary.round(1).to_string())
    better, worst = int((summary["change_%"] < 0).sum()), summary["change_%"].max()
    print(f"100% better in {better}/5 scenarios; worst change {worst:+.1f}% -> choose {'100%' if better >= 4 and worst <= 2 else '85%'}")


if __name__ == "__main__":
    main()
