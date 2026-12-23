"""E9 step 3: choose the four numbers of the three-level rule on the TUNING group only (E9 design 3.2-3.7).

Tuning group: I-94 (33 models, all data before 2017-07-01) and Glasgow GD1501_A (17 models).
  3.0 is a retrain worth it 14 days after a -20% change? (E3's answer key; below half -> -20% is not used to choose)
  3a  level + duration; 3b level + duration + error growth (224 sets). Ablation rows drop one part.
Selection rule (3.7): keep sets with normal false alarms <= 5% and +-10% / short-change false alarms <= 10% (or not
above the deployed rule where that already exceeds 10%), per dataset; best mean catch rate; within 1 point, fewest
retrains on the two real tuning scenarios; then fewest false alarms.
Usage: e9_step3_tune.py [--reuse]   (--reuse: score again from outputs/e9/step3_signals.csv)
Output: outputs/e9/step3_worth_20.csv, step3_signals.csv, step3_sets.csv, step3_choice.json
"""
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e9_common as e9

POINTS = {"i94": pd.date_range("2016-01-15", "2017-04-08", freq="14D"),
          "GD1501_A": pd.date_range("2022-11-01", "2023-06-15", freq="14D")}
REAL = {"I-94 07/2016": ("i94", "2016-07-01", "2017-07-01"), "I-94 01/2017": ("i94", "2017-01-01", "2017-07-01")}
WARN, BIG, REPEATS, GROWTH = (0.2, 0.3, 0.5, 0.7, 1.0), (1.0, 1.5, 2.0), (3, 5, 7, 10), (0.15, 0.30, 0.50, 1.00)
WITHIN = {"down_20": 14, "down_30": 7, "down_50": 7, "gradual_30": 63}
WORKERS = 6


def one_model(task):
    dataset, train_end = task
    rows = e9.signals(dataset, train_end)
    df, change = e9.features(dataset), train_end + e9.CHANGE_AFTER * e9.DAY
    decision = change + 14 * e9.DAY
    data = e9.changed(df, change, "down_20")
    following = data[(data.date_time >= decision) & (data.date_time < decision + e9.HORIZON)]
    worth = None
    if len(following) >= 14 * 24:
        old = e9.mae(e9.fit(df, dataset, train_end), following)
        worth = {"dataset": dataset, "train_end": train_end.date(), "old_mae": old,
                 "fresh_mae": e9.mae(e9.fit(data, dataset, decision), following)}
        worth["gain"] = 1 - worth["fresh_mae"] / old
    return rows, worth


def build():
    tasks = [(d, t) for d, points in POINTS.items() for t in points]
    rows, worth, started = [], [], time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, (part, w) in enumerate(pool.map(one_model, tasks), 1):
            rows += part
            worth += [w] if w else []
            if i % 10 == 0 or i == len(tasks):
                print(f"[{time.time() - started:4.0f}s] {i}/{len(tasks)} models", flush=True)
    e9.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(worth).round(4).to_csv(e9.OUT / "step3_worth_20.csv", index=False, lineterminator="\n")
    pd.DataFrame(rows).round(6).to_csv(e9.OUT / "step3_signals.csv", index=False, lineterminator="\n")


class Table:
    """Checks as arrays [series, day] so that a set is scored in milliseconds."""

    def __init__(self, checks):
        keys = ["dataset", "kind", "train_end"]
        wide = checks.pivot(index=keys, columns="day", values="psi")
        self.index, self.after = wide.index.to_frame(index=False), wide.columns.to_numpy() - e9.CHANGE_AFTER
        self.psi = wide.to_numpy(dtype=float)
        self.growth = checks.pivot(index=keys, columns="day", values="growth").reindex(wide.index).to_numpy(dtype=float)
        self.ok = ~np.isnan(self.psi)
        self.runs = {}

    def fire(self, warn, big, repeats, growth):
        if warn not in self.runs:
            run, out = np.zeros(len(self.psi)), np.zeros_like(self.psi)
            for j in range(self.psi.shape[1]):
                run = np.where(self.ok[:, j], np.where(self.psi[:, j] > warn, run + 1, 0), run)
                out[:, j] = run
            self.runs[warn] = out
        with np.errstate(invalid="ignore"):
            above = self.ok & (self.psi > warn)
            result = self.ok & (self.psi > big)
            if repeats:
                result |= above & (self.runs[warn] >= repeats)
            if growth is not None:
                result |= above & (self.growth > growth)
        return result

    def score(self, rule):
        fire, row = self.fire(*rule), {}
        for dataset in self.index.dataset.unique():
            for kind in e9.CHANGES:
                pick = ((self.index.dataset == dataset) & (self.index.kind == kind)).to_numpy()
                f, ok = fire[pick], self.ok[pick]
                if kind in WITHIN:
                    window = (self.after >= 0) & (self.after <= WITHIN[kind])
                    hit = f[:, window]
                    row[f"{dataset}/{kind}"] = 100 * hit.any(axis=1).mean()
                    first = self.after[window][hit.argmax(axis=1)][hit.any(axis=1)]
                    row[f"{dataset}/{kind}/days"] = float(np.median(first)) if len(first) else None
                else:
                    window = self.after >= 0
                    row[f"{dataset}/{kind}"] = 100 * f[:, window].sum() / ok[:, window].sum()
        return row


def allowed(row, base, datasets):
    return all(row[f"{d}/normal"] <= 5 and all(row[f"{d}/{k}"] <= max(10, base[f"{d}/{k}"]) + 1e-9
                                               for k in ("up_10", "down_10", "short_30")) for d in datasets)


_SIM = {}


def real_retrains(args):
    name, rules = args
    sim = e9.Simulator(*REAL[name])
    return name, {rule: (len(r["retrains"]), r["wape"]) for rule in rules for r in [sim.run(rule, every=28)]}


def choose(sets, use_20):
    """Selection rule 3.7 on a list of scored sets."""
    pool = [s for s in sets if s["allowed"]]
    if not pool:
        safe = [s for s in sets if s["big"] == 1.0]
        return min(safe, key=lambda s: s["false_mean"]), "no set passes the false-alarm limits"
    best = max(s["catch"] for s in pool)
    ties = [s for s in pool if s["catch"] > best - 1]
    rules = [s["rule"] for s in ties]
    with ProcessPoolExecutor(len(REAL)) as workers:
        runs = dict(workers.map(real_retrains, [(name, rules) for name in REAL]))
    for s in ties:
        s["retrains"] = sum(runs[name][s["rule"]][0] for name in REAL)
        s["wape_real"] = [round(runs[name][s["rule"]][1], 3) for name in REAL]
    return min(ties, key=lambda s: (s["retrains"], s["false_mean"])), f"{len(pool)} sets allowed, {len(ties)} tied"


def main():
    if "--reuse" not in sys.argv or not (e9.OUT / "step3_signals.csv").exists():
        build()
    worth = pd.read_csv(e9.OUT / "step3_worth_20.csv")
    share = (worth.gain >= e9.GAIN).mean()
    print(worth.assign(ok=worth.gain >= e9.GAIN).groupby("dataset").agg(models=("ok", "size"), worth=("ok", "sum"), median_gain=("gain", "median")).round(3))
    use_20 = bool(share >= .5)
    print(f"-20%: worth retraining for {share:.0%} of models -> {'used' if use_20 else 'NOT used'} to choose")
    table = Table(pd.read_csv(e9.OUT / "step3_signals.csv"))
    datasets = list(table.index.dataset.unique())
    kinds = (["down_20"] if use_20 else []) + ["down_30", "down_50"]
    base = table.score(e9.CURRENT)

    def scored(rule):
        row = table.score(rule)
        return {"warn": rule[0], "big": rule[1], "repeats": rule[2], "growth": rule[3], "rule": rule, **row,
                "allowed": allowed(row, base, datasets), "catch": float(np.mean([row[f"{d}/{k}"] for d in datasets for k in kinds])),
                "false_mean": float(np.mean([row[f"{d}/{k}"] for d in datasets for k in ("normal", "up_10", "down_10", "short_30")]))}

    pairs = [(w, b) for w, b in itertools.product(WARN, BIG) if w < b]
    groups = {"current": [scored(e9.CURRENT)],
              "level only": [scored((b, b, None, None)) for b in BIG],
              "3a level + duration": [scored((w, b, n, None)) for (w, b), n in itertools.product(pairs, REPEATS)],
              "level + error": [scored((w, b, None, g)) for (w, b), g in itertools.product(pairs, GROWTH)],
              "3b all three": [scored((w, b, n, g)) for (w, b), n, g in itertools.product(pairs, REPEATS, GROWTH)]}
    choice, lines = {"use_20": use_20, "share_worth_20": float(share)}, []
    for name, sets in groups.items():
        picked, note = (sets[0], "") if name == "current" else choose(sets, use_20)
        choice[name] = {k: v for k, v in picked.items() if k != "rule"} | {"note": note}
        lines.append({"group": name, "sets": len(sets), "passed": sum(s["allowed"] for s in sets), **choice[name]})
        print(f"[{name}] {picked['rule']} catch {picked['catch']:.1f} false {picked['false_mean']:.1f} {note}", flush=True)
    everything = pd.DataFrame([{"group": g, **{k: v for k, v in s.items() if k != "rule"}} for g, sets in groups.items() for s in sets])
    everything.round(3).to_csv(e9.OUT / "step3_sets.csv", index=False, lineterminator="\n")
    (e9.OUT / "step3_choice.json").write_bytes(json.dumps(choice, indent=2, ensure_ascii=False, default=float).encode("utf-8"))
    print(pd.DataFrame(lines).set_index("group").drop(columns=["note"]).round(1).T.to_string())


if __name__ == "__main__":
    main()
