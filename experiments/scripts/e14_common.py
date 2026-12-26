"""E14 shared code: how far apart the fallback retrains should be, everything else as the system does it.

Design fixed before any run: experiments/E14-lich-train-du-phong.md, sections 1-3.
The daily check, the drift measure and the three levels are E9's; the hours, inputs and trainers are E10's (trees) and
E12's (LSTM, GRU). Nothing touches the database, storage or the cluster.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e9_common as e9
import e10_common as e10
from e10_common import DAY

OUT = e10.ROOT / "experiments" / "outputs" / "e14"
NOW = 28                                              # days between fallback retrains today
EVERY = (28, 42, 56, 84, 112, 168, None)              # None = no fallback schedule
TURNS = 4                                             # design 3.2: the same schedule, started at four different days
LEVELS, SCHEDULE, EVENLY = "ba mức + lịch", "chỉ lịch", "lịch đều cùng số lần"
TREES, NETWORKS = ("LightGBM", "XGBoost", "RandomForest"), ("LSTM", "GRU")
AFTER_LOCKDOWN = ("2020-03-22", "2020-06-07")         # 22/03-06/06/2020, as E9
COOLDOWN = e9.S.drift_retrain_cooldown_hours * pd.Timedelta(hours=1)
CHOICE = json.loads((e9.OUT / "step3_choice.json").read_text(encoding="utf-8"))["3b all three"]
THREE = (CHOICE["warn"], CHOICE["big"], int(CHOICE["repeats"]), CHOICE["growth"])
RECOVERY = ("2021-03-01", "2022-03-01")               # traffic coming back after the closures, as E13
PROBE = {
    "GD1501_A COVID": e10.PROBE["GD1501_A COVID"], "GD1501_A hồi phục": ("GD1501_A", *RECOVERY),
    "GD1501_A ổn định": e10.PROBE["GD1501_A ổn định"], "I-94 07/2016": e10.PROBE["I-94 07/2016"],
}
SCORING = {
    "GD1351_R COVID": e10.SCORING["GD1351_R COVID"], "GD1351_R hồi phục": ("GD1351_R", *RECOVERY),
    "GD1351_R ổn định": e10.SCORING["GD1351_R ổn định"],
    "GD0801 COVID": e10.SCORING["GD0801 COVID"], "GD0801 hồi phục": ("GD0801", *RECOVERY),
    "GD0801 ổn định": e10.SCORING["GD0801 ổn định"], "I-94 07/2017": e10.SCORING["I-94 07/2017"],
}


class Traffic:
    """The recorded traffic of a dataset and its drift measure; gives the numbers of e9.psi_at, faster."""

    def __init__(self, dataset):
        raw = e9.raw({"I-94": "i94"}.get(dataset, dataset))
        self.times, self.values, self.known = raw.date_time.to_numpy(), raw[e9.TARGET], {}

    def _at(self, moment, side="left"):
        return int(np.searchsorted(self.times, np.datetime64(moment), side))

    def psi(self, train_end, day):
        """PSI of the last 7 days against the 30 days before `train_end`; None when the check is skipped."""
        if (train_end, day) not in self.known:
            first, value = self._at(train_end), None
            if first < len(self.times) and self.times[first] <= np.datetime64(day) <= self.times[-1]:
                reference = self.values.iloc[self._at(train_end - e9.S.drift_reference_days * DAY):first]
                current = self.values.iloc[max(first, self._at(day - e9.S.drift_window_days * DAY, "right")):self._at(day, "right")]
                if min(len(reference), len(current)) >= e9.S.drift_min_window_rows:
                    value = round(e9._numeric_psi(reference, current), 6)
            self.known[train_end, day] = value
        return self.known[train_end, day]


class Replay:
    """One situation with one type of model, day by day: check, retrain when due, forecast the day at its 00:00.

    A model that was trained on a day is kept, so every way to decide shares it.
    """

    def __init__(self, dataset, start, end, algorithm, forecaster=None):
        self.data, self.algorithm = e10.load(dataset), algorithm
        self.start, self.end = pd.Timestamp(start), pd.Timestamp(end)
        self.hours = e10.scored_hours(self.data, start, end)
        self.times = self.hours.to_numpy()
        self.actual = self.data.tables["new"].loc[self.hours, self.data.target].to_numpy(dtype=float)
        self.traffic, self.forecaster, self.models = Traffic(dataset), forecaster or self._tree, {}

    def _tree(self, day, hours):
        return e10.predict(self.data, "new", e10.fit(self.data, "new", self.algorithm, day), hours)

    def model(self, day):
        """(absolute error of every hour from `day` on, CPU seconds it took) of the model that learned up to `day`."""
        if day not in self.models:
            began, ahead, errors = time.process_time(), self.hours >= day, np.full(len(self.hours), np.nan)
            errors[ahead] = np.abs(self.actual[ahead] - self.forecaster(day, self.hours[ahead]))
            self.models[day] = errors, time.process_time() - began
        return self.models[day]

    def run(self, levels=True, every=None, first=None, on_days=()):
        """levels: use the three levels; every: days between fallback retrains; first: days until the first of them."""
        last, watch, first = self.start, e9.Watcher(*THREE) if levels else None, first or every
        errors, retrains, seconds = np.empty(len(self.hours)), [], 0.0
        for day in pd.date_range(self.start, self.end - DAY, freq="D"):
            if day > self.start:
                level = "none"
                if watch:
                    psi = self.traffic.psi(last, day)
                    warning = psi is not None and THREE[0] < psi <= THREE[1]      # the only time the error is needed
                    growth = e9.error_growth(self.times, self.model(last)[0], last, day) if warning else None
                    level = watch.level(psi, growth)
                wait = every if retrains else first
                due = (every and day - last >= wait * DAY) or day in on_days
                if day - last >= COOLDOWN and (level.startswith("retrain") or due):
                    retrains.append((day, "drift" if level.startswith("retrain") else "schedule"))
                    last, watch = day, e9.Watcher(*THREE) if levels else None
                    seconds += self.model(day)[1]
            a, b = np.searchsorted(self.times, [np.datetime64(day), np.datetime64(day + DAY)])
            errors[a:b] = self.model(last)[0][a:b]
        return {"errors": errors, "retrains": retrains, "seconds": seconds}

    def evenly(self, count):
        """`count` retrains at equal distances over the whole period, as in E9 and E10."""
        length = (self.end - self.start).days
        return self.run(levels=False, on_days={self.start + round(i * length / (count + 1)) * DAY for i in range(1, count + 1)})

    def wape(self, errors, between=None):
        inside = slice(None) if between is None else (self.hours >= between[0]) & (self.hours < between[1])
        return 100 * errors[inside].sum() / self.actual[inside].sum()

    def worst_four_weeks(self, errors):
        week = ((self.hours - self.start) // (7 * DAY)).to_numpy()
        sums = pd.DataFrame({"error": errors, "actual": self.actual}).groupby(week).sum().rolling(4).sum().dropna()
        return 100 * (sums.error / sums.actual).max()


def first_days(every):
    """Design 3.2: where the first fallback retrain falls in each of the four turns. Without a schedule all are equal."""
    return [None] if every is None else [round(every * turn / TURNS) for turn in range(1, TURNS + 1)]


def replay_situation(task):
    """Every way to decide, for one situation and one type of model: one row a turn, and weekly sums over the turns."""
    name, (dataset, start, end), algorithm, wanted = task
    replay = Replay(dataset, start, end, algorithm)
    rows, weekly = [], []
    week = ((replay.hours - replay.start) // (7 * DAY)).to_numpy()
    covid = replay.start < pd.Timestamp(AFTER_LOCKDOWN[0]) < replay.end
    for every in dict.fromkeys(every for _, every in wanted):
        runs = {LEVELS: [replay.run(True, every, first) for first in first_days(every)]}
        if (SCHEDULE, every) in wanted:
            runs[SCHEDULE] = [replay.run(False, every, first) for first in first_days(every)]
        if (EVENLY, every) in wanted:
            runs[EVENLY] = [replay.evenly(len(run["retrains"])) for run in runs[LEVELS]]
        for way, turns in runs.items():
            for turn, run in enumerate(turns, start=TURNS + 1 - len(turns)):
                rows.append({
                    "situation": name, "algorithm": algorithm, "way": way, "every": every or 0, "turn": turn,
                    "wape": replay.wape(run["errors"]), "mae": run["errors"].mean(), "retrains": len(run["retrains"]),
                    "from_schedule": sum(why == "schedule" for _, why in run["retrains"]), "cpu_seconds": run["seconds"],
                    "wape_after_lockdown": replay.wape(run["errors"], AFTER_LOCKDOWN) if covid else np.nan,
                    "worst_4_weeks": replay.worst_four_weeks(run["errors"]),
                    "days": " ".join(f"{day:%Y-%m-%d}{'*' if why == 'drift' else ''}" for day, why in run["retrains"])})
            mean = np.mean([run["errors"] for run in turns], axis=0)
            sums = pd.DataFrame({"error": mean, "actual": replay.actual}).groupby(week).sum()
            weekly.append(sums.rename_axis("week").reset_index().assign(situation=name, algorithm=algorithm, way=way, every=every or 0))
    return rows, pd.concat(weekly), aging(name, replay)


def aging(name, replay):
    """The error of a model of a given age against the newest one on the same four weeks. Explains the result, decides nothing."""
    grid, rows = list(pd.date_range(replay.start, replay.end - NOW * DAY, freq=f"{NOW}D")), []
    if not all(day in replay.models for day in grid):
        return []
    for at, block in enumerate(grid):
        inside = (replay.hours >= block) & (replay.hours < block + NOW * DAY)
        fresh = replay.model(block)[0][inside].sum()
        rows += [{"situation": name, "algorithm": replay.algorithm, "block": f"{block:%Y-%m-%d}", "age_weeks": 4 * (at - then),
                  "error": replay.model(grid[then])[0][inside].sum(), "error_of_newest": fresh} for then in range(at + 1)]
    return rows


def run_all(situations, algorithms, wanted=tuple((way, every) for every in EVERY for way in (LEVELS, SCHEDULE, EVENLY)), workers=2):
    """One process a situation and type of model. `wanted`: the (way, days between fallback retrains) to compare."""
    tasks = [(name, spec, algorithm, wanted) for algorithm in algorithms for name, spec in situations.items()]
    began, results = time.time(), []
    with ProcessPoolExecutor(workers) as pool:
        for task, result in zip(tasks, pool.map(replay_situation, tasks)):
            results.append(result)
            print(f"[{time.time() - began:5.0f} s] {task[2]} {task[0]}", flush=True)
    table = pd.DataFrame([row for rows, _, _ in results for row in rows])
    return table, pd.concat([w for _, w, _ in results], ignore_index=True), pd.DataFrame([row for _, _, rows in results for row in rows])


def change(table, against=(LEVELS, NOW), column="wape"):
    """Mean of the turns, as a change in % of the way `against` for the same situation and type of model."""
    mean = table.groupby(["situation", "algorithm", "way", "every"], sort=False)[column].mean().unstack(["way", "every"])
    return 100 * (mean.div(mean[against], axis=0) - 1)


def interval(weekly, way, against=(LEVELS, NOW), situations=None, rounds=2000):
    """95% interval of the mean change, drawing whole weeks again (the same weeks for both ways), as E13."""
    rng, cells = np.random.default_rng(42), []
    for (situation, _algorithm), part in weekly.groupby(["situation", "algorithm"], sort=False):
        if situations and situation not in situations:
            continue
        pair = [part[(part.way == w) & (part.every == e)].sort_values("week").error.to_numpy() for w, e in (way, against)]
        cells.append(pair)
    draws = []
    for _ in range(rounds):
        changes = []
        for new, old in cells:
            pick = rng.integers(0, len(new), len(new))
            changes.append(100 * (new[pick].sum() / old[pick].sum() - 1))
        draws.append(np.mean(changes))
    return [round(float(v), 2) for v in np.percentile(draws, [2.5, 97.5])]


def save(frame, name, digits=4):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.round(digits).to_csv(OUT / name, index=False, lineterminator="\n")
    print(f"wrote outputs/e14/{name}: {len(frame)} rows", flush=True)


def save_json(value, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)
