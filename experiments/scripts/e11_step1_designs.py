"""E11 step 1: which network should forecast a whole day? Every design that was tried, on the exploration group only.

E11 design 3.2. A new network every 91 days (61 for the bike rentals) makes 18 fits per design and seed. This script
trains them side by side in one graph, with the cells, first weights, loss (Huber) and optimizer (Adam) of Keras,
which takes a tenth of the time. The chosen design was then trained by the system itself: e11_fits.py --group probe.
Usage: e11_step1_designs.py [--workers 4] [word ...]   (words filter "design network"; without words, all are saved)
Output: outputs/e11/step1_designs.csv
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import e11_common as e11
from e11_common import DAY, e10
from src.day_ahead_features import is_past_target
from src.day_ahead_networks import SMALLEST_LEVEL

UNITS, DENSE, DROPOUT, BATCH, GATES = 48, 24, 0.2, 32, {"GRU": 3, "LSTM": 4}


@dataclass(frozen=True)
class Design:
    """The first eight fields say what a network reads and answers, the others how it learns."""
    reads: str = "day"               # the 24 hours of the day; "week, then day": the 168 hours before them first;
                                     # "same hour of 14 days": one sequence of 15 days for every hour of the day
    calendar: str = "one-hot"        # hour and weekday; or "sin/cos", or "numbers" as the trees get them
    past: str = "inputs"             # past traffic: the inputs of the trees; "14 days": the same hour of 14 days; "both"
    scale: str = "level"             # traffic is divided by the mean of the last 7 days; "none": it is not
    reads_level: bool = False        # the network also reads that mean, against the usual one
    limited: str = "everything"      # inputs kept between their smallest and largest learned value: "none", "level",
                                     # "past" (all past traffic) or "everything" (the calendar too)
    answers: str = "traffic"         # or "change": from the mean of the same hour of the last 7 days
    both_ways: bool = False          # a second layer reads the day backwards
    months: int = 24
    epochs: tuple = (40,)            # more than one: scored at each of them
    rate: float = 0.003
    falling: bool = True             # the learning rate falls to zero along a cosine


CHOSEN = Design()
FIRST = replace(CHOSEN, reads_level=True, limited="none")            # the best one before the check with the system's code
PLAIN = replace(FIRST, calendar="sin/cos", scale="none")
TRIALS = [   # (name, network, seeds that were trained together, design), in the order they were run
    ("tốc độ học cố định", "GRU", (42,), replace(PLAIN, rate=0.001, falling=False, epochs=(15, 30, 60, 100))),
    ("tốc độ học cố định, chia mức", "GRU", (42,), replace(PLAIN, scale="level", rate=0.001, falling=False, epochs=(15, 30, 60, 100))),
    ("sin/cos", "GRU", (42,), PLAIN),
    ("sin/cos", "LSTM", (42,), PLAIN),
    ("sin/cos, 20 epoch", "GRU", (42,), replace(PLAIN, epochs=(20,))),
    ("sin/cos, 80 epoch", "GRU", (42,), replace(PLAIN, epochs=(80,))),
    ("sin/cos, hai chiều", "GRU", (42,), replace(PLAIN, both_ways=True)),
    ("sin/cos, đoán phần chênh", "GRU", (42,), replace(PLAIN, answers="change")),
    ("sin/cos, 14 ngày", "GRU", (42,), replace(PLAIN, past="14 days")),
    ("sin/cos, 14 ngày + 16 đầu vào", "GRU", (42,), replace(PLAIN, past="both")),
    ("sin/cos, chia mức", "GRU", (42,), replace(PLAIN, scale="level")),
    ("đọc 168 giờ rồi đoán 24 giờ", "GRU", (42,), replace(PLAIN, reads="week, then day")),
    ("mỗi giờ một chuỗi 14 ngày", "GRU", (42,), replace(PLAIN, reads="same hour of 14 days", epochs=(3,))),
    ("lịch để nguyên số", "GRU", (42,), replace(PLAIN, calendar="numbers")),
    ("one-hot", "GRU", (42,), replace(FIRST, scale="none")),
    ("one-hot", "GRU", (1, 2), replace(FIRST, scale="none")),
    ("one-hot", "LSTM", (42, 1, 2), replace(FIRST, scale="none")),
    ("one-hot, 80 epoch", "GRU", (42, 1), replace(FIRST, scale="none", epochs=(80,))),
    ("one-hot, 14 ngày", "GRU", (42, 1, 2), replace(FIRST, scale="none", past="14 days")),
    ("one-hot, 14 ngày, chia mức", "GRU", (42, 1, 2), replace(FIRST, past="14 days")),
    ("one-hot, chia mức", "GRU", (42, 1, 2), FIRST),
    ("one-hot, chia mức", "LSTM", (42, 1, 2), FIRST),
    *((f"one-hot, học {months} tháng, {epochs} epoch", "GRU", (42, 1), replace(FIRST, scale="none", months=months, epochs=(epochs,)))
      for months, epochs in ((5, 40), (5, 80), (5, 180), (10, 40), (10, 95))),
    *((f"one-hot, chia mức, học 5 tháng, {epochs} epoch", "GRU", (42, 1), replace(FIRST, months=5, epochs=(epochs,)))
      for epochs in (40, 180)),
    *((f"one-hot, chia mức, {name}", network, (42, 1, 2), replace(CHOSEN, reads_level=reads, limited=limited))
      for name, reads, limited in (("giữ mức trong khoảng đã học", True, "level"), ("giữ mọi đầu vào trong khoảng đã học", True, "everything"),
                                   ("không đọc mức", False, "none"), ("không đọc mức, giữ số xe trong khoảng đã học", False, "past"),
                                   ("không đọc mức, giữ mọi đầu vào trong khoảng đã học", False, "everything"))
      for network in ("GRU", "LSTM")),
    *((f"thiết kế cuối, học {months} tháng", "GRU", (42, 1), replace(CHOSEN, months=months)) for months in (5, 10)),
]


def calendar(days, holiday, kind):
    """The calendar of whole days, (days, 24, numbers)."""
    hour, weekday, month = np.arange(24), days.dayofweek.to_numpy(), days.month.to_numpy()
    each_day = lambda values: np.repeat(np.asarray(values, float)[:, None], 24, 1)     # noqa: E731
    each_hour = lambda values: np.tile(np.asarray(values, float), (len(days), 1))      # noqa: E731
    around = lambda place, circle: [f(2 * np.pi * place / circle) for f in (np.sin, np.cos)]   # noqa: E731
    year, weekend = [each_day(v) for v in around(month - 1, 12)], each_day(weekday >= 5)
    if kind == "numbers":
        parts = [each_hour(hour), each_day(weekday), each_day(month), weekend, each_day(holiday)]
    elif kind == "sin/cos":
        parts = [*map(each_hour, around(hour, 24)), *map(each_day, around(weekday, 7)), *year, weekend, each_day(holiday)]
    else:
        parts = [*(each_hour(hour == k) for k in range(24)), *(each_day(weekday == k) for k in range(7)), *year, each_day(holiday)]
    return np.stack(parts, -1)


def dataset_days(dataset):
    """Every day of a dataset with what was known at its 00:00."""
    data, table = e10.load(dataset), e11.whole_days(dataset)
    days, history = table.index[::24], data.history
    rows = (days - history.days[0]).days.to_numpy()[:, None] - np.arange(14, 0, -1)
    return {"days": days, "holiday": history.holiday[rows[:, -1] + 1], "actual": table[data.target].to_numpy().reshape(-1, 24),
            "past": history.target[rows], "past_holiday": history.holiday[rows], "hours": data.hours, "first": data.first,
            "inputs": table[[c for c in table if is_past_target(c, history.profile)]].to_numpy().reshape(len(days), 24, -1)}


def one_day_per_sequence(d, learn, design):
    """Designs that answer for the 24 hours of a day at once: what they read, their targets and the way back."""
    past, y, n = d["past"], d["actual"], len(d["days"])
    week, same_hour = past[:, -7:, :], np.swapaxes(past, 1, 2)
    known = {"inputs": [d["inputs"]], "14 days": [same_hour], "both": [same_hour, d["inputs"]]}[design.past]
    known = np.concatenate(known, -1)
    usual = week.mean(1) if design.answers == "change" else np.zeros_like(y)
    unit = np.ones((n, 1, 1))
    if design.scale == "level":
        unit = np.maximum(week.mean(axis=(1, 2), keepdims=True), SMALLEST_LEVEL * np.nanmean(y[learn]))
        level = np.repeat(np.log(unit / np.nanmean(y[learn])), 24, 1)
        known = np.concatenate([known / unit, *([level] if design.reads_level else [])], -1)
    if design.limited != "none":
        limited = np.arange(known.shape[-1]) >= (known.shape[-1] - 1 if design.limited == "level" else 0)     # the level is the last
        low, high = (f(known[learn], axis=(0, 1)) for f in (np.min, np.max))
        known = np.where(limited, np.clip(known, low, high), known)
    y, usual = y / unit[:, 0], usual / unit[:, 0]
    mean, spread = known[learn].mean((0, 1)), known[learn].std((0, 1))
    spread[spread < 1e-9] = 1
    y_mean, y_spread = np.nanmean(y[learn]), np.nanstd(y[learn])
    start = usual if design.answers == "change" else y_mean
    dates = calendar(d["days"], d["holiday"], design.calendar).astype(float)
    if design.limited == "everything":
        dates = np.clip(dates, *(f(dates[learn], axis=(0, 1)) for f in (np.min, np.max)))
    steps = np.concatenate([(known - mean) / spread, dates], -1)
    before = None
    if design.reads == "week, then day":     # the 168 hours before, each with its calendar; the day brings its calendar only
        steps = calendar(d["days"], d["holiday"], design.calendar)
        clock = np.stack([calendar(d["days"] - DAY * (7 - k), np.zeros(n), "sin/cos")[:, :, :7] for k in range(7)], 1)
        before = np.concatenate([((week.reshape(n, -1) - y_mean) / y_spread)[..., None], clock.reshape(n, 168, 7)], -1).astype("float32")
    answers = (y - start) / y_spread
    known_hours = (~np.isnan(answers)).astype("float32")
    back = lambda z, at: np.maximum((z * y_spread + (usual[at] if design.answers == "change" else y_mean)) * unit[at, 0], 0)  # noqa: E731
    return {"steps": steps.astype("float32"), "before": before, "answers": np.nan_to_num(answers).astype("float32"),
            "weights": known_hours, "learn": learn[known_hours[learn].sum(1) > 0], "back": back}


def one_hour_per_sequence(d, learn):
    """The design that answers for one hour from the same hour of the 14 days before."""
    past, y, n = d["past"], d["actual"], len(d["days"])
    y_mean, y_spread = np.nanmean(y[learn]), np.nanstd(y[learn])
    z = (past - y_mean) / y_spread

    def day_of(days, holiday):
        weekday, month = days.dayofweek.to_numpy(), days.month.to_numpy()
        return np.stack([np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7), weekday >= 5, np.asarray(holiday, float),
                         np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12)], -1)

    earlier = pd.DatetimeIndex(np.stack([d["days"] - DAY * back for back in range(14, 0, -1)], 1).reshape(-1))
    days_before = day_of(earlier, d["past_holiday"].reshape(-1)).reshape(n, 14, -1)
    wide = lambda values: np.repeat(values[:, None], 24, 1)   # noqa: E731
    traffic = np.stack([np.swapaxes(z, 1, 2), wide(z.mean(2)), *(wide(z[:, :, hour]) for hour in (23, 22, 21))], -1)
    steps = np.concatenate([traffic, wide(days_before)], -1)                              # (days, 24, 14, numbers)
    itself = np.concatenate([np.zeros((n, 24, traffic.shape[-1])), wide(day_of(d["days"], d["holiday"]))], -1)[:, :, None]
    steps = np.concatenate([steps, itself], 2)
    angle, last = 2 * np.pi * np.arange(24) / 24, np.arange(15) == 14
    steps = np.concatenate([steps, np.broadcast_to(np.stack([np.sin(angle), np.cos(angle)], -1)[None, :, None], (n, 24, 15, 2)),
                            np.broadcast_to(last.astype(float)[None, None, :, None], (n, 24, 15, 1))], -1)
    answers = ((y - y_mean) / y_spread).reshape(-1)
    known = np.flatnonzero(~np.isnan(answers))
    return {"steps": steps.reshape(n * 24, 15, -1).astype("float32"), "before": None, "answers": np.nan_to_num(answers).astype("float32"),
            "weights": None, "learn": known[np.isin(known // 24, learn)], "back": lambda z, at: np.maximum(z * y_spread + y_mean, 0)}


class Networks:
    """Independent networks of one design, trained side by side: the first axis of every array is the network."""

    def __init__(self, kind, design, count, numbers, numbers_before, seed):
        import tensorflow as tf
        self.tf, self.kind, self.design, self.count = tf, kind, design, count
        random, gates, weights = np.random.default_rng(seed), GATES[kind], {}

        def uniform(inputs, outputs):       # Keras: glorot_uniform
            limit = np.sqrt(6 / (inputs + outputs))
            return random.uniform(-limit, limit, (count, inputs, outputs))

        def orthogonal(columns):            # Keras: orthogonal
            made = []
            for _ in range(count):
                q, r = np.linalg.qr(random.normal(size=(max(UNITS, columns), min(UNITS, columns))))
                made.append((q * np.sign(np.diag(r))).T if UNITS < columns else q * np.sign(np.diag(r)))
            return np.stack(made)

        def cell(name, inputs):
            weights[f"{name}.inputs"], weights[f"{name}.state"] = uniform(inputs, gates * UNITS), orthogonal(gates * UNITS)
            weights[f"{name}.bias"] = np.zeros((count, 1, gates * UNITS))
            if kind == "LSTM":
                weights[f"{name}.bias"][:, :, UNITS:2 * UNITS] = 1           # Keras: unit_forget_bias
            else:
                weights[f"{name}.state_bias"] = np.zeros((count, 1, gates * UNITS))

        if numbers_before:
            cell("before", numbers_before)
        cell("day", numbers)
        if design.both_ways:
            cell("day backwards", numbers)
        weights["dense"], weights["dense.bias"] = uniform(UNITS * (1 + design.both_ways), DENSE), np.zeros((count, 1, DENSE))
        weights["answer"] = np.zeros((count, DENSE, 1)) if design.answers == "change" else uniform(DENSE, 1)
        weights["answer.bias"] = np.zeros((count, 1, 1))
        self.weights = {name: tf.Variable(value.astype("float32")) for name, value in weights.items()}
        self.mean = {name: tf.Variable(tf.zeros_like(value)) for name, value in self.weights.items()}
        self.square = {name: tf.Variable(tf.zeros_like(value)) for name, value in self.weights.items()}
        self.update, self.answer = tf.function(self._update), tf.function(lambda steps, before: self._answer(steps, before, False))

    def _read(self, name, steps, state=None, backwards=False):
        tf, w = self.tf, self.weights
        hours = tf.unstack(tf.matmul(steps, w[f"{name}.inputs"][:, None]) + w[f"{name}.bias"][:, None], axis=2)
        batch = tf.shape(steps)[1]
        h = tf.zeros((self.count, batch, UNITS)) if state is None else state[0]
        c = tf.zeros((self.count, batch, UNITS)) if state is None else state[-1]
        states = []
        for hour in (reversed(hours) if backwards else hours):
            old = tf.matmul(h, w[f"{name}.state"])
            if self.kind == "GRU":
                old = old + w[f"{name}.state_bias"]
                (z, r, new), (z_old, r_old, new_old) = tf.split(hour, 3, -1), tf.split(old, 3, -1)
                z, r = tf.sigmoid(z + z_old), tf.sigmoid(r + r_old)
                h = z * h + (1 - z) * tf.tanh(new + r * new_old)
            else:
                i, f, new, o = tf.split(hour + old, 4, -1)
                c = tf.sigmoid(f) * c + tf.sigmoid(i) * tf.tanh(new)
                h = tf.sigmoid(o) * tf.tanh(c)
            states.append(h)
        return tf.stack(states[::-1] if backwards else states, 2), (h, c) if self.kind == "LSTM" else (h,)

    def _answer(self, steps, before, learning):
        tf, w = self.tf, self.weights
        state = self._read("before", before)[1] if before is not None else None
        hidden, last = self._read("day", steps, state)
        per_hour = self.design.reads != "same hour of 14 days"
        if self.design.both_ways:
            hidden = tf.concat([hidden, self._read("day backwards", steps, None, True)[0]], -1)
        if per_hour:
            hidden = tf.nn.relu(tf.matmul(hidden, w["dense"][:, None]) + w["dense.bias"][:, None])
        else:
            hidden = tf.nn.relu(tf.matmul(last[0], w["dense"]) + w["dense.bias"])
        if learning:
            hidden = tf.nn.dropout(hidden, DROPOUT)
        if per_hour:
            return tf.matmul(hidden, w["answer"][:, None])[..., 0] + w["answer.bias"]
        return (tf.matmul(hidden, w["answer"]) + w["answer.bias"])[..., 0]

    def _update(self, steps, before, answers, weights, rate, number):
        tf = self.tf
        with tf.GradientTape() as tape:
            error = self._answer(steps, before, True) - answers
            size = tf.abs(error)
            huber = tf.where(size <= 1, .5 * error * error, size - .5)
            loss = tf.reduce_sum(tf.reduce_mean(huber * weights, axis=(1, 2)) if weights is not None else tf.reduce_mean(huber, 1))
        slopes = tape.gradient(loss, list(self.weights.values()))
        for name, slope in zip(self.weights, slopes):
            mean, square, weight = self.mean[name], self.square[name], self.weights[name]
            mean.assign(.9 * mean + .1 * slope)
            square.assign(.999 * square + .001 * slope * slope)
            each = tf.reshape(rate, [-1] + [1] * (len(weight.shape) - 1))
            weight.assign(weight - each * (mean / (1 - .9 ** number)) / (tf.sqrt(square / (1 - .999 ** number)) + 1e-7))


def fits(design):
    """One entry per network: the days it learns and the days it forecasts."""
    for situation, (dataset, start, end) in e10.PROBE.items():
        d, every, start, end = dataset_days(dataset), e11.PROBE_EVERY[situation], pd.Timestamp(start), pd.Timestamp(end)
        for day in pd.date_range(start, end - DAY, freq=f"{every}D"):
            first = max(d["first"], day - pd.DateOffset(months=design.months))
            learn = np.flatnonzero((d["days"] >= first) & (d["days"] < day))
            ahead = np.flatnonzero((d["days"] >= day) & (d["days"] < min(day + every * DAY, end)))
            yield situation, d, learn, ahead


def run(trial):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    name, kind, seeds, design = trial
    whole_day, began = design.reads != "same hour of 14 days", time.perf_counter()
    jobs = []
    for situation, d, learn, ahead in fits(design):
        job = one_day_per_sequence(d, learn, design) if whole_day else one_hour_per_sequence(d, learn)
        ahead = ahead if whole_day else (ahead[:, None] * 24 + np.arange(24)).reshape(-1)
        jobs.append({**job, "situation": situation, "data": d, "ahead": ahead})
    jobs = [{**job, "seed": seed} for seed in seeds for job in jobs]
    count, longest = len(jobs), max(design.epochs)
    random = np.random.default_rng(seeds[0])
    tf.random.set_seed(seeds[0])
    before = jobs[0]["before"]
    networks = Networks(kind, design, count, jobs[0]["steps"].shape[-1], 0 if before is None else before.shape[-1], seeds[0])
    updates = np.array([int(np.ceil(len(job["learn"]) / BATCH)) for job in jobs])      # per epoch; the last batch is filled up
    order = [np.concatenate([np.resize(random.permutation(job["learn"]), size * BATCH) for _ in range(longest)]).reshape(-1, BATCH)
             for job, size in zip(jobs, updates)]
    stack = lambda field, at: None if jobs[0][field] is None else tf.constant(np.stack([job[field][i] for job, i in zip(jobs, at)]))  # noqa: E731
    answers = {epochs: [None] * count for epochs in design.epochs}
    for number in range(updates.max() * longest):
        at = [queue[min(number, len(queue) - 1)] for queue in order]
        done = number / (updates * longest)
        rate = design.rate * (.5 * (1 + np.cos(np.pi * np.minimum(done, 1))) if design.falling else np.ones(count)) * (done < 1)
        networks.update(stack("steps", at), stack("before", at), stack("answers", at), stack("weights", at),
                        tf.constant(rate, tf.float32), tf.constant(number + 1., tf.float32))
        for epochs in design.epochs:
            ready = np.flatnonzero(updates * epochs == number + 1)
            if len(ready):
                size = max(len(job["ahead"]) for job in jobs)
                ahead = [np.resize(job["ahead"], size) for job in jobs]
                parts = [networks.answer(stack("steps", part), stack("before", part)).numpy()
                         for part in ([a[i:i + 512] for a in ahead] for i in range(0, size, 512))]
                together = np.concatenate(parts, 1)
                for i in ready:
                    answers[epochs][i] = jobs[i]["back"](together[i][:len(jobs[i]["ahead"])], jobs[i]["ahead"])
    rows = []
    for epochs in design.epochs:
        for seed in seeds:
            for situation in e10.PROBE:
                error = total = 0.
                for job, forecast in zip(jobs, answers[epochs]):
                    if job["seed"] == seed and job["situation"] == situation:
                        d = job["data"]
                        days = job["ahead"] if whole_day else job["ahead"][::24] // 24
                        times = d["days"][days].repeat(24) + pd.to_timedelta(np.tile(np.arange(24), len(days)), unit="h")
                        scored, actual = np.isin(times, d["hours"]), d["actual"][days].reshape(-1)
                        error += np.abs(forecast.reshape(-1)[scored] - actual[scored]).sum()
                        total += actual[scored].sum()
                rows.append({"design": name, "network": kind, "epochs": epochs, "seed": seed, "situation": situation,
                             "wape": 100 * error / total})
    return rows, time.perf_counter() - began


def trees():
    """The WAPE of LightGBM in E10, with the same inputs and a new model every 28 days."""
    scores = pd.read_csv(e10.OUT / "step1_inputs.csv")
    chosen = (scores.algorithm == "LightGBM") & (scores.inputs == "bỏ thời tiết")
    return scores[chosen].set_index("situation").wape


def summary(table):
    """Mean of the seeds per period, and the mean change against LightGBM over the four periods."""
    wide = table.groupby(["design", "network", "epochs", "situation"], sort=False).wape.mean().unstack("situation")[list(e10.PROBE)]
    wide["so LightGBM (%)"] = 100 * ((wide / trees()[wide.columns]).mean(axis=1) - 1)
    return wide.assign(seeds=table.groupby(["design", "network", "epochs"], sort=False).seed.nunique())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("words", nargs="*")
    args = parser.parse_args()
    trials = [trial for trial in TRIALS if all(word in f"{trial[0]} {trial[1]}" for word in args.words)]
    tables = []
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
        for (name, kind, seeds, _design), (rows, seconds) in zip(trials, pool.map(run, trials)):
            tables.append(pd.DataFrame(rows))
            print(f"{seconds:5.0f} s  {name} {kind} {seeds}\n{summary(tables[-1]).round(2).to_string(header=False)}", flush=True)
    table = pd.concat(tables)
    print(summary(table).round(2).to_string())
    if not args.words:
        e11.save(table, "step1_designs.csv")


if __name__ == "__main__":
    main()
