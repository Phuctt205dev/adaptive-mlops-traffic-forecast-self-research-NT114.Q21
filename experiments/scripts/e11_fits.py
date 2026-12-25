"""E11 step 2, first half: every network that is scored, and its forecasts (E11 design 3.3 and 3.4).

One task = one fit: a period, a network, a seed and the 00:00 at which it was trained. The network forecasts the
28 days that follow, each day from its own 00:00. The networks of seed 42 also forecast 30 days in a row from every
third day, like step 3 of E10. On the exploration group a network serves 91 days (61 for the bike rentals).
"old" are the networks before E11, trained as the system trained them (72 hours, 3 epochs, batch 32). They need the
hour right before the forecast hour, so within a day they read their own forecasts; the weather of those hours is the
one that was measured later, which nobody has at 00:00. Their one-hour-ahead forecasts are kept for comparison.
Finished tasks are skipped, so the script can be stopped and started again.
Usage: e11_fits.py [--workers 4] [--group scoring|probe] [word ...]   (words filter "period network kind seed date")
Output: outputs/e11/fits/*.csv.gz (not in git; e11_step2_score.py turns them into tables)
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import e11_common as e11
from e11_common import DAY, EVERY, e10

FITS, HORIZON, STEP = e11.OUT / "fits", 30, 3
SEQUENCE, OLD_EPOCHS, OLD_BATCH = 72, 3, 32


def every(situation):
    return e11.PROBE_EVERY.get(situation, EVERY)


def tasks(group):
    for situation, (_dataset, start, end) in getattr(e10, group.upper()).items():
        for day in pd.date_range(start, pd.Timestamp(end) - DAY, freq=f"{every(situation)}D"):
            for name in e11.NETWORKS:
                for seed in e11.SEEDS:
                    yield situation, name, "new", seed, day
                yield situation, name, "old", e10.SEED, day


def path(task):
    situation, name, kind, seed, day = task
    return FITS / f"{situation.replace(' ', '_').replace('/', '-')}.{name}.{kind}.{seed}.{day:%Y%m%d}.csv.gz"


def new_network(dataset, name, seed, day, days, origins):
    history, network = e10.load(dataset).history, e11.fit(dataset, name, day, seed)
    block = history.replay(network, days)["forecast"]
    ahead = [history.forecast(network, origin, HORIZON)[["forecast"]].assign(origin=origin) for origin in origins]
    return block.to_frame("forecast"), ahead


def old_network(dataset, name, seed, day, days):
    """The forecasts of the same hours by a network that was made to forecast one hour ahead."""
    from tensorflow import keras
    from src.models.recurrent import build_recurrent_model
    from src.neural_utils import configure_reproducibility
    from src.sequence_serving import transform_sequence_source
    from src.time_series_cross_validation import _build_neural_fold_datasets, _prepare_neural_sequence_source
    data = e10.load(dataset)
    profile, (hourly, audit) = data.history.profile, hourly_tables(dataset)
    start = max(data.first, day - pd.DateOffset(months=e10.WINDOW_MONTHS), hourly.date_time.iloc[0] + 10 * DAY)
    learned = data.hours[(data.hours >= start) & (data.hours < day)]
    # The 10 days before the first learned hour are its history, so they must begin with a recorded hour. When the
    # window begins inside a long gap (I-94: 308 days until 06/2015), learning starts 10 days after the gap.
    recorded = pd.DatetimeIndex(audit.date_time[audit.target_observed.to_numpy(dtype=bool)])
    learned = learned[np.argmax(np.isin(learned - 10 * DAY, recorded)):]
    end = days[-1] + DAY - pd.Timedelta(hours=1)
    source = _prepare_neural_sequence_source(hourly, audit, learned[0], end, SEQUENCE, profile)
    sets, tools = _build_neural_fold_datasets(source, pd.Series(learned), pd.Series(learned[-1:]), SEQUENCE, problem=profile)
    keras.backend.clear_session()
    configure_reproducibility(seed)
    model = build_recurrent_model(name, input_shape=sets["train"]["X"].shape[1:])
    model.fit(sets["train"]["X"], sets["train"]["y"], epochs=OLD_EPOCHS, batch_size=OLD_BATCH, shuffle=False, verbose=0)

    values, times = transform_sequence_source(source, tools), pd.DatetimeIndex(source.date_time)
    first = times.get_indexer(days)
    scaler, names = tools["feature_scaler"], tools["numeric_feature_names"]
    past, seen = names.index(profile.history_value_column), names.index(profile.history_observed_column)

    def answer(windows):
        scaled = np.asarray(model(windows.astype(np.float32), training=False)).reshape(-1, 1)
        return np.maximum(tools["target_scaler"].inverse_transform(scaled).reshape(-1), 0)

    knowing, alone = np.empty((len(days), 24)), np.empty((len(days), 24))
    windows = np.stack([values[at - SEQUENCE:at] for at in first])
    for hour in range(24):
        knowing[:, hour] = answer(np.stack([values[at + hour - SEQUENCE:at + hour] for at in first]))
        alone[:, hour] = answer(windows)
        row = values[first + hour].copy()       # weather and calendar of the hour as recorded, traffic as forecast
        row[:, past] = (alone[:, hour] - scaler.mean_[past]) / scaler.scale_[past]
        row[:, seen] = (1 - scaler.mean_[seen]) / scaler.scale_[seen]
        windows = np.concatenate([windows[:, 1:], row[:, None]], axis=1)
    hours = days.repeat(24) + pd.to_timedelta(np.tile(np.arange(24), len(days)), unit="h")
    return pd.Series(alone.reshape(-1), index=hours), pd.Series(knowing.reshape(-1), index=hours)


def hourly_tables(dataset, kept={}):
    if dataset not in kept:
        from src.time_series_preprocess import prepare_hourly_time_series
        file, _first, profile = e10.DATA[dataset]
        kept.clear()
        hourly, audit, _report = prepare_hourly_time_series(pd.read_csv(e10.ROOT / file), profile=profile)
        kept[dataset] = tuple(frame.assign(date_time=pd.to_datetime(frame.date_time)) for frame in (hourly, audit))
    return kept[dataset]


def one(task, group):
    situation, name, kind, seed, day = task
    dataset, start, end = getattr(e10, group.upper())[situation]
    start, end, began = pd.Timestamp(start), pd.Timestamp(end), time.perf_counter()
    days = pd.date_range(day, min(day + every(situation) * DAY, end) - DAY)
    if kind == "new":
        origins = [when for when in pd.date_range(start, end - HORIZON * DAY, freq=f"{STEP}D") if days[0] <= when <= days[-1]]
        block, ahead = new_network(dataset, name, seed, day, days, origins if seed == e10.SEED and group == "scoring" else [])
        parts = [block.assign(way="day"), *(part.assign(way="ahead") for part in ahead)]
    else:
        alone, knowing = old_network(dataset, name, seed, day, days)
        parts = [values.to_frame("forecast").assign(way=way) for way, values in (("day", alone), ("hour", knowing))]
    table = pd.concat(parts).rename_axis("date_time").reset_index()
    table = table.assign(situation=situation, network=name, kind=kind, seed=seed, trained=day,
                         seconds=round(time.perf_counter() - began, 1))
    table.round(4).to_csv(path(task), index=False, lineterminator="\n")
    return task, time.perf_counter() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--group", choices=("scoring", "probe"), default="scoring")
    parser.add_argument("words", nargs="*")
    args = parser.parse_args()
    FITS.mkdir(parents=True, exist_ok=True)
    (FITS / ".gitignore").write_text("*\n", encoding="utf-8")
    wanted = [t for t in tasks(args.group) if all(w in f"{t[0]} {t[1]} {t[2]} {t[3]} {t[4]:%Y-%m-%d}" for w in args.words)]
    todo = [t for t in wanted if not path(t).exists()]
    print(f"{len(wanted)} fits, {len(todo)} to do", flush=True)
    began = time.time()
    # Tasks of one dataset stay together in time, so a worker seldom reads another dataset. New workers start after
    # every 12 fits each, because TensorFlow keeps some memory of every fit.
    batch, done = 12 * args.workers, 0
    for first in range(0, len(todo), batch):
        with ProcessPoolExecutor(args.workers) as pool:
            for future in as_completed([pool.submit(one, task, args.group) for task in todo[first:first + batch]]):
                (situation, name, kind, seed, day), seconds = future.result()
                done += 1
                print(f"[{time.time() - began:5.0f} s] {done}/{len(todo)} {situation} {name} {kind} {seed} {day:%Y-%m-%d} "
                      f"{seconds:.0f} s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
