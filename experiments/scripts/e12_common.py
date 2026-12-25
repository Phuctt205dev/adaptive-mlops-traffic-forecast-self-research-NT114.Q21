"""E12 shared code: LSTM and GRU that forecast a whole day, trained and scored like the trees of E10.

Design fixed before the scoring runs: experiments/E12-lstm-gru-du-bao-ca-ngay.md, sections 1-3.
Datasets, periods, scored hours and the results of the trees come from E10. The networks are trained by the
functions of the system: src/day_ahead_network_training.py for the new ones and
src/time_series_cross_validation.py for the ones before E12. Nothing touches the database, storage or the cluster.
"""
import os

THREADS = os.environ.setdefault("OMP_NUM_THREADS", "1")   # many fits at once beat many threads per fit
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", THREADS)
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
from functools import lru_cache  # noqa: E402

import pandas as pd  # noqa: E402

import e10_common as e10  # noqa: E402
from src.day_ahead_features import input_columns  # noqa: E402
from src.day_ahead_networks import level_column  # noqa: E402

OUT, DAY = e10.ROOT / "experiments" / "outputs" / "e12", e10.DAY
SEEDS, NETWORKS, EVERY = (42, 1, 2), ("LSTM", "GRU"), 28
PROBE_EVERY = {"GD1501_A COVID": 91, "GD1501_A ổn định": 91, "I-94 07/2016": 91, "Thuê xe 04-09/2012": 61}   # to save time


@lru_cache(maxsize=2)
def whole_days(dataset):
    """Every hour of every day of a dataset: target (empty when nothing was recorded) and inputs."""
    return e10.load(dataset).history.training_days().set_index("date_time")


def fit(dataset, name, day, seed, until=None):
    """A network of the system that learned the 24 months before ``day``, like the trees of E10; or only those before ``until``."""
    from src.day_ahead_network_training import fit_network
    data, days = e10.load(dataset), whole_days(dataset)
    start = max(data.first, day - pd.DateOffset(months=e10.WINDOW_MONTHS))
    rows = days[(days.index >= start) & (days.index < (until or day))]
    profile = data.history.profile
    return fit_network(name, rows, rows[data.target], input_columns(profile), level=level_column(profile), random_state=seed)


def save(frame, name, digits=4):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.round(digits).to_csv(OUT / name, index=False, lineterminator="\n")
    print(f"wrote outputs/e12/{name}: {len(frame)} rows", flush=True)
