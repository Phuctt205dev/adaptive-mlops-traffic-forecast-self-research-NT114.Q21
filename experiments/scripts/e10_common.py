"""E10 shared code: the tree inputs before and after the change, trained and scored the same way.

Design fixed before the scoring runs: experiments/E10-dau-vao-nhom-cay.md, sections 1-3.
The new inputs come from the module the system uses (src/day_ahead_features.py), the old ones from
src/preprocess.py and the trainers from src/pipeline.py. Nothing touches the database, storage or the cluster.
"""
import contextlib
import io
import os
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("TRAFFIC_LOCAL_CPU_THREADS", "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "day_ahead_features.py").is_file())
sys.path.insert(0, str(ROOT))
from src.day_ahead_features import DayAheadHistory  # noqa: E402
from src.pipeline import train_lightgbm, train_random_forest, train_xgboost  # noqa: E402
from src.preprocess import preprocess  # noqa: E402
from src.problem_profiles import BIKE_RENTALS, TRAFFIC  # noqa: E402

warnings.filterwarnings("ignore")
OUT, FIG = ROOT / "experiments" / "outputs" / "e10", ROOT / "experiments" / "figures"
SEED, WINDOW_MONTHS, DAY = 42, 24, pd.Timedelta(days=1)
WEATHER_LAST, WEATHER_MEAN = "_last_before_day", "_mean_24h_before_day"
TRAINERS = {"LightGBM": train_lightgbm, "XGBoost": train_xgboost, "RandomForest": train_random_forest}
GLASGOW = "data/real/glasgow/TrafficVolumeData_Glasgow_{}_2019_2023.csv"
DATA = {   # name: (file, first training day, forecasting problem)
    "GD1351_R": (GLASGOW.format("GD1351_R"), "2019-10-01", TRAFFIC),
    "GD0801": (GLASGOW.format("GD0801_A"), "2019-10-01", TRAFFIC),
    "GD1501_A": (GLASGOW.format("GD1501_A"), "2019-10-01", TRAFFIC),
    "I-94": ("data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv", "2012-10-01", TRAFFIC),
    "Thuê xe": ("data/real/bike-sharing-dc/BikeRentals_Washington_DC_2011_2012.csv", "2011-01-01", BIKE_RENTALS),
}
# name: (dataset, first day scored, day after the last one). The inputs were chosen on PROBE only.
PROBE = {
    "GD1501_A COVID": ("GD1501_A", "2020-03-01", "2021-03-01"),
    "GD1501_A ổn định": ("GD1501_A", "2022-10-01", "2023-10-01"),
    "I-94 07/2016": ("I-94", "2016-07-01", "2017-07-01"),
    "Thuê xe 04-09/2012": ("Thuê xe", "2012-04-01", "2012-10-01"),
}
SCORING = {
    "GD1351_R COVID": ("GD1351_R", "2020-03-01", "2021-03-01"),
    "GD1351_R ổn định": ("GD1351_R", "2022-10-01", "2023-10-01"),
    "GD0801 COVID": ("GD0801", "2020-03-01", "2021-03-01"),
    "GD0801 ổn định": ("GD0801", "2022-10-01", "2023-10-01"),
    "I-94 07/2017": ("I-94", "2017-07-01", "2018-07-01"),
    "Thuê xe 10-12/2012": ("Thuê xe", "2012-10-01", "2013-01-01"),
}


def past_weather(raw, profile):
    """For every hour of a day, the weather of the day before: its last value and its mean. Not used by the system."""
    hourly = raw.groupby(raw.date_time.dt.floor("h"))[list(profile.numeric_feature_columns)].mean()
    days = pd.date_range(hourly.index[0].normalize(), hourly.index[-1].normalize(), freq="D")
    grid = pd.date_range(days[0], periods=24 * len(days), freq="h")
    values = hourly.reindex(grid).ffill().to_numpy().reshape(len(days), 24, -1)
    columns = {}
    for position, name in enumerate(profile.numeric_feature_columns):
        columns[name + WEATHER_LAST] = values[:, -1, position]
        columns[name + WEATHER_MEAN] = values[:, :, position].mean(axis=1)
    return pd.DataFrame(columns, index=days).shift(1).loc[grid.normalize()].set_axis(grid)


@lru_cache(maxsize=2)
def load(dataset):
    """The training rows of a dataset, indexed by hour, and what the forecasts need.

    Tables: "new" and "old" hold the inputs of the system after and before the change; "candidates" holds every
    input step 1 chose from: the new ones and the weather of the day before.
    """
    path, first, profile = DATA[dataset]
    raw = pd.read_csv(ROOT / path, parse_dates=["date_time"])
    history = DayAheadHistory.from_rows(raw, profile)
    new = history.training_rows().set_index("date_time")
    old = preprocess(raw.copy(), profile=profile).drop_duplicates("date_time").sort_values("date_time")
    tables = {"new": new, "old": old.set_index("date_time"), "candidates": new.join(past_weather(raw, profile))}
    target = profile.target_column
    return SimpleNamespace(
        first=pd.Timestamp(first), history=history, target=target, tables=tables,
        inputs={kind: [c for c in table if c != target] for kind, table in tables.items()},
        last_week=profile.lag_column(168), hours=new.index.intersection(tables["old"].index))


def trained_from(data, start):
    """The same dataset, never trained on anything before `start`: a window chosen on the website."""
    return SimpleNamespace(**{**vars(data), "first": pd.Timestamp(start)})


def input_sets(data):
    """Every candidate input, and the same without the weather of the day before and/or the values of 14 days ago."""
    every, weather = data.inputs["candidates"], set(data.inputs["candidates"]) - set(data.inputs["new"])
    two_weeks = f"{data.last_week.removesuffix('168h')}336h"
    return {"đầy đủ": every, "bỏ thời tiết": [c for c in every if c not in weather],
            "bỏ mốc 14 ngày": [c for c in every if c != two_weeks],
            "bỏ cả hai": [c for c in every if c not in weather and c != two_weeks]}


def fit(data, kind, algorithm, day, columns=None):
    """A model that learned the 24 months before `day`, with the parameters the system trains with."""
    table, columns = data.tables[kind], columns or data.inputs[kind]
    start = max(data.first, day - pd.DateOffset(months=WINDOW_MONTHS))
    rows = table[(table.index >= start) & (table.index < day)]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        model = TRAINERS[algorithm](rows[columns], rows[data.target], SEED)
    return model, columns


def predict(data, kind, fitted, hours):
    """Never below zero, as the website serves it."""
    model, columns = fitted
    values = np.asarray(model.predict(data.tables[kind].loc[hours, columns]), dtype=float).reshape(-1)
    return np.maximum(values, 0.0)


def scored_hours(data, start, end):
    return data.hours[(data.hours >= pd.Timestamp(start)) & (data.hours < pd.Timestamp(end))]


def replay(data, kind, algorithm, start, end, every, columns=None):
    """Forecasts of every scored hour by the model trained most recently: a new one each `every` days."""
    hours, start = scored_hours(data, start, end), pd.Timestamp(start)
    forecast = np.full(len(hours), np.nan)
    for day in pd.date_range(start, pd.Timestamp(end) - DAY, freq=f"{every}D"):
        now = (hours >= day) & (hours < day + every * DAY)
        if now.any():
            forecast[now] = predict(data, kind, fit(data, kind, algorithm, day, columns), hours[now])
    return pd.Series(forecast, index=hours)


def wape(actual, forecast):
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return 100 * np.abs(actual - forecast).sum() / actual.sum()


def save(frame, name, digits=4):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.round(digits).to_csv(OUT / name, index=False, lineterminator="\n")
    print(f"wrote outputs/e10/{name}: {len(frame)} rows", flush=True)
