"""E13 shared code: which rows a retrained model should learn from, everything else as the system does it.

Design fixed before any run: experiments/E13-chon-du-lieu-retrain.md, sections 1-3.
Inputs, hours and trainers are E10's (the ones the system uses). Nothing touches the database, storage or the cluster.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import e10_common as e10
from src.models import build_original_model

OUT = e10.ROOT / "experiments" / "outputs" / "e13"
NOW = "24 tháng"                       # what the system does today
WAYS = {                               # name: (months kept or None = everything, half-life in days or None = equal weights)
    NOW: (24, None),
    "12 tháng": (12, None),
    "6 tháng": (6, None),
    "Toàn bộ lịch sử": (None, None),
    "24 tháng, ưu tiên mới (180 ngày)": (24, 180),
    "24 tháng, ưu tiên mới (90 ngày)": (24, 90),
}
EVERY = {"LightGBM": 28, "XGBoost": 28, "RandomForest": 91}      # days between retrains, as E10
PROBE = {**e10.PROBE, "GD1501_A hồi phục": ("GD1501_A", "2021-03-01", "2022-03-01")}
SCORING = {**e10.SCORING, "GD1351_R hồi phục": ("GD1351_R", "2021-03-01", "2022-03-01"),
           "GD0801 hồi phục": ("GD0801", "2021-03-01", "2022-03-01")}


def learning_rows(data, way, day):
    """The rows known at `day` that this way keeps, and the weight of each (mean 1), or None for equal weights."""
    months, half_life = WAYS[way]
    table = data.tables["new"]
    start = data.first if months is None else max(data.first, day - pd.DateOffset(months=months))
    rows = table[(table.index >= start) & (table.index < day)]
    if half_life is None:
        return rows, None
    age = (day - rows.index) / e10.DAY
    weight = 0.5 ** (np.asarray(age, dtype=float) / half_life)
    return rows, weight / weight.mean()


def replay(task):
    """One year of forecasts, retraining on the same days whatever the way."""
    scenario, (dataset, start, end), way, algorithm = task
    data, columns = e10.load(dataset), None
    columns = data.inputs["new"]
    hours, start = e10.scored_hours(data, start, end), pd.Timestamp(start)
    forecast, rows_used, every = np.full(len(hours), np.nan), [], EVERY[algorithm]
    for day in pd.date_range(start, pd.Timestamp(end) - e10.DAY, freq=f"{every}D"):
        now = (hours >= day) & (hours < day + every * e10.DAY)
        if not now.any():
            continue
        rows, weight = learning_rows(data, way, day)
        model = build_original_model(algorithm, e10.SEED)
        model.fit(rows[columns], rows[data.target], sample_weight=weight)
        forecast[now] = np.maximum(np.asarray(model.predict(data.tables["new"].loc[hours[now], columns]), dtype=float), 0.0)
        rows_used.append(len(rows))
    actual = data.tables["new"].loc[hours, data.target].to_numpy(dtype=float)
    week = ((hours - start) / (7 * e10.DAY)).astype(int)
    weekly = pd.DataFrame({"scenario": scenario, "way": way, "algorithm": algorithm, "week": week,
                           "error": np.abs(actual - forecast), "actual": actual}).groupby(
        ["scenario", "way", "algorithm", "week"], as_index=False).sum()
    return {"scenario": scenario, "way": way, "algorithm": algorithm, "wape": e10.wape(actual, forecast),
            "mae": float(np.abs(actual - forecast).mean()), "retrains": len(rows_used),
            "mean_rows": float(np.mean(rows_used)),
            "last_week_wape": e10.wape(actual, data.tables["new"].loc[hours, data.last_week])}, weekly


def run_all(tasks, workers):
    """Tasks in dataset order so each process reuses the table it already loaded."""
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(replay, tasks))
    return pd.DataFrame([r for r, _ in results]), pd.concat([w for _, w in results], ignore_index=True)


def against_now(table):
    """Change of WAPE against the way the system uses, in % of that way's WAPE; below zero is better."""
    wide = table.pivot_table(index=["scenario", "algorithm"], columns="way", values="wape", sort=False)
    return 100 * (wide.div(wide[NOW], axis=0) - 1)


def save(frame, name, digits=4):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.round(digits).to_csv(OUT / name, index=False, lineterminator="\n")
    print(f"wrote outputs/e13/{name}: {len(frame)} rows", flush=True)
