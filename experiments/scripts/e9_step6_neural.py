"""E9 step 6: final fit of LSTM / GRU on 85% (deployed) or 100% of the 24-month window (E9 design 3.9, step 6).

Uses the system's own preparation, sequence building, scalers and network (sequence 72 h, 3 epochs, batch 32, seed 42)
and scores the next 28 days after each fixed decision day, like step 2 does for LightGBM.
Rule fixed before running, per model: use 100% when it is better on >= 6 of 8 days and its mean MAE is not worse.
Output: outputs/e9/step6_neural.csv and step6_summary.csv (one line is appended per fit; finished fits are skipped).
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import pandas as pd

import e9_common as e9
from src.preprocess import split_data
from src.time_series_cross_validation import _build_neural_fold_datasets, _prepare_neural_sequence_source
from src.time_series_features import create_time_series_features
from src.time_series_preprocess import prepare_hourly_time_series

SEQUENCE, EPOCHS, BATCH, WORKERS, THREADS = 72, 3, 32, 4, 3
DAYS = {"GD1351_R": ("2020-04-06", "2020-06-01", "2020-09-07", "2022-12-05", "2023-04-03"),
        "i94": ("2016-10-03", "2017-03-06", "2017-10-02")}
CACHE, RESULT = e9.OUT / "cache", e9.OUT / "step6_neural.csv"


def prepare(dataset):
    """The system's hourly preparation, limited to the rows the decision days need."""
    paths = [CACHE / f"{dataset}_{name}.pkl" for name in ("hourly", "audit", "features")]
    if not all(p.exists() for p in paths):
        days, frame = pd.to_datetime(DAYS[dataset]), e9.raw(dataset)
        first = max(pd.Timestamp(e9.DATA[dataset][1]), days.min() - pd.DateOffset(months=e9.WINDOW_MONTHS)) - 20 * e9.DAY
        frame = frame[(frame.date_time >= first) & (frame.date_time < days.max() + e9.HORIZON)]
        hourly, audit, _ = prepare_hourly_time_series(frame.reset_index(drop=True))
        feature, _ = create_time_series_features(hourly, audit)
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / ".gitignore").write_text("*\n", encoding="utf-8")
        for value, path in zip((hourly, audit, feature), paths):
            value.to_pickle(path)
    return dataset


def one_fit(task):
    dataset, day, model_name, share = task
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(THREADS)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    from src.models.recurrent import build_recurrent_model
    from src.neural_utils import configure_reproducibility, inverse_scale_predictions
    hourly, audit, feature = (pd.read_pickle(CACHE / f"{dataset}_{name}.pkl") for name in ("hourly", "audit", "features"))
    decision, started = pd.Timestamp(day), time.perf_counter()
    times = pd.to_datetime(feature.date_time)
    window = e9.window_rows(feature.assign(date_time=times), dataset, decision)
    window = window[window.date_time >= times.min() + SEQUENCE * pd.Timedelta(hours=1)]
    train = pd.concat(split_data(window)[:2]) if share < 1 else window
    following = times[(times >= decision) & (times < decision + e9.HORIZON)]
    source = _prepare_neural_sequence_source(hourly, audit, window.date_time.min(), following.max(), SEQUENCE)
    data, tools = _build_neural_fold_datasets(source, train.date_time, following, SEQUENCE)
    tf.keras.backend.clear_session()
    configure_reproducibility(e9.SEED)
    model = build_recurrent_model(model_name, input_shape=data["train"]["X"].shape[1:])
    model.fit(data["train"]["X"], data["train"]["y"], epochs=EPOCHS, batch_size=BATCH, shuffle=False, verbose=0)
    guess = inverse_scale_predictions(model.predict(data["validation"]["X"], batch_size=256, verbose=0), tools["target_scaler"])
    error = np.abs(np.asarray(guess).reshape(-1) - data["validation"]["raw_y"].reshape(-1))
    return {"dataset": dataset, "decision": day, "model": model_name, "share": share, "train_hours": len(train),
            "scored_hours": len(error), "mae": float(error.mean()), "seconds": round(time.perf_counter() - started, 1)}


def main():
    e9.OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = pd.read_csv(RESULT) if RESULT.exists() else pd.DataFrame(columns=["dataset", "decision", "model", "share"])
    finished = set(zip(done.dataset, done.decision, done.model, done.share.astype(float)))
    tasks = [(d, day, m, s) for d, days in DAYS.items() for day in days for m in ("GRU", "LSTM") for s in (0.85, 1.0)]
    tasks = [t for t in tasks if t not in finished][:int(sys.argv[1]) if len(sys.argv) > 1 else None]
    with ProcessPoolExecutor(2) as pool:
        for name in pool.map(prepare, DAYS):
            print(f"[{time.time() - started:4.0f}s] prepared {name}", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, future in enumerate(as_completed([pool.submit(one_fit, t) for t in tasks]), 1):
            row = future.result()
            pd.DataFrame([row]).to_csv(RESULT, mode="a", header=not RESULT.exists(), index=False, lineterminator="\n")
            print(f"[{time.time() - started:4.0f}s] {i}/{len(tasks)} {row['dataset']} {row['decision']} {row['model']} "
                  f"{row['share']:.0%} MAE {row['mae']:.1f} ({row['seconds']:.0f}s)", flush=True)
    table = pd.read_csv(RESULT).sort_values(["model", "dataset", "decision", "share"])
    table.to_csv(RESULT, index=False, lineterminator="\n")
    wide = table.pivot(index=["model", "dataset", "decision"], columns="share", values="mae")
    if wide.isna().any().any():
        print("not finished yet")
        return
    wide.columns = ["mae_85", "mae_100"]
    wide["change_%"] = 100 * (wide.mae_100 / wide.mae_85 - 1)
    wide.round(2).to_csv(e9.OUT / "step6_summary.csv", lineterminator="\n")
    print(wide.round(1).to_string())
    for name, part in wide.groupby(level="model"):
        better, ratio = int((part.mae_100 < part.mae_85).sum()), part["change_%"].mean()
        print(f"{name}: 100% better on {better}/{len(part)} days, mean change {ratio:+.1f}% -> {'100%' if better >= 6 and ratio <= 0 else '85%'}")
    print("ALL DONE")


if __name__ == "__main__":
    main()
