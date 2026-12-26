"""E14 step 4: does the chosen schedule also hold when the model in use is an LSTM or a GRU (design 3.4, point 4)?

The three levels with 28 days and with the chosen schedule, seed 42, the first fallback retrain after a full interval.
Each network learns the part of its window that the served one learns (E12 step 6): the LSTM all of it, the GRU the
first 85%. Forecasts are kept on disk, so the script can be stopped and started again.
Usage: e14_step4_networks.py [--workers 3] [word ...]      (words filter "situation network days")
Output: outputs/e14/step4_networks.csv, fits/*.npy (not in git)
"""
import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import e12_common as e12                    # first: it sets one thread a process before TensorFlow is loaded
import numpy as np
import pandas as pd

import e14_common as e14
from e14_common import DAY, LEVELS, NOW, e10
from e14_step3_score import chosen
from src.day_ahead_network_training import SERVED_NETWORK_LEARNS_THE_WHOLE_WINDOW
from src.training_splits import split_window

FITS = e14.OUT / "fits"


def forecaster(dataset, network):
    data = e10.load(dataset)

    def forecast(day, hours):
        kept = FITS / f"{dataset}.{network}.{day:%Y%m%d}.{hours[-1]:%Y%m%d}.npy"
        if kept.exists():
            return np.load(kept)
        until = None
        if not SERVED_NETWORK_LEARNS_THE_WHOLE_WINDOW[network]:
            start = max(data.first, day - pd.DateOffset(months=e10.WINDOW_MONTHS))
            window = pd.DataFrame({"date_time": e10.scored_hours(data, start, day)})
            until = split_window(window, .15, day_ahead=True)[1].date_time.min().normalize()
        model = e12.fit(dataset, network, day, e10.SEED, until)
        values = data.history.replay(model, pd.date_range(day, hours[-1].normalize()))["forecast"][hours].to_numpy()
        np.save(kept.with_suffix(".tmp.npy"), values)
        kept.with_suffix(".tmp.npy").rename(kept)
        return values
    return forecast


def one(task):
    name, (dataset, start, end), network, every = task
    replay = e14.Replay(dataset, start, end, network, forecaster(dataset, network))
    result = replay.run(True, every)
    covid = replay.start < pd.Timestamp(e14.AFTER_LOCKDOWN[0]) < replay.end
    return {"situation": name, "algorithm": network, "way": LEVELS, "every": every or 0, "turn": e14.TURNS,
            "wape": replay.wape(result["errors"]), "mae": result["errors"].mean(), "retrains": len(result["retrains"]),
            "from_schedule": sum(why == "schedule" for _, why in result["retrains"]),
            "wape_after_lockdown": replay.wape(result["errors"], e14.AFTER_LOCKDOWN) if covid else np.nan,
            "days": " ".join(f"{day:%Y-%m-%d}{'*' if why == 'drift' else ''}" for day, why in result["retrains"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("words", nargs="*")
    args, began, rows = parser.parse_args(), time.time(), []
    FITS.mkdir(parents=True, exist_ok=True)
    (FITS / ".gitignore").write_text("*\n", encoding="utf-8")
    tasks = [(name, spec, network, every) for name, spec in e14.SCORING.items() for network in e14.NETWORKS for every in (NOW, chosen())]
    tasks = [task for task in tasks if all(word in f"{task[0]} {task[2]} {task[3]}" for word in args.words)]
    # A new process for every task: TensorFlow keeps some memory of every fit.
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        for future in as_completed([pool.submit(one, task) for task in tasks]):
            rows.append(future.result())
            print(f"[{time.time() - began:5.0f} s] {len(rows)}/{len(tasks)} " + " ".join(str(rows[-1][k]) for k in ("situation", "algorithm", "every"))
                  + f" retrains {rows[-1]['retrains']}", flush=True)
    if not args.words:
        order = {name: position for position, name in enumerate(e14.SCORING)}
        table = pd.DataFrame(rows)
        e14.save(table.sort_values(["algorithm", "every"]).sort_values("situation", key=lambda column: column.map(order), kind="stable"), "step4_networks.csv")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
