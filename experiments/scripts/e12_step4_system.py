"""E12 steps 4 and 5: what the Models page will show (E12 design 3.5 and 3.6).

LSTM and GRU of the three regions of step 4 of E10, trained by the system's own function: 3 folds, final test on the
last 15%, then a last fit on the whole window. Three ways: the networks before E12 ("old"), the new ones ("new"), and
the new ones with the input selection the system turns on at a retrain ("selected"). Then the two demo regions, whose
data is synthetic, with the new networks only. The saved explanation (SHAP) is left out, as in E10. The processor time
hardly depends on what else the machine is doing.
Usage: e12_step4_system.py [--workers 4] [word ...]   (words filter "region network way" and replace only those rows)
Output: outputs/e12/step4_system.csv
"""
import argparse
import contextlib
import io
import os
import tempfile
import time
from dataclasses import asdict
from multiprocessing import get_context
from unittest.mock import patch

import pandas as pd

import e12_common as e12
from e12_common import e10
import e10_step4_system as e10_step4
import e10_step6_synthetic as e10_step6

FAMILIES = {"old": "HOURLY_NETWORKS", "new": "DAY_AHEAD_NETWORKS", "selected": "DAY_AHEAD_NETWORKS"}
WINDOWS = {**e10_step4.WINDOWS, **e10_step6.WINDOWS}
OLD_START = {"I-94": "2015-07-02"}   # the older networks refuse 2015-07-01: they need the hour exactly 10 days before it


def tasks():
    for region in WINDOWS:
        for network in e12.NETWORKS:
            for way in FAMILIES if region in e10_step4.WINDOWS else ("new",):
                yield region, network, way


def one(task):
    from src import model_variants, problem_profiles, time_series_cross_validation
    from src.region_training_variants import train_region_recurrent_candidate
    from src.shap_config import resolve_shap_config
    region, network, way = task
    file, _first, profile = e10.DATA[region]
    start, end = WINDOWS[region]
    start = OLD_START.get(region, start) if way == "old" else start
    config = {"train_start_date": start, "train_end_date": end, "cv_splits": 3, "random_state": e10.SEED,
              "shap": {"enabled": False}, problem_profiles.CONFIGURATION_KEY: profile.to_dict()}
    if way == "selected":
        # As the website sends them at a retrain.
        config |= {"shap": asdict(resolve_shap_config()), "feature_selection": {"enabled": True, "mode": "refresh", "profiles": {}}}
    with tempfile.TemporaryDirectory() as folder, patch.object(time_series_cross_validation, "_load_mlflow", return_value=None), \
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        began, processor = time.perf_counter(), time.process_time()
        done = train_region_recurrent_candidate([network.lower()], network, str(e10.ROOT / file), folder, "e12", "e12", "e12", config,
                                                model_family=getattr(model_variants, FAMILIES[way]))["candidates"][0]
        seconds, processor = time.perf_counter() - began, time.process_time() - processor
        size = os.path.getsize(done["model_file"]) / 2**20
    selection = done.get("feature_selection_result") or {}
    return {"region": region, "network": network, "way": way, "cv_mae": done["validation_MAE"], "test_mae": done["test_MAE"],
            "test_start": done["split_policy"]["final_test_start"], "seconds": seconds, "cpu_seconds": processor, "model_mb": size,
            "inputs": len(done["model_input_features"]), "full_cv_mae": selection.get("full_cv_mae"),
            "reduced_cv_mae": selection.get("reduced_cv_mae"), "folds": ",".join(f["status"] for f in selection.get("folds", [])),
            "left_out": ",".join(sorted(set(selection.get("available_groups", [])) - set(selection.get("selected_groups", []))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("words", nargs="*")
    args = parser.parse_args()
    todo = [task for task in tasks() if all(word in " ".join(task) for word in args.words)]
    rows = []
    # One process per run. ProcessPoolExecutor(max_tasks_per_child=...) stopped for good in e12_fits.py (Python 3.11).
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for result in pool.imap_unordered(one, todo):
            rows.append(result)
            row = rows[-1]
            print(f"{len(rows)}/{len(todo)} {row['region']:16s} {row['network']:4s} {row['way']:9s} CV {row['cv_mae']:.1f}  test {row['test_mae']:.1f}  "
                  f"{row['cpu_seconds']:.0f} s CPU  {row['model_mb']:.2f} MB  {row['inputs']} inputs  {row['folds']}", flush=True)
    if args.words:          # the other runs stay as they were saved
        done = {(row["region"], row["network"], row["way"]) for row in rows}
        saved = pd.read_csv(e12.OUT / "step4_system.csv", keep_default_na=False, na_values=[""]).to_dict("records")
        rows += [row for row in saved if (row["region"], row["network"], row["way"]) not in done]
    order = {task: number for number, task in enumerate(tasks())}
    table = pd.DataFrame(sorted(rows, key=lambda row: order[row["region"], row["network"], row["way"]]))
    print(table.round(2).to_string(index=False))
    e12.save(table, "step4_system.csv")


if __name__ == "__main__":
    main()
