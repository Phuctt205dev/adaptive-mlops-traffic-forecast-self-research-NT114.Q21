"""E10 step 4: the same comparison through the system's own training function, run_pipeline (E10 design 3.5).

Three regions trained as from the website (three trees, 3 folds, 15% final test) with the old and the new inputs.
Reports what the Models page would show, the training time and the size of the saved model. The processor time (all
threads added up) hardly depends on what else the machine is doing, so it is the one to compare.
Usage: e10_step4_system.py [dataset]
Output: outputs/e10/step4_system.csv
"""
import contextlib
import io
import os
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

import e10_common as e10
from src import pipeline
from src.model_variants import DAY_AHEAD_TREES, WEATHER_CALENDAR_TREES

WINDOWS = {"GD1351_R": ("2020-10-01", "2022-10-01"), "I-94": ("2015-07-01", "2017-07-01"),
           "Thuê xe": ("2011-01-15", "2012-10-01")}


def one(dataset, family):
    path, _first, profile = e10.DATA[dataset]
    start, end = WINDOWS[dataset]
    data = e10.load(dataset)
    with tempfile.TemporaryDirectory() as folder, patch.object(pipeline, "mlflow", pipeline._NullMLflow()), \
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        began, processor = time.perf_counter(), time.process_time()
        info = pipeline.run_pipeline(start, end, data_path=str(e10.ROOT / path), data_audit_path="", artifact_root=folder,
                                     cv_splits=3, random_state=e10.SEED, shap_config={"enabled": False},
                                     problem_profile=profile, model_family=family)
        seconds, processor = time.perf_counter() - began, time.process_time() - processor
        size = os.path.getsize(info["model_file"]) / 2**20
    test_start = pd.Timestamp(info["split_policy"]["final_test_start"])
    test = data.tables["new"]
    test = test[(test.index >= test_start) & (test.index < pd.Timestamp(end))]
    week = np.abs(test[data.last_week] - test[data.target]).mean()
    rows = [{"dataset": dataset, "family": family, "algorithm": item["model_name"], "cv_mae": item["validation_MAE"],
             "test_mae": item["test_MAE"], "selected": bool(item.get("selected")), "last_week_test_mae": week,
             "test_start": test_start, "test_hours": len(test), "seconds_all_trees": seconds,
             "cpu_seconds_all_trees": processor,
             "model_mb": size if item.get("selected") else None} for item in info["model_comparison"]]
    best = next(row for row in rows if row["selected"])
    print(f"{dataset:9s} {family:16s} best {best['algorithm']:12s} CV {best['cv_mae']:.1f}  test {best['test_mae']}  "
          f"last week {week:.1f}  {seconds:.0f} s ({processor:.0f} s CPU)  {size:.1f} MB  test from {test_start}", flush=True)
    return rows


def main():
    names = [name for name in WINDOWS if all(word in name for word in sys.argv[1:])]
    table = pd.DataFrame([row for name in names for family in (WEATHER_CALENDAR_TREES, DAY_AHEAD_TREES) for row in one(name, family)])
    if not sys.argv[1:]:
        e10.save(table, "step4_system.csv")


if __name__ == "__main__":
    main()
