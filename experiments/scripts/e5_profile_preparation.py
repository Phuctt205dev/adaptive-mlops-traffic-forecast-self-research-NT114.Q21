"""E5 step 5.4 — where does the hourly preparation spend its time?

Runs the same sub-steps as src.time_series_preprocess.prepare_hourly_time_series, timing each one,
under cProfile so the slowest project functions are known. One run per dataset: this step looks for
the bottleneck; repeated timings belong to the before/after comparison once a fix exists.
Writes experiments/outputs/e5/preparation_timing.csv and preparation_hotspots.csv.
Usage: python -X utf8 experiments/scripts/e5_profile_preparation.py
"""
import cProfile
import pstats
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import time_series_preprocess as tsp  # noqa: E402

OUT = ROOT / "experiments" / "outputs" / "e5"
DATASETS = [
    ("Hà Nội", "data/synthetic/TrafficVolumeData_Hanoi_2026_2030_synthetic.csv"),
    ("Glasgow GD0801", "data/real/glasgow/TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv"),
    ("I-94 (bản dự án)", "data/real/i94-minneapolis/TrafficVolumeData_I94_Minneapolis_2012_2018.csv"),
]
STEPS = ["aggregate_duplicate_hours", "insert_missing_hours", "impute_missing_hours",
         "round_to_source_format", "evaluate_target_imputation_quality", "rest_of_quality_report"]


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def run(raw):
    timing = {}

    def timed(name, function, *args):
        started = time.perf_counter()
        result = function(*args)
        timing[name] = time.perf_counter() - started
        return result

    tsp.validate_input_columns(raw)
    parsed = raw.copy()
    parsed[tsp.TIME_COLUMN] = pd.to_datetime(parsed[tsp.TIME_COLUMN], errors="raise")
    parsed = parsed.sort_values(tsp.TIME_COLUMN)
    aggregated = timed("aggregate_duplicate_hours", tsp.aggregate_duplicate_hours, parsed)
    completed = timed("insert_missing_hours", tsp.insert_missing_hours, aggregated)
    completed = timed("impute_missing_hours", tsp.impute_missing_hours, completed)
    completed = timed("round_to_source_format", tsp.round_to_source_format, completed)
    # build_quality_report = evaluate_target_imputation_quality + counting; time both parts.
    original = tsp.evaluate_target_imputation_quality
    backtest_seconds = []

    def measured(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            backtest_seconds.append(time.perf_counter() - started)

    tsp.evaluate_target_imputation_quality = measured
    try:
        started = time.perf_counter()
        tsp.build_quality_report(raw_df=raw, parsed_df=parsed, aggregated_df=aggregated, completed_df=completed)
        report_seconds = time.perf_counter() - started
    finally:
        tsp.evaluate_target_imputation_quality = original
    timing["evaluate_target_imputation_quality"] = sum(backtest_seconds)
    timing["rest_of_quality_report"] = report_seconds - sum(backtest_seconds)
    return timing, int((~completed["is_observed_hour"]).sum())


def main():
    timings, hotspots = [], []
    for name, path in DATASETS:
        raw = pd.read_csv(ROOT / path)
        log(f"{name}: start ({len(raw)} rows)")
        profiler = cProfile.Profile()
        profiler.enable()
        timing, filled = run(raw)
        profiler.disable()
        total = sum(timing.values())
        timings.append({"dataset": name, "filled_hours": filled, "total_seconds": round(total, 1),
                        **{step: round(timing[step], 1) for step in STEPS}})
        stats = pstats.Stats(profiler)
        for (file, line, function), (_calls, ncalls, _tottime, cumtime, _callers) in stats.stats.items():
            if "time_series_preprocess" in file:
                hotspots.append({"dataset": name, "function": function, "line": line, "calls": ncalls,
                                 "cumulative_seconds": round(cumtime, 2)})
        log(f"{name}: done in {total:.1f} s (profiler on) | " +
            " | ".join(f"{step} {timing[step]:.1f}" for step in STEPS))
        pd.DataFrame(timings).to_csv(OUT / "preparation_timing.csv", index=False)
        pd.DataFrame(hotspots).to_csv(OUT / "preparation_hotspots.csv", index=False)
    log("ALL DONE")


if __name__ == "__main__":
    main()
