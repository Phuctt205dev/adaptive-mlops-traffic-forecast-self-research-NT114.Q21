"""E5 step 5.3 — how close are filled hours to the real traffic? Hide real blocks, fill them, compare.

For each dataset and each block length (1 h, 6 h, 24 h, 168 h) the script picks blocks of hours that
really were observed, hides the whole block, and fills it four ways:
  module        the system's own rule: src.time_series_preprocess._estimate_target
                (same hour + same weekday in nearby weeks, ±35 days, then fallbacks)
  last_value    repeat the last real value before the block
  last_week     same hour one week earlier (going back week by week until a real value)
  linear        straight line between the last real value before and the first after the block
  causal        (--causal-only) the chain the model features really use, src/time_series_features.py
                build_causal_target_series: same hour last week → yesterday → median of the previous
                168 h → last value; computed in float so the Int64 bug of line 37 does not stop it
Errors are measured only on the hidden real hours. Seeds make every run repeatable.
Input: experiments/outputs/e5/cache/<key>_hourly.pkl + _audit.pkl (from e5_prepare_cache.py).
Writes experiments/outputs/e5/imputation_backtest.csv (one row per dataset × length × seed × method)
and imputation_examples.csv (one hidden block per length with every method's values, for a figure).
Usage: python -X utf8 experiments/scripts/e5_imputation_backtest.py [--quick | --causal-only]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.time_series_preprocess import (  # noqa: E402
    SEASONAL_LOOKAROUND_DAYS,
    TARGET_COLUMN,
    _build_seasonal_candidate_cache,
    _estimate_target,
)

OUT = ROOT / "experiments" / "outputs" / "e5"
CACHE = OUT / "cache"
DATASETS = {"glasgow_gd0801": "Glasgow GD0801", "i94_project": "I-94 (bản dự án)"}
SEEDS = [11, 22, 33, 44, 55]
# Blocks per seed for each length; long blocks cost more (one estimate per hidden hour).
BLOCKS = {1: 200, 6: 80, 24: 40, 168: 20}
QUICK = "--quick" in sys.argv
if QUICK:
    SEEDS, BLOCKS = [11], {1: 20, 6: 5, 24: 2, 168: 1}


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def load(key):
    hourly = pd.read_pickle(CACHE / f"{key}_hourly.pkl")
    audit = pd.read_pickle(CACHE / f"{key}_audit.pkl")
    frame = hourly.set_index(pd.to_datetime(hourly["date_time"]))
    observed = frame[audit["target_observed"].to_numpy()].drop(columns="date_time")
    observed[TARGET_COLUMN] = observed[TARGET_COLUMN].astype(float)
    return observed


def eligible_starts(observed, length):
    """Block starts whose whole block is real and has a real hour right before and after,
    away from the series ends so the module has its ±35-day neighbourhood."""
    real = pd.Series(True, index=observed.index).reindex(
        pd.date_range(observed.index.min(), observed.index.max(), freq="h"), fill_value=False)
    window = real.rolling(length + 2).sum().shift(-(length + 1)).eq(length + 2)   # before + block + after
    starts = window[window].index + pd.Timedelta(hours=1)
    margin = pd.Timedelta(days=SEASONAL_LOOKAROUND_DAYS + 7)
    return starts[(starts >= observed.index.min() + margin) & (starts <= observed.index.max() - margin)]


def fill_block(observed, block):
    remaining = observed.drop(index=block)
    target = remaining[TARGET_COLUMN]
    before_time, after_time = block[0] - pd.Timedelta(hours=1), block[-1] + pd.Timedelta(hours=1)
    before, after = target.at[before_time], target.at[after_time]
    gap_frame = pd.DataFrame({"gap_length_hours": len(block)}, index=block)
    cache = _build_seasonal_candidate_cache(remaining)
    filled = {"module": [], "last_value": [], "last_week": [], "linear": []}
    for timestamp in block:
        value, _method, _confidence = _estimate_target(gap_frame, remaining, timestamp, candidate_cache=cache)
        filled["module"].append(value)
        filled["last_value"].append(before)
        week_back = timestamp - pd.Timedelta(days=7)
        while week_back not in target.index and week_back > target.index[0]:
            week_back -= pd.Timedelta(days=7)
        filled["last_week"].append(target.get(week_back, np.nan))
        share = (timestamp - before_time) / (after_time - before_time)
        filled["linear"].append(before + (after - before) * share)
    return {name: np.asarray(values, dtype=float) for name, values in filled.items()}


def causal_block(observed, block):
    """build_causal_target_series on the hourly grid with the block hidden (float, past only)."""
    grid = pd.date_range(observed.index.min(), observed.index.max(), freq="h")
    target = observed[TARGET_COLUMN].reindex(grid)
    target.loc[block] = np.nan
    chain = target.fillna(target.shift(168)).fillna(target.shift(24))
    chain = chain.fillna(target.shift(1).rolling(window=168, min_periods=1).median()).ffill()
    return chain.loc[block].to_numpy(dtype=float)


def main_causal():
    rows = []
    for key, label in DATASETS.items():
        observed = load(key)
        for length, count in BLOCKS.items():
            starts = eligible_starts(observed, length)
            for seed in SEEDS:
                rng = np.random.default_rng(seed + length)          # same blocks as main()
                chosen = rng.choice(len(starts), size=min(count, len(starts)), replace=False)
                errors, actual_total = [], 0.0
                for position in sorted(chosen):
                    block = pd.date_range(starts[position], periods=length, freq="h")
                    actual = observed.loc[block, TARGET_COLUMN].to_numpy()
                    errors.extend(np.abs(causal_block(observed, block) - actual))
                    actual_total += actual.sum()
                errors = np.asarray(errors, dtype=float)
                rows.append({"dataset": label, "length_hours": length, "seed": seed, "method": "causal",
                             "blocks": len(chosen), "hidden_hours": len(errors),
                             "missing_estimates": int(np.isnan(errors).sum()), "MAE": float(np.nanmean(errors)),
                             "WAPE_percent": float(np.nansum(errors) / actual_total * 100),
                             "mean_traffic": float(observed[TARGET_COLUMN].mean())})
                log(f"{label} | block {length:>3} h | seed {seed} | causal MAE {np.nanmean(errors):.0f}")
    pd.DataFrame(rows).to_csv(OUT / "imputation_backtest_causal.csv", index=False)
    log("ALL DONE")


def main():
    rows, examples = [], []
    for key, label in DATASETS.items():
        observed = load(key)
        mean_traffic = float(observed[TARGET_COLUMN].mean())
        for length, count in BLOCKS.items():
            starts = eligible_starts(observed, length)
            for seed in SEEDS:
                rng = np.random.default_rng(seed + length)
                chosen = rng.choice(len(starts), size=min(count, len(starts)), replace=False)
                errors = {name: [] for name in ("module", "last_value", "last_week", "linear")}
                actual_total = 0.0
                for number, position in enumerate(sorted(chosen)):
                    block = pd.date_range(starts[position], periods=length, freq="h")
                    actual = observed.loc[block, TARGET_COLUMN].to_numpy()
                    filled = fill_block(observed, block)
                    actual_total += actual.sum()
                    for name, values in filled.items():
                        errors[name].extend(np.abs(values - actual))
                    if seed == SEEDS[0] and number == 0:
                        examples.append(pd.DataFrame({"dataset": label, "length_hours": length,
                                                      "date_time": block, "actual": actual, **filled}))
                for name, values in errors.items():
                    values = np.asarray(values, dtype=float)
                    rows.append({"dataset": label, "length_hours": length, "seed": seed, "method": name,
                                 "blocks": len(chosen), "hidden_hours": len(values),
                                 "missing_estimates": int(np.isnan(values).sum()),
                                 "MAE": float(np.nanmean(values)),
                                 "WAPE_percent": float(np.nansum(values) / actual_total * 100),
                                 "mean_traffic": mean_traffic})
                log(f"{label} | block {length:>3} h | seed {seed} | " + " | ".join(
                    f"{name} MAE {np.nanmean(values):.0f}" for name, values in errors.items()))
    suffix = "_quick" if QUICK else ""
    pd.DataFrame(rows).to_csv(OUT / f"imputation_backtest{suffix}.csv", index=False)
    pd.concat(examples, ignore_index=True).to_csv(OUT / f"imputation_examples{suffix}.csv", index=False)
    log("ALL DONE")


if __name__ == "__main__":
    main_causal() if "--causal-only" in sys.argv else main()
