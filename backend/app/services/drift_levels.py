"""Three drift levels: normal, warning, retrain (experiment E9).

The rule combines the three criteria of the thesis proposal:
- how large the change is: PSI of the forecast target;
- how long it lasts: daily checks in a row above the warning threshold;
- how much accuracy is lost: average error of the last week against the model's first week.

A warning is only recorded and shown. Retraining needs a very large change, or a warning
that lasts or that comes with a much larger error. The numbers live in the settings.
"""
from __future__ import annotations

import math

import pandas as pd

NORMAL = "normal"
WARNING = "warning"
RETRAIN = "retrain"

LARGE_CHANGE = "large_change"
REPEATED_WARNING = "repeated_warning"
ERROR_GROWTH = "error_growth"


def decide(psi, warning_checks, growth, settings) -> tuple[str | None, str | None]:
    """Return (level, reason); reason is set only for retrain. No PSI means no level."""
    if psi is None or not math.isfinite(psi):
        return None, None
    if psi <= settings.drift_traffic_psi_threshold:
        return NORMAL, None
    if psi > settings.drift_traffic_retrain_psi_threshold:
        return RETRAIN, LARGE_CHANGE
    if settings.drift_warning_checks > 0 and warning_checks >= settings.drift_warning_checks:
        return RETRAIN, REPEATED_WARNING
    if growth is not None and growth > settings.drift_error_growth_threshold:
        return RETRAIN, ERROR_GROWTH
    return WARNING, None


def warnings_in_a_row(earlier_checks, current_end, threshold) -> int:
    """Days in a row above the threshold just before this check.

    `earlier_checks` holds (window end, PSI, days in a row stored with that check) of the
    same model, latest check first. One day counts once, however often it was checked; a
    day without a PSI (skipped, failed or not checked) neither counts nor resets. Only the
    latest checks of a region are kept, so the count goes on from the oldest one left.
    """
    by_day = {}
    for end, psi, stored in earlier_checks:
        day = pd.Timestamp(end).date()
        if psi is not None and day < pd.Timestamp(current_end).date():
            by_day.setdefault(day, (psi, stored))
    count, stored = 0, None
    for day in sorted(by_day, reverse=True):
        psi, stored = by_day[day]
        if psi <= threshold:
            return count
        count += 1
    return count + max(0, (stored or 1) - 1)
