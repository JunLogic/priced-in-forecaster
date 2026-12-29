"""Empirical widening for the displayed reconstruction range."""

import math

# Rank 45 of 48 answered calculator-only dev tasks (seed 0). See eval/results for the fit.
RECONSTRUCTION_PADDING = 0.166


def fit_padding(rows, system="app", target_coverage=0.9):
    """Order statistic of distances outside the raw spread, measured in probability points."""
    errors = []
    for row in rows:
        spread = row["systems"][system].get("range")
        if spread is not None:
            low, high = spread
            truth = row["truth"]
            errors.append(max(low - truth, truth - high, 0.0))
    if not errors:
        raise ValueError("range calibration needs answered development tasks")
    rank = min(len(errors), math.ceil((len(errors) + 1) * target_coverage))
    return sorted(errors)[rank - 1], len(errors), rank
