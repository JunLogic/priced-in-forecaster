"""Scores and the paired interval of the plan's sections 6 and 7. Pure numpy."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .messages import CLIP

__all__ = ["BOOT_SEED", "N_BOOT", "brier", "log_score", "auc", "ece", "scores", "paired_interval", "logit", "sigmoid"]

BOOT_SEED = 20261223
N_BOOT = 10_000


def _p(p) -> np.ndarray:
    return np.clip(np.asarray(p, float), *CLIP)


def logit(p) -> np.ndarray:
    p = _p(p)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def brier(p, y) -> float:
    return float(np.mean((_p(p) - np.asarray(y, float)) ** 2))


def log_score(p, y) -> float:
    p, y = _p(p), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(p, y) -> float:
    """Chance that a YES question got a higher forecast than a NO question; ties count half."""
    from scipy.stats import rankdata

    p, y = _p(p), np.asarray(y, int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(p, y, bins: int = 10) -> float:
    """Calibration error: |mean forecast - share of YES| in ten equal-width bins, weighted by the rows in each."""
    p, y = _p(p), np.asarray(y, float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[which == b].mean() - y[which == b].mean()) * np.mean(which == b)
                     for b in range(bins) if (which == b).any()))


def scores(p, y) -> dict:
    return {"n": len(y), "brier": brier(p, y), "log": log_score(p, y), "auc": auc(p, y), "ece": ece(p, y),
            "mean_forecast": float(_p(p).mean()), "yes_rate": float(np.mean(y))}


def paired_interval(d: Sequence[float], clusters: Sequence, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Mean of d (candidate error - reference error) over the rows, with the interval of section 7: whole clusters drawn with
    replacement, each time (sum of d) / (number of rows). Below 0 means that the candidate is better."""
    d = np.asarray(d, float)
    names = sorted({str(c) for c in clusters})
    at = {c: i for i, c in enumerate(names)}
    idx = np.array([at[str(c)] for c in clusters])
    total = np.bincount(idx, weights=d, minlength=len(names))
    count = np.bincount(idx, minlength=len(names))
    draw = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    means = total[draw].sum(1) / count[draw].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "rows": len(d), "clusters": len(names)}
