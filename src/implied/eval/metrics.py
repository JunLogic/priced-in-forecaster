"""Scoring and calibration metrics, plus paired bootstrap comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

__all__ = [
    "brier", "log_score", "ece", "reliability", "interval_coverage", "paired_bootstrap", "BootstrapResult",
]

_EPS = 1e-6


def brier(p: Sequence[float], y: Sequence[int]) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def log_score(p: Sequence[float], y: Sequence[int]) -> float:
    """Mean negative log-likelihood (lower is better)."""
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(p: Sequence[float], y: Sequence[int], bins: int = 10) -> list[tuple[float, float, int]]:
    """Equal-mass bins: (mean forecast, observed frequency, count)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    order = np.argsort(p)
    out = []
    for chunk in np.array_split(order, bins):
        if len(chunk):
            out.append((float(p[chunk].mean()), float(y[chunk].mean()), int(len(chunk))))
    return out


def ece(p: Sequence[float], y: Sequence[int], bins: int = 10) -> float:
    rel = reliability(p, y, bins)
    n = sum(c for _, _, c in rel)
    return float(sum(c * abs(f - o) for f, o, c in rel) / max(n, 1))


def interval_coverage(lo: Sequence[float], hi: Sequence[float], truth: Sequence[float]) -> dict:
    lo, hi, t = np.asarray(lo, float), np.asarray(hi, float), np.asarray(truth, float)
    inside = (t >= lo) & (t <= hi)
    return {"coverage": float(inside.mean()), "mean_width": float(np.mean(hi - lo)), "n": int(len(t))}


@dataclass
class BootstrapResult:
    mean_diff: float
    ci_low: float
    ci_high: float
    n: int

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0

    def __str__(self) -> str:
        return f"{self.mean_diff:+.4f} [{self.ci_low:+.4f}, {self.ci_high:+.4f}] (n={self.n})"


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 5000, level: float = 0.95,
                     seed: int = 0, stat: Callable[[np.ndarray], float] = np.mean) -> BootstrapResult:
    """CI for stat(a - b) by resampling paired units (e.g. per-target losses)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = np.array([stat(d[i]) for i in idx])
    alpha = (1 - level) / 2
    return BootstrapResult(float(stat(d)), float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha)), len(d))
