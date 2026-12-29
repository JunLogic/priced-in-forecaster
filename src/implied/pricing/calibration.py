"""Logit recalibration of market prices.

Model:  P(outcome = 1 | price p, group g) = sigmoid(a_g + b_g * logit(p)).

b > 1 means prices are *underconfident* (compressed towards 50c), b < 1 means
overconfident; a shifts the level (a < 0 with b ≈ 1 is a longshot bias). The
empirical literature finds these parameters depend on domain and time to
resolution (e.g. political contracts underconfident at long horizons), so
groups are keyed by (domain, horizon bucket) and partially pooled towards the
global fit with weight n / (n + k).

The default recaliber is the identity (a = 0, b = 1): it changes nothing until
it has been fitted on resolved markets from the user's own data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Hashable, Iterable, Optional, Sequence

import numpy as np

__all__ = ["logit", "sigmoid", "LogitRecalibrator", "horizon_bucket"]

_EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def horizon_bucket(days_to_resolution: float) -> str:
    edges = [(1 / 24, "<1h"), (1, "<1d"), (7, "<1w"), (30, "<1m"), (180, "<6m")]
    for edge, name in edges:
        if days_to_resolution < edge:
            return name
    return ">=6m"


def _fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 100) -> tuple[float, float]:
    """Newton–Raphson for y ~ sigmoid(a + b x) with a tiny ridge (towards a=0, b=1)."""
    a, b = 0.0, 1.0
    for _ in range(iters):
        z = a + b * x
        p = 1 / (1 + np.exp(-z))
        w = p * (1 - p) + 1e-12
        g = np.array([np.sum(p - y) + l2 * a, np.sum((p - y) * x) + l2 * (b - 1)])
        H = np.array([[np.sum(w) + l2, np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x) + l2]])
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(a), float(b)


@dataclass
class LogitRecalibrator:
    global_params: tuple[float, float] = (0.0, 1.0)
    group_params: dict = field(default_factory=dict)
    group_counts: dict = field(default_factory=dict)
    shrinkage_k: float = 200.0

    def fit(
        self,
        prices: Sequence[float],
        outcomes: Sequence[int],
        groups: Optional[Sequence[Hashable]] = None,
        min_group: int = 30,
    ) -> "LogitRecalibrator":
        x = logit(prices)
        y = np.asarray(outcomes, dtype=float)
        self.global_params = _fit_logistic(x, y)
        self.group_params, self.group_counts = {}, {}
        if groups is not None:
            g = np.asarray(list(groups), dtype=object)
            for key in set(g.tolist()):
                mask = g == key
                n = int(mask.sum())
                if n >= min_group and 0 < y[mask].sum() < n:
                    self.group_params[key] = _fit_logistic(x[mask], y[mask])
                    self.group_counts[key] = n
        return self

    def params(self, group: Optional[Hashable] = None) -> tuple[float, float]:
        ga, gb = self.global_params
        if group is None or group not in self.group_params:
            return ga, gb
        a, b = self.group_params[group]
        n = self.group_counts[group]
        w = n / (n + self.shrinkage_k)
        return w * a + (1 - w) * ga, w * b + (1 - w) * gb

    def transform(self, p, group: Optional[Hashable] = None):
        a, b = self.params(group)
        return sigmoid(a + b * logit(p))

    def transform_interval(self, lo: float, hi: float, group: Optional[Hashable] = None) -> tuple[float, float]:
        """Monotone (for b > 0) so endpoints map to endpoints."""
        x, y = float(self.transform(lo, group)), float(self.transform(hi, group))
        return (min(x, y), max(x, y))

    def is_identity(self) -> bool:
        return not self.group_params and math.isclose(self.global_params[0], 0.0) and math.isclose(
            self.global_params[1], 1.0
        )
