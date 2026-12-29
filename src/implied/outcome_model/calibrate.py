"""Two-number (Platt) calibration and the small stack of forecasts: logistic regressions on log-odds.

The input is the forecast as the model made it, NOT clipped to [0.01, 0.99] (amendment 5): an untrained model that answers 0.9998
to everything may still order the questions, and clipping first would hide that. The caller clips the output before scoring.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from .data import cluster_folds
from .scoring import sigmoid

__all__ = ["fit", "apply", "cross_fitted", "raw_logit", "LIMIT"]

LIMIT = 15.0  # of the log-odds, only so that a stored 0 or 1 stays finite


def raw_logit(p) -> np.ndarray:
    p = np.asarray(p, float)
    with np.errstate(divide="ignore"):
        return np.clip(np.log(p) - np.log1p(-p), -LIMIT, LIMIT)


def _matrix(columns: Sequence[Sequence[float]]) -> np.ndarray:
    return np.column_stack([raw_logit(c) for c in columns])


def fit(columns: Sequence[Sequence[float]], y: Sequence[float], w: Optional[Sequence[float]] = None, c: float = 1e6) -> dict:
    """``columns``: one or more forecasts (probabilities) of the same rows. One column = Platt scaling. ``c`` = 1e6 means no
    penalty worth the name; the stack uses 1.0 because its columns are close to each other."""
    from sklearn.linear_model import LogisticRegression

    x, y = _matrix(columns), np.asarray(y, int)
    if len(set(y.tolist())) < 2:
        raise ValueError("a calibration needs both answers in its rows")
    m = LogisticRegression(C=c, max_iter=5000, tol=1e-8).fit(x, y, sample_weight=w)
    return {"coef": [float(v) for v in m.coef_[0]], "intercept": float(m.intercept_[0]), "rows": len(y), "C": c}


def apply(params: Mapping, columns: Sequence[Sequence[float]]) -> np.ndarray:
    return sigmoid(_matrix(columns) @ np.asarray(params["coef"]) + params["intercept"])


def cross_fitted(rows: Sequence[dict], p: Sequence[float], y: Sequence[float], k: int = 5) -> np.ndarray:
    """Platt scaling of each fifth of the clusters, fitted on the other four (plan, section 9 and amendment 1)."""
    fold = cluster_folds(rows, k)
    f = np.array([fold[r["cluster_id"]] for r in rows])
    p, y, out = np.asarray(p, float), np.asarray(y, int), np.empty(len(rows))
    for i in range(k):
        t = f == i
        if t.any():
            out[t] = apply(fit([p[~t]], y[~t]), [p[t]])
    return out
