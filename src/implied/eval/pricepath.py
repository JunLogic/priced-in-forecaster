"""E1: does a set of selected input markets carry information about a target?

For a held-out target X and inputs S (chosen from text only), align daily
prices, fit a ridge regression of logit p_X(t) on logit p_S(t) over an early
window, and measure out-of-sample RMSE (in probability space) on the later
window. Each target contributes many observations, which sidesteps the
one-resolution-per-question sample-size problem. Comparing selectors on the
same targets with a paired bootstrap gives a clean test of "does discovery find
information?".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from ..data.store import MarketStore
from .metrics import paired_bootstrap

__all__ = ["align_series", "pricepath_score", "PricePathResult", "compare_selectors"]


def _logit(p):
    p = np.clip(np.asarray(p, float), 0.005, 0.995)
    return np.log(p / (1 - p))


def align_series(store: MarketStore, target_id: str, input_ids: Sequence[str],
                 start: Optional[int] = None, end: Optional[int] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily-aligned (ts, y, X) using last observation carried forward for inputs."""
    tgt = store.price_series(target_id, start, end)
    ts = np.array([p.ts for p in tgt])
    y = np.array([p.mid() for p in tgt], dtype=float)
    cols = []
    for mid in input_ids:
        s = store.price_series(mid, start, end)
        if not s:
            continue
        sts = np.array([p.ts for p in s])
        sv = np.array([p.mid() for p in s], dtype=float)
        idx = np.searchsorted(sts, ts, side="right") - 1
        col = np.where(idx >= 0, sv[np.clip(idx, 0, None)], np.nan)
        cols.append(col)
    X = np.vstack(cols).T if cols else np.zeros((len(ts), 0))
    ok = ~np.isnan(y) & (np.all(~np.isnan(X), axis=1) if X.shape[1] else True)
    return ts[ok], y[ok], X[ok]


@dataclass
class PricePathResult:
    rmse: float
    rmse_baseline: float  # zero-change (changes mode) or carry-forward (levels mode)
    r2_oos: float  # 1 - SSE_model / SSE_baseline on the test window
    n_test: int
    n_inputs: int


def _ridge(A: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    reg = alpha * np.eye(A.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + reg, A.T @ y)


def pricepath_score(y: np.ndarray, X: np.ndarray, train_frac: float = 0.6, alpha: float = 1.0,
                    mode: str = "changes") -> PricePathResult:
    """Out-of-sample fit of the target's price path from the inputs' price paths.

    ``mode="changes"`` (default) regresses daily logit *changes* of the target on
    contemporaneous logit changes of the inputs. Co-movement is robust to the
    level drift that occurs as markets approach resolution, so it is the cleaner
    test of shared information. ``mode="levels"`` regresses logit levels.
    """
    n = len(y)
    if n < 12:
        raise ValueError("need at least 12 aligned observations")
    ly = _logit(y)
    lX = _logit(X) if X.shape[1] else X
    if mode == "changes":
        ly, lX = np.diff(ly), np.diff(lX, axis=0) if X.shape[1] else np.zeros((n - 1, 0))
        n = n - 1
    k = int(n * train_frac)
    ytr, yte = ly[:k], ly[k:]
    base = np.zeros(n - k) if mode == "changes" else np.full(n - k, ly[k - 1])
    if lX.shape[1] == 0:
        pred = np.full(n - k, ytr.mean() if mode == "levels" else 0.0)
    else:
        Xtr, Xte = lX[:k], lX[k:]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        A = np.hstack([np.ones((k, 1)), (Xtr - mu) / sd])
        beta = _ridge(A, ytr, alpha)
        pred = np.hstack([np.ones((n - k, 1)), (Xte - mu) / sd]) @ beta
    sse, sse_b = float(np.sum((pred - yte) ** 2)), float(np.sum((base - yte) ** 2))
    return PricePathResult(float(np.sqrt(sse / (n - k))), float(np.sqrt(sse_b / (n - k))),
                           1.0 - sse / sse_b if sse_b > 0 else 0.0, n - k, lX.shape[1])


Selector = Callable[[str, int], Sequence[str]]  # (target_id, k) -> input market ids


def compare_selectors(store: MarketStore, targets: Sequence[str], selectors: dict, k: int = 5,
                      train_frac: float = 0.6, alpha: float = 1.0, baseline: str = "random",
                      mode: str = "changes", end: Optional[Callable[[str], Optional[int]]] = None) -> dict:
    """Run E1 for each selector on the same targets; paired bootstrap of OOS R^2 vs ``baseline``.

    ``end(target_id)`` optionally truncates each series (e.g. a margin before resolution,
    where prices saturate and stop carrying comparable information).
    """
    per: dict[str, list[float]] = {name: [] for name in selectors}
    used_targets = []
    for t in targets:
        row = {}
        try:
            for name, sel in selectors.items():
                ids = [i for i in sel(t, k) if i != t]
                _, y, X = align_series(store, t, ids, end=end(t) if end else None)
                row[name] = pricepath_score(y, X, train_frac, alpha, mode).r2_oos
        except ValueError:
            continue
        for name, v in row.items():
            per[name].append(v)
        used_targets.append(t)
    # R^2 has a long left tail (targets that saturate or jump in the test window), so the
    # headline statistic is the median, and paired comparisons bootstrap the median difference.
    out = {"n_targets": len(used_targets), "metric": f"out-of-sample R^2 ({mode}), median over targets",
           "median_r2": {n: float(np.median(v)) for n, v in per.items() if v},
           "mean_r2_clipped": {n: float(np.mean(np.clip(v, -1, 1))) for n, v in per.items() if v}}
    if baseline in per and per[baseline]:
        out["vs_" + baseline] = {
            n: paired_bootstrap(per[n], per[baseline], stat=np.median) for n in per if n != baseline and per[n]
        }
    out["per_target"] = per
    return out
