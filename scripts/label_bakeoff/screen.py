"""Statistical screen on one (target, candidate) pair: does price co-movement look like an answer key?

Prices are read only through ``world.View`` with ``as_of`` set one second before the task's as-of date, so every
read is strictly before it (``View`` raises ``LeakError`` otherwise; it is never caught). The screen is a labelling
tool, so the target's own past is visible to it; markets the task hides stay hidden.

Daily grid: ``t = (task.as_of - 1) - n days``. Prices are the repo's as-of prices (last observation, at most 4 days
old), logit transformed after clipping to [0.01, 0.99].
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import numpy as np

from implied.forecaster.world import DAY, View

CLIP = 0.01
MIN_CHANGES = 14
MIN_LEVELS_EG = 60


def screen_view(world, task, target_id: str) -> View:
    return View(world.cache, int(task.as_of) - 1, frozenset(task.hidden), target_id, True)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def series(view: View, first_ts, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """Aligned logit prices of two markets on the daily grid ending at ``view.as_of``; NaN where missing."""
    lo = max(first_ts(a), first_ts(b))
    n = (view.as_of - lo) // DAY + 1 if lo <= view.as_of else 0
    grid = [view.as_of - i * DAY for i in range(n - 1, -1, -1)]

    def get(m):
        return np.array([np.nan if (x := view.price(m, t)) is None else x for t in grid], float)

    return logit(get(a)), logit(get(b))


def correlations(x: np.ndarray, y: np.ndarray) -> dict:
    """Pearson and Spearman correlation of daily changes (consecutive days where both are present)."""
    from scipy.stats import pearsonr, spearmanr

    out = {"n_changes": 0, "pearson": None, "pearson_p": None, "spearman": None, "spearman_p": None}
    if len(x) < 2:
        return out
    dx, dy = np.diff(x), np.diff(y)
    ok = ~np.isnan(dx) & ~np.isnan(dy)
    out["n_changes"] = int(ok.sum())
    dx, dy = dx[ok], dy[ok]
    if len(dx) < MIN_CHANGES or np.ptp(dx) == 0 or np.ptp(dy) == 0:
        return out
    r, p = pearsonr(dx, dy)
    s, q = spearmanr(dx, dy)
    out.update(pearson=float(r), pearson_p=float(p), spearman=float(s), spearman_p=float(q))
    return out


def engle_granger(x: np.ndarray, y: np.ndarray) -> dict:
    """Engle-Granger test of target ``x`` on candidate ``y`` (logit levels, days where both are present)."""
    from statsmodels.tsa.stattools import coint

    ok = ~np.isnan(x) & ~np.isnan(y)
    out = {"n_levels": int(ok.sum()), "eg_p": None, "eg_note": ""}
    x, y = x[ok], y[ok]
    if len(x) < MIN_LEVELS_EG:
        return out
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        out["eg_note"] = "constant series"
        return out
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            t, p, _ = coint(x, y)
        if any("colinear" in str(i.message).lower() or "collinear" in str(i.message).lower() for i in w):
            out["eg_note"] = "collinear"
        out["eg_p"] = float(p) if math.isfinite(float(p)) else (0.0 if float(t) == -math.inf else None)
    except (ValueError, np.linalg.LinAlgError) as e:
        out["eg_note"] = f"failed: {type(e).__name__}"
    return out


def score(stats: dict) -> Optional[float]:
    """Screen score used for sampling: max |r| over Pearson and Spearman of daily changes."""
    vals = [abs(stats[k]) for k in ("pearson", "spearman") if stats.get(k) is not None]
    return max(vals) if vals else None
