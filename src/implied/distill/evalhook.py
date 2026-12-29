"""Evaluation hook for TUNE (written now, run later; tested on synthetic data only). Pure numpy.

The confirmation shrinks a raw probability p toward B:  ``q = sigmoid(lam * logit(p) + (1 - lam) * logit(b))``.
:func:`fit_lambda` picks lam on the out-of-fold TRAIN predictions only (a model never predicts a task it trained on);
:func:`evaluate` then scores q on TUNE against B and against heuristic v1.2: mean KL(truth || .) per task and the paired
gain ``KL(reference) - KL(q)`` with the event-clustered percentile bootstrap of ``implied.forecaster.gates``
(2,000 draws, seed 0). Truth for TUNE comes from the caller, joined at evaluation time through the scorer.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from implied.forecaster.gates import BOOT_SEED, N_BOOT, cluster_bootstrap
from implied.forecaster.reward import kl
from implied.forecaster.shrinkage import shrink_prob

__all__ = ["LAMBDA_GRID", "mean_kl", "fit_lambda", "shrink", "evaluate", "oof_complete", "STRATA", "evaluate_strata",
           "STRATA_NOTE"]

LAMBDA_GRID = tuple(round(i / 100, 2) for i in range(0, 101))
STRATA = ("hidden-event", "isolated", "ladder", "siblings")
STRATA_NOTE = ("DESCRIPTIVE: per-stratum means of the same shrunk q (same lambda, same truth read, same event-clustered "
               "bootstrap: 2,000 draws, seed 0, within each stratum). Not part of the selection rule (D-73).")


def _kl_vec(y, q) -> np.ndarray:
    return np.array([kl(float(a), float(b)) for a, b in zip(y, q)])


def shrink(p, b, lam: float) -> np.ndarray:
    """q = sigmoid(lam * logit(p) + (1 - lam) * logit(b)); the same function as the confirmation's shrink step."""
    return np.array([shrink_prob(float(a), float(c), lam, "logit") for a, c in zip(p, b)])


def mean_kl(y, p, b, lam: float) -> float:
    return float(_kl_vec(y, shrink(p, b, lam)).mean())


def oof_complete(train_ids: Sequence[str], oof: Mapping[str, float]) -> None:
    """Every TRAIN task needs an out-of-fold prediction: a partial set would fit lambda on a biased subset."""
    missing = [t for t in train_ids if t not in oof]
    if missing:
        raise ValueError(f"{len(missing)} TRAIN task(s) have no out-of-fold prediction, for example {missing[:3]}")


def fit_lambda(y, p_oof, b, grid: Sequence[float] = LAMBDA_GRID) -> dict:
    """lam minimising the mean KL of the shrunk out-of-fold TRAIN predictions (ties go to the smaller lam, i.e. more
    shrinkage). Returns lam, its mean KL, and the KL at lam = 0 (that is B) and lam = 1 (the raw prediction)."""
    y, p_oof, b = (np.asarray(x, float) for x in (y, p_oof, b))
    scores = [mean_kl(y, p_oof, b, lam) for lam in grid]
    i = int(np.argmin(scores))
    return {"lam": float(grid[i]), "mean_kl": float(scores[i]), "mean_kl_b": float(scores[0]),
            "mean_kl_raw": float(scores[-1]) if grid[-1] == 1.0 else float(mean_kl(y, p_oof, b, 1.0)), "n": len(y)}


def evaluate(truth: Mapping[str, float], rows: Sequence[dict], preds: Mapping[str, float], lam: float,
             n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """``rows``: TUNE dataset rows (``task_id, event_id, b``, optional ``v12_p``); ``preds``: {task_id: raw p};
    ``truth``: {task_id: price at as-of + 7 d}. Gains are positive when the model is better."""
    ids = [r["task_id"] for r in rows]
    absent = [t for t in ids if t not in preds or t not in truth]
    if absent:
        raise ValueError(f"{len(absent)} task(s) lack a prediction or a truth, for example {absent[:3]}")
    y = np.array([truth[t] for t in ids])
    b = np.array([r["b"] for r in rows])
    p = np.array([preds[t] for t in ids])
    events = [r["event_id"] for r in rows]
    q = shrink(p, b, lam)
    kl_q, kl_raw, kl_b = _kl_vec(y, q), _kl_vec(y, p), _kl_vec(y, b)
    out = {"n": len(ids), "events": len(set(events)), "lam": lam,
           "mean_kl": {"q": float(kl_q.mean()), "raw": float(kl_raw.mean()), "B": float(kl_b.mean())},
           "vs_B": cluster_bootstrap(kl_b - kl_q, events, n_boot, seed),
           "raw_vs_B": cluster_bootstrap(kl_b - kl_raw, events, n_boot, seed)}
    if all(r.get("v12_p") is not None for r in rows):
        kl_v = _kl_vec(y, [r["v12_p"] for r in rows])
        out["mean_kl"]["v1.2"] = float(kl_v.mean())
        out["vs_v1.2"] = cluster_bootstrap(kl_v - kl_q, events, n_boot, seed)
    return out


def evaluate_strata(truth: Mapping[str, float], rows: Sequence[dict], preds: Mapping[str, float], lam: float,
                    n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """The per-stratum block (Prompt 58): for each stratum in :data:`STRATA`, :func:`evaluate` on that stratum's rows
    only (mean KL of q, B, raw and v1.2; ``KL(B) - KL(q)`` and ``KL(v1.2) - KL(q)`` with the event-clustered bootstrap
    restricted to the stratum's events). Same ``truth``, ``preds`` and ``lam`` as the all-task result: no second
    truth read. A row without a stratum, or an unknown stratum, refuses the block (the loader guard requires one)."""
    bad = sorted({str(r.get("stratum")) for r in rows if r.get("stratum") not in STRATA})
    if bad:
        raise ValueError(f"rows with no or an unknown stratum: {bad[:3]}")
    out = {}
    for s in STRATA:
        sub = [r for r in rows if r["stratum"] == s]
        if not sub:
            out[s] = {"n": 0, "events": 0}
            continue
        out[s] = evaluate(truth, sub, preds, lam, n_boot, seed)
    return {"note": STRATA_NOTE, "lam": lam, "n": len(rows), "strata": out}
