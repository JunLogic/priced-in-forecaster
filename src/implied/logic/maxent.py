"""Maximum-entropy and minimum cross-entropy (I-projection) point estimates.

Bounds tell you what the market *forces*; a point estimate needs one more
assumption. We use the least-committal one: among all distributions over the
feasible worlds that reproduce the (coherent) market mids, choose the one
closest in KL divergence to a prior q. With a uniform prior this is Jaynes'
maximum entropy; with a structural prior (from an LLM- or human-specified
model) it is the minimal update of that model needed to agree with markets.

We solve the convex dual

    min_lambda  log sum_w q_w exp(lambda . a_w) - lambda . m + (tau/2)|lambda|^2

whose solution is an exponential-family tilt p_w ∝ q_w exp(lambda . a_w).
The small ridge tau keeps the problem well-posed when the targets sit on the
boundary of the marginal polytope (e.g. P(A) = P(B) with A ⊆ B).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp

from .bounds import PricedEvent
from .formula import Formula
from .worlds import WorldSpace

__all__ = ["IProjection", "coherent_mids", "i_projection", "maxent_estimate"]


@dataclass
class IProjection:
    p: np.ndarray  # distribution over feasible worlds
    multipliers: np.ndarray
    max_residual: float
    adjusted_targets: np.ndarray
    kl_to_prior: float

    def prob(self, space: WorldSpace, formula: Union[str, Formula]) -> float:
        return float(space.indicator(formula) @ self.p)


def coherent_mids(space: WorldSpace, events: Sequence[PricedEvent]) -> np.ndarray:
    """Project market mids onto the coherent set with minimum weighted L1 change.

    If the mids are already coherent they are returned unchanged.
    """
    K, m = space.n_worlds, len(events)
    if m == 0:
        return np.zeros(0)
    A = np.vstack([space.indicator(e.formula) for e in events])
    mids = np.array([e.mid for e in events], dtype=float)
    w = np.array([e.weight for e in events], dtype=float)
    I = np.eye(m)
    # A p - s+ + s- = mid  (equality with slacks)
    A_eq = np.vstack([
        np.hstack([A, -I, I]),
        np.hstack([np.ones((1, K)), np.zeros((1, 2 * m))]),
    ])
    b_eq = np.concatenate([mids, [1.0]])
    c = np.concatenate([np.zeros(K), w, w])
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * (K + 2 * m), method="highs")
    if res.status != 0:  # pragma: no cover
        raise RuntimeError(f"Coherent projection failed: {res.message}")
    return A @ res.x[:K]


def i_projection(
    space: WorldSpace,
    A: np.ndarray,
    targets: np.ndarray,
    prior: Optional[np.ndarray] = None,
    tau: float = 1e-7,
) -> IProjection:
    """Minimum-KL distribution with E_p[A] ≈ targets (rows of A are indicators)."""
    K = space.n_worlds
    q = np.ones(K) / K if prior is None else np.asarray(prior, dtype=float)
    if q.shape != (K,) or np.any(q < 0) or q.sum() <= 0:
        raise ValueError("prior must be a non-negative vector over feasible worlds")
    q = q / q.sum()
    support = q > 0
    logq = np.full(K, -np.inf)
    logq[support] = np.log(q[support])
    A = np.atleast_2d(np.asarray(A, dtype=float))
    targets = np.asarray(targets, dtype=float)
    m = A.shape[0]
    if m == 0:
        return IProjection(q, np.zeros(0), 0.0, targets, 0.0)
    As = A[:, support]
    lq = logq[support]

    def fg(lam):
        z = lq + lam @ As
        lse = logsumexp(z)
        ps = np.exp(z - lse)
        f = lse - lam @ targets + 0.5 * tau * lam @ lam
        g = As @ ps - targets + tau * lam
        return f, g

    res = minimize(fg, np.zeros(m), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000, "gtol": 1e-12, "ftol": 1e-15})
    lam = res.x
    z = lq + lam @ As
    ps = np.exp(z - logsumexp(z))
    p = np.zeros(K)
    p[support] = ps
    resid = float(np.max(np.abs(A @ p - targets)))
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = float(np.sum(np.where(p > 0, p * (np.log(np.where(p > 0, p, 1)) - logq), 0.0)))
    return IProjection(p, lam, resid, targets, kl)


def maxent_estimate(
    space: WorldSpace,
    events: Sequence[PricedEvent],
    target: Union[str, Formula],
    prior: Optional[np.ndarray] = None,
    tau: float = 1e-7,
) -> tuple[float, IProjection]:
    """Point estimate of P(target): I-projection of ``prior`` onto coherent mids."""
    if events:
        A = np.vstack([space.indicator(e.formula) for e in events])
        mids = coherent_mids(space, events)
    else:
        A, mids = np.zeros((0, space.n_worlds)), np.zeros(0)
    proj = i_projection(space, A, mids, prior=prior, tau=tau)
    return proj.prob(space, target), proj
