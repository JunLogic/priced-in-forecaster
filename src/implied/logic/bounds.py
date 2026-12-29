"""Coherence, identification bounds and exact decompositions.

Given priced events E_i with probability intervals [lo_i, hi_i] and a world
space Omega (worlds consistent with hard logic), every coherent belief is a
distribution p over Omega with  lo_i <= sum_{w in E_i} p_w <= hi_i.

* **Coherence** (de Finetti): the system is coherent iff that polytope is
  non-empty. Otherwise there is a Dutch book (an arbitrage). We report the
  minimum total interval violation needed to restore coherence.
* **Identification bounds** (Boole, Hailperin, Nilsson): the tightest
  [L, U] for an unpriced target T are the min and max of sum_{w in T} p_w over
  the polytope. Fréchet bounds are the two-event special case.
* **Exact decomposition**: if the target's indicator lies in the affine span of
  the priced indicators on Omega, i.e. 1_T = c0 + sum_i c_i 1_{E_i} on every
  feasible world, then P(T) = c0 + sum_i c_i P(E_i) for *every* coherent
  distribution. The weights c are the user's "(+1)P(A) + (-1)P(B)" recipe made
  rigorous, and they also form a replicating portfolio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import numpy as np
from scipy.optimize import linprog

from .formula import Formula
from .worlds import WorldSpace

__all__ = [
    "PricedEvent",
    "CoherenceResult",
    "Bounds",
    "Decomposition",
    "check_coherence",
    "probability_bounds",
    "exact_decomposition",
]


@dataclass
class PricedEvent:
    """An event with a probability interval implied by market prices."""

    formula: Union[str, Formula]
    lo: float
    hi: float
    mid: Optional[float] = None
    name: str = ""
    weight: float = 1.0  # confidence weight used when restoring coherence

    def __post_init__(self) -> None:
        self.formula = Formula(self.formula)
        if not (0.0 <= self.lo <= self.hi <= 1.0):
            raise ValueError(f"Invalid interval [{self.lo}, {self.hi}] for {self.formula.text}")
        if self.mid is None:
            self.mid = 0.5 * (self.lo + self.hi)
        if not self.name:
            self.name = self.formula.text

    @classmethod
    def point(cls, formula: Union[str, Formula], p: float, name: str = "") -> "PricedEvent":
        return cls(formula, p, p, p, name)


@dataclass
class CoherenceResult:
    coherent: bool
    violation: float  # minimum total probability mass of interval violations
    adjustments: dict = field(default_factory=dict)  # name -> (needed_lo, needed_hi)


@dataclass
class Bounds:
    lower: float
    upper: float
    coherent: bool
    violation: float
    tol: float = 1e-7

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def identified(self) -> bool:
        return self.width <= max(self.tol, 1e-6)

    def __str__(self) -> str:
        tag = "identified" if self.identified else "partially identified"
        return f"[{self.lower:.4f}, {self.upper:.4f}] ({tag})"


@dataclass
class Decomposition:
    """P(target) = intercept + sum_i weights[name_i] * P(E_i), exactly."""

    intercept: float
    weights: dict
    residual: float

    def value(self, probs: dict) -> float:
        return self.intercept + sum(w * probs[k] for k, w in self.weights.items())

    def interval(self, events: Sequence[PricedEvent]) -> tuple[float, float]:
        """Propagate input intervals through the linear map (no joint coherence)."""
        lo = hi = self.intercept
        by_name = {e.name: e for e in events}
        for k, w in self.weights.items():
            e = by_name[k]
            lo += w * (e.lo if w > 0 else e.hi)
            hi += w * (e.hi if w > 0 else e.lo)
        return lo, hi

    def __str__(self) -> str:
        terms = [f"{self.intercept:+.3g}"] if abs(self.intercept) > 1e-12 else []
        terms += [f"({w:+.3g})·P({k})" for k, w in self.weights.items() if abs(w) > 1e-12]
        return " ".join(terms) if terms else "0"


def _event_matrix(space: WorldSpace, events: Sequence[PricedEvent]) -> np.ndarray:
    if not events:
        return np.zeros((0, space.n_worlds))
    return np.vstack([space.indicator(e.formula) for e in events])


def _lp_system(space: WorldSpace, events: Sequence[PricedEvent]):
    """Variables: [p (K), s_plus (m), s_minus (m)]. Returns A_ub, b_ub, A_eq, b_eq, bounds."""
    K, m = space.n_worlds, len(events)
    A = _event_matrix(space, events)
    lo = np.array([e.lo for e in events])
    hi = np.array([e.hi for e in events])
    I = np.eye(m)
    Z = np.zeros((m, m))
    # A p - s+ <= hi ;  -A p - s- <= -lo
    A_ub = np.vstack([np.hstack([A, -I, Z]), np.hstack([-A, Z, -I])]) if m else np.zeros((0, K))
    b_ub = np.concatenate([hi, -lo]) if m else np.zeros(0)
    A_eq = np.hstack([np.ones((1, K)), np.zeros((1, 2 * m))])
    b_eq = np.array([1.0])
    return A, A_ub, b_ub, A_eq, b_eq, [(0, None)] * (K + 2 * m)


def check_coherence(space: WorldSpace, events: Sequence[PricedEvent]) -> CoherenceResult:
    """Minimum weighted interval violation needed for a coherent distribution to exist."""
    K, m = space.n_worlds, len(events)
    if m == 0:
        return CoherenceResult(True, 0.0)
    A, A_ub, b_ub, A_eq, b_eq, bnds = _lp_system(space, events)
    w = np.array([e.weight for e in events])
    c = np.concatenate([np.zeros(K), w, w])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")
    if res.status != 0:  # pragma: no cover - LP is always feasible with slacks
        raise RuntimeError(f"Coherence LP failed: {res.message}")
    sp, sm = res.x[K:K + m], res.x[K + m:]
    violation = float(sp.sum() + sm.sum())
    adj = {
        e.name: (float(round(e.lo - sm[i], 10)), float(round(e.hi + sp[i], 10)))
        for i, e in enumerate(events)
        if sp[i] > 1e-9 or sm[i] > 1e-9
    }
    return CoherenceResult(violation <= 1e-9, violation, adj)


def probability_bounds(
    space: WorldSpace,
    events: Sequence[PricedEvent],
    target: Union[str, Formula],
    relax_if_incoherent: bool = True,
) -> Bounds:
    """Tightest [L, U] on P(target) over all coherent distributions.

    If the inputs are incoherent and ``relax_if_incoherent`` is set, intervals are
    widened by the minimum total amount needed (from :func:`check_coherence`) and
    bounds are computed on that minimally relaxed system.
    """
    K, m = space.n_worlds, len(events)
    t = space.indicator(target)
    coh = check_coherence(space, events)
    if not coh.coherent and not relax_if_incoherent:
        return Bounds(float("nan"), float("nan"), False, coh.violation)
    A, A_ub, b_ub, A_eq, b_eq, bnds = _lp_system(space, events)
    if m:
        w = np.array([e.weight for e in events])
        slack_row = np.concatenate([np.zeros(K), w, w])[None, :]
        A_ub = np.vstack([A_ub, slack_row])
        b_ub = np.concatenate([b_ub, [coh.violation + 1e-9]])
    out = []
    for sign in (1.0, -1.0):
        c = np.concatenate([sign * t, np.zeros(2 * m)])
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")
        if res.status != 0:  # pragma: no cover
            raise RuntimeError(f"Bounds LP failed: {res.message}")
        out.append(float(t @ res.x[:K]))
    lower, upper = min(out), max(out)
    return Bounds(max(0.0, lower), min(1.0, upper), coh.coherent, coh.violation)


def exact_decomposition(
    space: WorldSpace,
    events: Sequence[PricedEvent],
    target: Union[str, Formula],
    tol: float = 1e-9,
) -> Optional[Decomposition]:
    """Return the linear recipe for P(target) if it is generically identified.

    Solves 1_T = c0 * 1 + sum_i c_i * 1_{E_i} over feasible worlds (minimum-norm
    least squares). A zero residual means the target is identified for every
    coherent price vector, not just the current one.
    """
    t = space.indicator(target)
    cols = [np.ones(space.n_worlds)] + [space.indicator(e.formula) for e in events]
    X = np.vstack(cols).T
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    resid = float(np.max(np.abs(X @ coef - t))) if t.size else 0.0
    if resid > tol:
        return None
    coef = np.where(np.abs(coef) < 1e-12, 0.0, coef)
    coef = np.round(coef, 12)
    return Decomposition(
        intercept=float(coef[0]),
        weights={e.name: float(c) for e, c in zip(events, coef[1:]) if abs(c) > 0},
        residual=resid,
    )
