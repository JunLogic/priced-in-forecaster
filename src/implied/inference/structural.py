"""Structural (approximate) inference for targets that markets do not pin down.

When the target is not identified, the engine needs a *function* linking it to
priced drivers. We use the smallest model that is still honest:

    logit P(T | d) = beta_0 + sum_i beta_i d_i   (+ optional pairwise interactions)

with each beta given as a mean and a standard deviation (elicited from an LLM,
a human analyst, or later learned from data). The joint distribution of the
drivers comes from the markets: maximum entropy subject to each driver's
market probability and, optionally, elicited pairwise dependence (a Gaussian
copula correlation, converted to a joint probability). The structural prior
is then I-projected onto every priced constraint, so the result always agrees
with the markets wherever the markets say something.

Uncertainty is propagated by Monte Carlo over (a) market intervals and (b)
parameter uncertainty. The output is a *distribution* over P(T) (the
"probability of a probability"), plus a variance split, local sensitivities,
and the model-free identification bounds for comparison.

For expected values (``kind="expectation"``) the target is a number with
conditional mean mu(d) = mu_0 + sum_i delta_i d_i instead of a logistic CPT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy.stats import multivariate_normal, norm

from ..logic.bounds import Bounds, PricedEvent, probability_bounds
from ..logic.formula import Formula
from ..logic.maxent import coherent_mids, i_projection
from ..logic.worlds import WorldSpace

__all__ = [
    "Driver",
    "Interaction",
    "Dependence",
    "StructuralModel",
    "StructuralResult",
    "structural_estimate",
    "copula_joint",
]


@dataclass
class Driver:
    symbol: str
    effect: float  # log-odds shift (probability) or additive shift (expectation)
    effect_sd: float = 0.0
    rationale: str = ""


@dataclass
class Interaction:
    a: str
    b: str
    effect: float
    effect_sd: float = 0.0


@dataclass
class Dependence:
    """Latent Gaussian-copula correlation between two driver atoms."""

    a: str
    b: str
    rho: float


@dataclass
class StructuralModel:
    target: str
    baseline: float  # logit (probability) or mu_0 (expectation)
    baseline_sd: float = 0.0
    drivers: list = field(default_factory=list)
    interactions: list = field(default_factory=list)
    dependence: list = field(default_factory=list)
    kind: str = "probability"  # or "expectation"

    def symbols(self) -> list[str]:
        return [d.symbol for d in self.drivers]


@dataclass
class StructuralResult:
    central: float
    mean: float
    quantiles: dict
    samples: np.ndarray
    bounds: Optional[Bounds]
    sensitivities: dict
    variance_share: dict
    notes: list = field(default_factory=list)

    def interval(self, level: float = 0.9) -> tuple[float, float]:
        a = (1 - level) / 2
        return float(np.quantile(self.samples, a)), float(np.quantile(self.samples, 1 - a))

    def summary(self) -> str:
        q = self.quantiles
        s = f"central {self.central:.4f} | median {q[0.5]:.4f} | 90% [{q[0.05]:.4f}, {q[0.95]:.4f}]"
        if self.bounds is not None:
            s += f" | market-forced bounds {self.bounds}"
        return s


def copula_joint(pa: float, pb: float, rho: float) -> float:
    """P(A and B) for binary events whose latent drivers have correlation rho."""
    pa, pb = np.clip([pa, pb], 1e-9, 1 - 1e-9)
    if abs(rho) < 1e-12:
        return float(pa * pb)
    z = [norm.ppf(pa), norm.ppf(pb)]
    return float(multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf(z))


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _sample_prob(e: PricedEvent, rng: np.random.Generator) -> float:
    """Two-piece logit-normal draw: median at the mid, 2.5% / 97.5% quantiles at lo / hi.

    Intervals are often asymmetric in logit space (e.g. a carry band that reaches
    zero for a long-dated longshot), so each side gets its own scale. A symmetric
    logit-normal would overshoot badly on the narrow side.
    """
    if e.hi - e.lo < 1e-9:
        return float(e.mid)
    lo, hi = max(e.lo, 1e-4), min(e.hi, 1 - 1e-4)
    mid = float(np.clip(e.mid, lo, hi))
    mu = _logit(mid)
    z = rng.standard_normal()
    sd = (mu - _logit(lo)) / 1.96 if z < 0 else (_logit(hi) - mu) / 1.96
    return float(1 / (1 + np.exp(-(mu + max(sd, 0.0) * z))))


class _Evaluator:
    """Computes P(T) (or E[Y]) for one draw of market probabilities and parameters."""

    def __init__(self, space: WorldSpace, events: Sequence[PricedEvent], model: StructuralModel):
        self.space, self.events, self.model = space, list(events), model
        idx = {a: i for i, a in enumerate(space.atoms)}
        for s in model.symbols() + ([model.target] if model.kind == "probability" else []):
            if s not in idx:
                raise ValueError(f"Symbol {s!r} missing from world space atoms {space.atoms}")
        W = space.worlds
        self.D = np.vstack([W[:, idx[s]] for s in model.symbols()]).T.astype(float) if model.drivers else np.zeros((W.shape[0], 0))
        self.I = (
            np.vstack([W[:, idx[x.a]] & W[:, idx[x.b]] for x in model.interactions]).T.astype(float)
            if model.interactions else np.zeros((W.shape[0], 0))
        )
        self.T = W[:, idx[model.target]].astype(float) if model.kind == "probability" else None
        self.A_all = np.vstack([space.indicator(e.formula) for e in self.events]) if self.events else np.zeros((0, W.shape[0]))
        tgt = model.target if model.kind == "probability" else None
        self.driver_rows = [i for i, e in enumerate(self.events) if tgt is None or tgt not in e.formula.atoms]
        self.dep_rows = [space.indicator(f"{d.a} & {d.b}") for d in model.dependence]
        self.marg_index = {}
        for d in model.dependence:
            for s in (d.a, d.b):
                if s not in self.marg_index:
                    self.marg_index[s] = space.indicator(s)

    def __call__(self, mids: np.ndarray, beta0: float, betas: np.ndarray, inter: np.ndarray) -> float:
        sp = self.space
        # 1. driver joint: maxent subject to driver-only market constraints + copula pairwise joints
        rows = [self.A_all[i] for i in self.driver_rows]
        tg = [mids[i] for i in self.driver_rows]
        if self.model.dependence:
            # marginal for each dependent symbol: use the market-implied value from a uniform-prior projection
            base = i_projection(sp, np.vstack(rows), np.array(tg)) if rows else None
            for d, row in zip(self.model.dependence, self.dep_rows):
                pa = float(self.marg_index[d.a] @ base.p) if base is not None else 0.5
                pb = float(self.marg_index[d.b] @ base.p) if base is not None else 0.5
                rows.append(row)
                tg.append(copula_joint(pa, pb, d.rho))
        if rows:
            qd = i_projection(sp, np.vstack(rows), np.array(tg)).p
        else:
            qd = np.ones(sp.n_worlds) / sp.n_worlds
        eta = beta0 + self.D @ betas + (self.I @ inter if inter.size else 0.0)
        if self.model.kind == "expectation":
            p = qd if not len(self.events) else i_projection(sp, self.A_all, mids, prior=qd).p
            return float(p @ eta)
        pt = 1 / (1 + np.exp(-eta))
        prior = qd * np.where(self.T > 0.5, pt, 1 - pt)
        if prior.sum() <= 0:
            prior = qd
        post = i_projection(sp, self.A_all, mids, prior=prior).p if len(self.events) else prior / prior.sum()
        return float(self.T @ post)


def structural_estimate(
    space: WorldSpace,
    events: Sequence[PricedEvent],
    model: StructuralModel,
    n_samples: int = 400,
    seed: int = 0,
    overrides: Optional[dict] = None,
    compute_bounds: bool = True,
) -> StructuralResult:
    """Monte Carlo structural estimate with variance split and sensitivities.

    ``overrides`` maps an event name to a probability the user wants to impose
    (e.g. a diplomat's private view), replacing that market's interval.
    """
    rng = np.random.default_rng(seed)
    events = list(events)
    notes = []
    if overrides:
        new = []
        for e in events:
            if e.name in overrides:
                v = float(overrides[e.name])
                new.append(PricedEvent(e.formula, v, v, v, e.name))
                notes.append(f"override {e.name} = {v:.3f}")
            else:
                new.append(e)
        events = new
    ev = _Evaluator(space, events, model)
    mids0 = coherent_mids(space, events) if events else np.zeros(0)
    b0 = model.baseline
    bs = np.array([d.effect for d in model.drivers])
    ins = np.array([x.effect for x in model.interactions])
    central = ev(mids0, b0, bs, ins)

    def draw(market: bool, params: bool) -> float:
        if market and events:
            raw = [_sample_prob(e, rng) for e in events]
            tmp = [PricedEvent(e.formula, r, r, r, e.name, e.weight) for e, r in zip(events, raw)]
            mids = coherent_mids(space, tmp)
        else:
            mids = mids0
        if params:
            beta0 = b0 + model.baseline_sd * rng.standard_normal()
            betas = bs + np.array([d.effect_sd for d in model.drivers]) * rng.standard_normal(len(bs))
            inter = ins + np.array([x.effect_sd for x in model.interactions]) * rng.standard_normal(len(ins))
        else:
            beta0, betas, inter = b0, bs, ins
        return ev(mids, beta0, betas, inter)

    samples = np.array([draw(True, True) for _ in range(n_samples)])
    n_split = max(50, n_samples // 4)
    var_m = float(np.var([draw(True, False) for _ in range(n_split)]))
    var_p = float(np.var([draw(False, True) for _ in range(n_split)]))
    tot = var_m + var_p
    share = {"market": var_m / tot, "parameters": var_p / tot} if tot > 0 else {"market": 0.0, "parameters": 0.0}

    sens = {}
    h = 0.01
    for i, e in enumerate(events):
        up, dn = mids0.copy(), mids0.copy()
        up[i] = min(1.0, up[i] + h)
        dn[i] = max(0.0, dn[i] - h)
        tmp_up = [PricedEvent(x.formula, v, v, v, x.name) for x, v in zip(events, up)]
        tmp_dn = [PricedEvent(x.formula, v, v, v, x.name) for x, v in zip(events, dn)]
        f_up = ev(coherent_mids(space, tmp_up), b0, bs, ins)
        f_dn = ev(coherent_mids(space, tmp_dn), b0, bs, ins)
        sens[e.name] = float((f_up - f_dn) / (up[i] - dn[i])) if up[i] > dn[i] else 0.0

    bounds = None
    if compute_bounds and model.kind == "probability":
        bounds = probability_bounds(space, events, model.target)
    qs = {q: float(np.quantile(samples, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    return StructuralResult(central, float(samples.mean()), qs, samples, bounds, sens, share, notes)
