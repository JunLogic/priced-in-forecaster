"""Evaluate a candidate child model on a price dict.

A :class:`~implied.app.schemas.Candidate` carries a validated spec plus ``meta`` (rung keys,
target key, field ids, part sub-models). Evaluating it needs only ``prices`` (market id -> p)
and the assumption values, so value overrides, knobs, sensitivities and ranges are all cheap
and never touch the store or the LLM (edit -> recompute <= 300 ms, §3.3).

Families: ``copy`` (± complement), ``ladder`` (date: hazard interpolation via
:func:`~implied.forecaster.ladder.fit_date_ladder`; threshold: monotone logit fit via
:func:`~implied.forecaster.ladder.fit_threshold_ladder`), ``partition`` (residual of a field,
with an overround-correction knob), ``logic`` (and/or of parts: Fréchet bounds and a dependence
knob ``rho``), ``prior`` (a user-entered number for no-basis questions).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..forecaster.ladder import fit_date_ladder, fit_threshold_ladder, isotonic

__all__ = ["ExecError", "evaluate", "frechet", "logic_estimate", "DEFAULT_KNOBS"]

_EPS = 1e-4

DEFAULT_KNOBS = {"extrapolation": 0.5, "hazard_interp": 1.0, "overround": 1.0, "rho": 0.0}


class ExecError(ValueError):
    pass


def _clip(p: float) -> float:
    return float(min(max(p, _EPS), 1 - _EPS))


def _price(prices: dict, mid: str) -> float:
    p = prices.get(mid)
    if p is None or not math.isfinite(p):
        raise ExecError(f"no price for {mid}")
    return float(p)


def frechet(ps: list[float], op: str) -> tuple[float, float]:
    """Bounds on P(all) (op 'and') or P(any) (op 'or') given only the marginals."""
    if op == "and":
        return max(0.0, sum(ps) - (len(ps) - 1)), min(ps)
    return max(ps), min(1.0, sum(ps))


def logic_estimate(ps: list[float], op: str, rho: float) -> float:
    """Point estimate between the Fréchet bounds: rho = 0 independence, +1 upper (comonotone)
    bound of P(A and B), -1 lower bound. For 'or', P(A or B) = sum - P(and) (two parts) and the
    'and' estimate drives it, so rho = +1 is the lowest P(or)."""
    lo, hi = frechet(ps, "and")
    ind = float(np.prod(ps))
    p_and = ind + rho * (hi - ind) if rho >= 0 else ind + rho * (ind - lo)
    if op == "and":
        return p_and
    if len(ps) == 2:
        return ps[0] + ps[1] - p_and
    p_none = float(np.prod([1 - p for p in ps]))  # n > 2: independence only
    return 1 - p_none


def _date_ladder(meta: dict, prices: dict, knobs: dict, used: list[str]) -> float:
    keys = [float(meta["rungs"][m]) for m in used]
    probs = [_price(prices, m) for m in used]
    target, as_of = float(meta["target"]), float(meta["as_of"])
    surv = meta.get("survival")
    damp = float(knobs.get("extrapolation", 0.5))
    p_h = fit_date_ladder(keys, probs, target, as_of, extrapolation="damped", damping=damp, survival=surv)
    w = float(knobs.get("hazard_interp", 1.0))
    if w >= 1.0:
        return p_h
    # linear-in-probability alternative between rungs (identical outside the rung span)
    order = np.argsort(keys)
    k = np.asarray(keys)[order]
    pr = np.asarray(probs)[order]
    s = bool(surv) if surv is not None else bool(len(k) >= 2 and np.corrcoef(k, pr)[0, 1] < 0)
    cum = 1 - pr if s else pr
    cum = isotonic(cum, increasing=True)
    if k[0] <= target <= k[-1]:
        p_lin = float(np.interp(target, k, cum))
    elif target < k[0]:
        p_lin = float(np.interp(target, [as_of, k[0]], [0.0, cum[0]]))
    else:
        return p_h
    p_lin = 1 - p_lin if s else p_lin
    return w * p_h + (1 - w) * p_lin


def evaluate(cand, prices: dict, knobs: Optional[dict] = None, excluded: frozenset = frozenset()) -> float:
    """p for one candidate (a :class:`Candidate` or a dict with ``family``, ``spec``, ``meta``)."""
    knobs = {**DEFAULT_KNOBS, **(knobs or {})}
    fam = cand.family if hasattr(cand, "family") else cand["family"]
    spec = cand.spec if hasattr(cand, "spec") else cand["spec"]
    meta = cand.meta if hasattr(cand, "meta") else cand.get("meta", {})
    neg = bool(meta.get("negate"))
    if fam == "copy":
        mid = spec["input"]
        if mid in excluded:
            raise ExecError(f"{mid} is excluded")
        p = _price(prices, mid)
        if meta.get("role") == "monotone_bound":
            return p
        p = 1 - p if spec.get("complement") else p
    elif fam == "ladder":
        used = [m for m in spec["inputs"] if m not in excluded]
        if len(used) < int(meta.get("min_rungs", 2)):
            raise ExecError("a ladder needs at least two rungs")
        if meta["dim"] == "date":
            p = _date_ladder(meta, prices, knobs, used)
            if meta.get("bound_side"):
                # Keep the fitted point consistent with the raw quote even at 0 or 1.
                # Compute the side at the queried coordinate so the chart can evaluate the curve.
                rung_price = _price(prices, used[0])
                rung = meta["rungs"][used[0]]
                if meta["target"] == rung:
                    return rung_price
                if (meta["target"] > rung) != bool(meta["survival"]):
                    return max(p, rung_price)
                return min(p, rung_price)
        else:
            vals = [float(meta["rungs"][m]) for m in used]
            p = fit_threshold_ladder(vals, [_price(prices, m) for m in used], float(meta["target"]),
                                     meta.get("direction"), extrapolation_damping=float(knobs.get("extrapolation", 0.5)))
    elif fam == "partition":
        named = [m for m in spec["inputs"] if m not in excluded]
        field = [m for m in meta.get("field", spec["inputs"]) if m not in excluded]
        mode = meta.get("mode", "residual")
        if not field or (meta.get("bucket") and mode == "listed_others" and not named):
            raise ExecError("the selected partition needs a priced bucket")
        total = sum(_price(prices, m) for m in field)
        scale = 1.0
        if total > 1.0:
            scale = 1.0 + float(knobs.get("overround", 1.0)) * (total - 1.0)  # 1 = fully normalise the overround
        if mode == "heuristic_residual":
            p = max(0.0, 1.0 - total) * (1.0 if spec["complete"] else spec["residual_share"])
        elif mode == "residual":  # P(none of the named) = 1 - sum(named)/scale
            p = 1.0 - sum(_price(prices, m) for m in named) / scale
        else:  # "listed_others": sum of the other listed alternatives (lower bound if the field is incomplete)
            others = [m for m in field if m not in set(meta.get("named", []))]
            p = sum(_price(prices, m) for m in others) / scale
        p = min(max(p, 0.0), 1.0)
    elif fam == "logic":
        parts = meta["parts"]
        ps = [evaluate(pc, prices, knobs, excluded) for pc in parts]
        p = logic_estimate(ps, meta["op"], float(knobs.get("rho", 0.0)))
    elif fam == "prior":
        p = float(spec["p"])
    else:
        raise ExecError(f"cannot evaluate family {fam!r}")
    if neg:
        p = 1 - p
    return _clip(p)
