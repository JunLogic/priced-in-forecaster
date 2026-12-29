"""The model-spec language: what the parent model writes.

A spec is a small JSON object naming a model *family*, its inputs (market ids
from the context) and its settings. The parent's job is exactly what the user
described: choose the inputs, how to organise them, and which kind of model to
fit. The executor then runs the spec on the data.

Families (``*`` = needs the target's own history, i.e. forecast or resolve mode):

=============  ==============================================================
``copy``       p = p(input), or 1 - p(input) with ``complement: true``
``linear``     logit p = intercept + sum_i w_i logit p_i  (weights chosen by the parent)
``ladder``     fit sibling rungs (date or threshold) and read off the target's key;
               ``extrapolation`` (constant | damped | flat) controls reading beyond the last rung
``partition``  p = 1 - sum p_i over mutually exclusive siblings (``complete``), else a
               ``residual_share`` of the leftover mass
``logic``      maximum-entropy P(formula) over priced atoms, with hard constraints
``prior``      a constant probability
``nochange*``  p = target's current price
``blend*``     logit p = logit p_T + kappa (logit anchor - logit p_T); kappa fitted on
               the target's past (``kappa: null``) or given. ``anchor`` is any structural spec.
``ridge*``     regress the target's h-day logit change on features of the inputs
               (``gap`` = logit p_i - logit p_T, ``momentum`` = 7-day logit change)
               and the target's own momentum, fitted on its own past
``ensemble``   logit-average of ``components`` with ``weights``
=============  ==============================================================

Every spec may add ``shrink`` in [0, 1]: logit p is multiplied by (1 - shrink).
"""

from __future__ import annotations

from typing import Optional

from ..logic.formula import Formula, FormulaError

__all__ = ["SpecError", "FAMILIES", "HISTORY_FAMILIES", "validate_spec", "spec_inputs", "MAX_INPUTS"]

FAMILIES = {"copy", "linear", "ladder", "partition", "logic", "prior", "nochange", "blend", "ridge", "ensemble"}
HISTORY_FAMILIES = {"nochange", "blend", "ridge"}
MAX_INPUTS = 25
MAX_DEPTH = 3


class SpecError(ValueError):
    pass


def _num(d: dict, key: str, default=None, lo=None, hi=None):
    v = d.get(key, default)
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise SpecError(f"{key} must be a number, got {d.get(key)!r}")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise SpecError(f"{key}={v} outside [{lo}, {hi}]")
    return v


def _ids(d: dict, key: str, allowed: set, max_n: int = MAX_INPUTS, min_n: int = 1) -> list:
    v = d.get(key)
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise SpecError(f"{key} must be a list of market ids")
    v = list(dict.fromkeys(v))
    bad = [x for x in v if x not in allowed]
    if bad:
        raise SpecError(f"{key} uses ids not in the market list: {bad[:3]}")
    if not (min_n <= len(v) <= max_n):
        raise SpecError(f"{key} needs {min_n}..{max_n} ids, got {len(v)}")
    return v


def validate_spec(d, allowed: set, mode: str, target_id: str = "", depth: int = 0) -> dict:
    """Return a normalised copy of ``d`` or raise :class:`SpecError`.

    ``allowed`` is the set of market ids the policy was shown (plus the target if visible).
    """
    if depth > MAX_DEPTH:
        raise SpecError("spec nested too deeply")
    if not isinstance(d, dict):
        raise SpecError("spec must be a JSON object")
    fam = d.get("family")
    if fam not in FAMILIES:
        raise SpecError(f"family must be one of {sorted(FAMILIES)}, got {fam!r}")
    if fam in HISTORY_FAMILIES and mode == "masked":
        raise SpecError(f"family {fam!r} needs the target's history, which is hidden in masked mode")
    inputs_allowed = set(allowed) - {target_id}
    out: dict = {"family": fam}
    shrink = _num(d, "shrink", 0.0, 0.0, 1.0)
    if shrink:
        out["shrink"] = shrink
    if fam == "copy":
        v = d.get("input")
        if v not in inputs_allowed:
            raise SpecError(f"copy.input {v!r} not in the market list")
        out.update(input=v, complement=bool(d.get("complement", False)))
    elif fam == "linear":
        ids = _ids(d, "inputs", inputs_allowed, max_n=12)
        w = d.get("weights")
        if not isinstance(w, list) or len(w) != len(ids):
            raise SpecError("linear.weights must be a list as long as inputs")
        out.update(inputs=ids, weights=[_num({"w": x}, "w", lo=-5, hi=5) for x in w],
                   intercept=_num(d, "intercept", 0.0, -10, 10))
    elif fam == "ladder":
        ids = _ids(d, "inputs", inputs_allowed, max_n=MAX_INPUTS, min_n=1)
        dim = d.get("dimension", "auto")
        if dim not in ("auto", "date", "threshold"):
            raise SpecError("ladder.dimension must be auto|date|threshold")
        direction = d.get("direction", "auto")
        if direction not in ("auto", "increasing", "decreasing"):
            raise SpecError("ladder.direction must be auto|increasing|decreasing")
        extrap = d.get("extrapolation", "damped")
        if extrap not in ("constant", "damped", "flat"):
            raise SpecError("ladder.extrapolation must be constant|damped|flat")
        out.update(inputs=ids, dimension=dim, direction=direction, extrapolation=extrap)
        if d.get("target_key") is not None:
            out["target_key"] = d["target_key"]
    elif fam == "partition":
        ids = _ids(d, "inputs", inputs_allowed, max_n=MAX_INPUTS)
        out.update(inputs=ids, complete=bool(d.get("complete", False)),
                   residual_share=_num(d, "residual_share", 0.5, 0.0, 1.0))
    elif fam == "logic":
        atoms = d.get("atoms")
        if not isinstance(atoms, dict) or not atoms or len(atoms) > 12:
            raise SpecError("logic.atoms must map 1..12 symbols to market ids (or null for latent atoms)")
        for sym, mid in atoms.items():
            if mid is not None and mid not in inputs_allowed:
                raise SpecError(f"logic atom {sym} uses id not in the market list: {mid!r}")
        cons = d.get("constraints", []) or []
        try:
            f = Formula(str(d.get("formula", "")))
            for c in cons:
                Formula(c)
        except FormulaError as e:
            raise SpecError(f"logic formula error: {e}")
        if not f.atoms <= set(atoms):
            raise SpecError(f"logic.formula uses undeclared atoms {sorted(f.atoms - set(atoms))}")
        out.update(atoms=atoms, formula=f.text, constraints=list(cons))
    elif fam == "prior":
        out["p"] = _num(d, "p", None, 0.0005, 0.9995)
        if out["p"] is None:
            raise SpecError("prior.p is required")
    elif fam == "nochange":
        pass
    elif fam == "blend":
        out["anchor"] = validate_spec(d.get("anchor"), allowed, "masked", target_id, depth + 1)
        out["kappa"] = _num(d, "kappa", None, 0.0, 1.0)
        out["window_days"] = _num(d, "window_days", 45, 10, 365)
    elif fam == "ridge":
        ids = _ids(d, "inputs", inputs_allowed, max_n=8, min_n=0) if d.get("inputs") else []
        feats = d.get("features", ["gap"])
        if not isinstance(feats, list) or not set(feats) <= {"gap", "momentum"}:
            raise SpecError("ridge.features must be a subset of ['gap', 'momentum']")
        out.update(inputs=ids, features=feats, self_momentum=bool(d.get("self_momentum", True)),
                   window_days=_num(d, "window_days", 45, 14, 365), alpha=_num(d, "alpha", 1.0, 0.0, 1e4))
        if not ids and not out["self_momentum"]:
            raise SpecError("ridge needs inputs or self_momentum")
    elif fam == "ensemble":
        comps = d.get("components")
        if not isinstance(comps, list) or not (1 <= len(comps) <= 6):
            raise SpecError("ensemble.components must be a list of 1..6 specs")
        comps = [validate_spec(c, allowed, mode, target_id, depth + 1) for c in comps]
        w = d.get("weights") or [1.0] * len(comps)
        if len(w) != len(comps):
            raise SpecError("ensemble.weights must match components")
        w = [_num({"w": x}, "w", lo=0, hi=100) for x in w]
        if sum(w) <= 0:
            raise SpecError("ensemble weights must not all be zero")
        out.update(components=comps, weights=w)
    return out


def spec_inputs(spec: dict) -> set:
    """All market ids a (validated) spec reads."""
    f = spec["family"]
    if f == "copy":
        return {spec["input"]}
    if f in ("linear", "ladder", "partition", "ridge"):
        return set(spec.get("inputs", []))
    if f == "logic":
        return {v for v in spec["atoms"].values() if v}
    if f == "blend":
        return spec_inputs(spec["anchor"])
    if f == "ensemble":
        out = set()
        for c in spec["components"]:
            out |= spec_inputs(c)
        return out
    return set()
