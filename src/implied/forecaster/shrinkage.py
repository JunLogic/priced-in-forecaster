"""Shrinkage of the heuristic's prediction toward an anchor (heuristic v1.2, D-45).

v1.1 is :class:`~implied.forecaster.policies.HeuristicPolicy` with no shrink. v1.2 adds one shrink rule, chosen on
the train split only (``docs/build/SHRINKAGE.md``). Two forms, for a prediction q and an anchor b:

* ``logit`` (temper):  q' = sigmoid(lam * logit(q) + (1 - lam) * logit(b))
* ``linear`` (mix):    q' = (1 - w) * q + w * b

Anchors b: ``half`` (0.5), ``base_rate`` (a train base rate of target prices per stratum, stored in the config) and
``sibling_mean`` (mean as-of price of the visible same-event candidates; 0.5 when there are none).

Scopes (which tasks are touched): ``all``; ``cross_event`` (only when the heuristic copies a market from another
event); ``per_stratum`` (one parameter per task stratum, read from ``ctx.task["stratum"]``).

The logit form is expressed **inside the existing spec language**, so no prompt or spec-language change is needed:
anchor 0.5 is the generic ``shrink`` (= 1 - lam); any other anchor is an ``ensemble`` of the spec and a ``prior`` b
with weights (lam, 1 - lam), which the executor evaluates as the same logit average. The wrapped spec goes through
``validate_spec`` like any other. Everything here reads only the policy's :class:`Context` (as-of prices).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .spec import validate_spec

__all__ = ["ShrinkConfig", "SHRINK_CONFIGS", "spec_kind", "anchor_value", "param_for", "shrink_prob",
           "wrap_spec", "FORMS", "ANCHORS", "SCOPES", "KINDS"]

FORMS = ("logit", "linear")
ANCHORS = ("half", "base_rate", "sibling_mean")
SCOPES = ("all", "cross_event", "per_stratum")
KINDS = ("ladder", "partition", "copy_within", "copy_cross", "prior", "other")
STRATA = ("ladder", "siblings", "isolated", "hidden-event")
_EPS = 1e-4  # as executor / reward
_PRIOR_LO, _PRIOR_HI = 0.0005, 0.9995  # validate_spec bounds of prior.p


@dataclass(frozen=True)
class ShrinkConfig:
    """One frozen shrink rule. ``params`` maps a scope key to lam (logit form) or w (linear form):
    scope ``all`` -> key ``"all"``; ``cross_event`` -> ``"copy_cross"``; ``per_stratum`` -> each stratum name.
    ``base_rates`` maps stratum -> b for the ``base_rate`` anchor."""

    version: str
    form: str
    anchor: str
    scope: str
    params: tuple  # ((key, value), ...)
    base_rates: tuple = ()  # ((stratum, b), ...)

    def __post_init__(self):
        if self.form not in FORMS or self.anchor not in ANCHORS or self.scope not in SCOPES:
            raise ValueError(f"bad shrink config {self}")
        for _, v in self.params:
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"shrink parameter {v} outside [0, 1]")
        if self.anchor == "base_rate" and not self.base_rates:
            raise ValueError("base_rate anchor needs base_rates")


# version -> config. "v1.1" = no shrink (the registered heuristic). "v1.2" is filled in at the freeze
# (docs/build/SHRINKAGE.md) and must not be changed after it.
SHRINK_CONFIGS: dict = {
    "v1.1": None,
    # Frozen 2026-12-01 from scripts/shrinkage/cv.py on train only (eval/shrinkage/train_cv.json, 1-SE rule).
    # lam per stratum; base rate b = mean train target price per stratum (rounded to 6 decimals).
    "v1.2": ShrinkConfig(
        version="v1.2", form="logit", anchor="base_rate", scope="per_stratum",
        params=(("ladder", 0.85), ("siblings", 0.5), ("isolated", 0.15), ("hidden-event", 0.15)),
        base_rates=(("ladder", 0.254768), ("siblings", 0.249139), ("isolated", 0.163064), ("hidden-event", 0.254601)),
    ),
}


def spec_kind(spec: dict, ctx) -> str:
    """What kind of spec the heuristic produced, from what the policy can see."""
    f = spec["family"]
    if f in ("ladder", "partition", "prior"):
        return f
    if f == "copy":
        same = {c.market_id: c.same_event for c in ctx.candidates}
        return "copy_within" if same.get(spec["input"], False) else "copy_cross"
    return "other"


def param_for(cfg: ShrinkConfig, ctx, kind: str) -> Optional[float]:
    """The parameter that applies to this task, or None when the rule does not touch it."""
    p = dict(cfg.params)
    if cfg.scope == "all":
        return p.get("all")
    if cfg.scope == "cross_event":
        return p.get("copy_cross") if kind == "copy_cross" else None
    return p.get(ctx.task.get("stratum"))


def anchor_value(cfg: ShrinkConfig, ctx) -> float:
    if cfg.anchor == "half":
        return 0.5
    if cfg.anchor == "base_rate":
        return float(dict(cfg.base_rates)[ctx.task.get("stratum")])
    sib = [c.price for c in ctx.candidates if c.same_event]
    return float(sum(sib) / len(sib)) if sib else 0.5


def _lg(p):
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _sg(x):
    return 1 / (1 + np.exp(-np.clip(np.asarray(x, float), -30, 30)))


def shrink_prob(q, b, param: float, form: str):
    """Vectorised transform. logit: lam = param (1 = unchanged); linear: w = param (0 = unchanged)."""
    if form == "logit":
        out = _sg(param * _lg(q) + (1 - param) * _lg(b))
    elif form == "linear":
        out = (1 - param) * np.asarray(q, float) + param * np.asarray(b, float)
    else:
        raise ValueError(form)
    out = np.clip(out, _EPS, 1 - _EPS)
    return float(out) if np.ndim(out) == 0 else out


def wrap_spec(spec: dict, cfg: Optional[ShrinkConfig], ctx) -> dict:
    """Return the v1.2 spec for a v1.1 heuristic spec (logit form only; it is expressed in the spec language).

    lam = 1 or an untouched task returns ``spec`` unchanged. Anchor 0.5: the generic ``shrink`` (composed with any
    existing shrink). Other anchors: ``ensemble([spec, prior b], weights [lam, 1 - lam])``."""
    if cfg is None:
        return spec
    if cfg.form != "logit":
        raise ValueError("only the logit form can be written as a spec; the linear form is not expressible")
    kind = spec_kind(spec, ctx)
    lam = param_for(cfg, ctx, kind)
    if lam is None or lam >= 1.0:
        return spec
    mode, target = ctx.task["mode"], ctx.task["target_id"]
    if cfg.anchor == "half":
        s0 = spec.get("shrink", 0.0)
        out = dict(spec, shrink=1.0 - (1.0 - s0) * lam)
    else:
        b = min(max(anchor_value(cfg, ctx), _PRIOR_LO), _PRIOR_HI)
        out = {"family": "ensemble", "components": [spec, {"family": "prior", "p": b}], "weights": [lam, 1.0 - lam]}
        if lam <= 0.0:
            out = {"family": "prior", "p": b}
    return validate_spec(out, ctx.allowed_ids, mode, target)

