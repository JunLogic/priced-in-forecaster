"""Heuristic v1.2 shrinkage (D-45): v1.1 must reproduce exactly; v1.2 is expressed in the spec language."""

import math

import numpy as np
import pytest

from implied.forecaster import Executor, HeuristicPolicy, TaskBuilder, World
from implied.forecaster.policies import _ladder_rungs
from implied.forecaster.shrinkage import (
    SHRINK_CONFIGS, ShrinkConfig, anchor_value, param_for, shrink_prob, spec_kind, wrap_spec)
from implied.forecaster.spec import validate_spec
from implied.forecaster.synthetic import make_event_universe
from implied.forecaster.tasks import build_context


@pytest.fixture(scope="module")
def world():
    return World(make_event_universe(seed=1))


@pytest.fixture(scope="module")
def tasks(world):
    return TaskBuilder(world, seed=0).build(80, modes=("masked", "forecast"), horizon_days=7, hide_event_frac=0.3)


def _v11_reference(ctx) -> dict:
    """Verbatim copy of HeuristicPolicy._structural / propose as of b1767d3 (registered v1.1, before D-45)."""
    rungs, dim = _ladder_rungs(ctx)
    if dim:
        s = {"family": "ladder", "inputs": rungs, "dimension": dim}
    else:
        same = [c for c in ctx.candidates if c.same_event]
        s = None
        if same:
            total = sum(c.price for c in same)
            if total <= 1.05:
                s = {"family": "partition", "inputs": [c.market_id for c in same], "complete": len(same) < 20,
                     "residual_share": 0.5}
        if s is None:
            if ctx.candidates:
                best = max(ctx.candidates, key=lambda c: c.similarity)
                s = {"family": "copy", "input": best.market_id}
            else:
                s = {"family": "prior", "p": 0.2}
    if ctx.task["mode"] != "masked":
        s = {"family": "nochange"} if s["family"] in ("copy", "prior") else {"family": "blend", "anchor": s, "kappa": None}
    return validate_spec(s, ctx.allowed_ids, ctx.task["mode"], ctx.task["target_id"])


def _predict(ex, spec, t):
    try:
        return ex.predict(spec, t)
    except Exception:  # noqa: BLE001 - as the scorer (nearest fallback); compared as None here
        return None


def test_default_is_v11_and_reproduces_exactly(world, tasks):
    ex = Executor(world)
    default, v11 = HeuristicPolicy(), HeuristicPolicy("v1.1")
    assert default.shrink is None and default.version == "v1.1" and default.name == "heuristic"
    for t in tasks:
        ctx = build_context(world, t, k=20)
        ref = _v11_reference(ctx)
        a, b = default.propose(ctx, 2), v11.propose(ctx, 1)
        assert a[0].spec == ref == a[1].spec == b[0].spec
        assert a[0].raw == "heuristic"
        assert _predict(ex, a[0].spec, t) == _predict(ex, ref, t)


def test_v12_matches_the_vectorised_transform(world, tasks):
    ex = Executor(world)
    cfg = SHRINK_CONFIGS["v1.2"]
    v11, v12 = HeuristicPolicy(), HeuristicPolicy("v1.2")
    assert v12.name == "heuristic-v1.2"
    seen = set()
    for t in tasks:
        ctx = build_context(world, t, k=20)
        s11, s12 = v11.propose(ctx, 1)[0].spec, v12.propose(ctx, 1)[0].spec
        if t.mode != "masked":
            assert s12 == s11  # the shrink applies to masked mode only
            continue
        assert validate_spec(s12, ctx.allowed_ids, "masked", t.target_id) == s12
        q = _predict(ex, s11, t)
        if q is None:
            continue
        lam = param_for(cfg, ctx, spec_kind(s11, ctx))
        expect = shrink_prob(q, anchor_value(cfg, ctx), lam, "logit") if lam is not None and lam < 1 else q
        assert math.isclose(ex.predict(s12, t), expect, rel_tol=1e-9, abs_tol=1e-12)
        if lam is not None and lam < 1:
            assert s12["family"] == "ensemble" and s12["components"][0] == s11
            assert s12["components"][1] == {"family": "prior", "p": dict(cfg.base_rates)[t.stratum]}
        seen.add(t.stratum)
    assert {"isolated", "hidden-event"} <= seen


def test_frozen_v12_config():
    cfg = SHRINK_CONFIGS["v1.2"]
    assert (cfg.form, cfg.anchor, cfg.scope) == ("logit", "base_rate", "per_stratum")
    assert dict(cfg.params) == {"ladder": 0.85, "siblings": 0.5, "isolated": 0.15, "hidden-event": 0.15}
    assert dict(cfg.base_rates) == {"ladder": 0.254768, "siblings": 0.249139, "isolated": 0.163064,
                                    "hidden-event": 0.254601}


def test_shrink_prob_forms():
    q = np.array([0.001, 0.2, 0.5, 0.9])
    assert np.allclose(shrink_prob(q, 0.3, 1.0, "logit"), np.clip(q, 1e-4, 1 - 1e-4))
    assert np.allclose(shrink_prob(q, 0.3, 0.0, "logit"), 0.3)
    assert np.allclose(shrink_prob(q, 0.3, 0.0, "linear"), q)
    assert np.allclose(shrink_prob(q, 0.3, 1.0, "linear"), 0.3)
    mid = shrink_prob(0.9, 0.5, 0.5, "logit")
    assert math.isclose(mid, 1 / (1 + math.exp(-0.5 * math.log(9))))
    assert math.isclose(shrink_prob(0.9, 0.5, 0.25, "linear"), 0.8)
    with pytest.raises(ValueError):
        shrink_prob(0.5, 0.5, 0.5, "cubic")


def test_config_validation_and_unknown_version():
    with pytest.raises(ValueError):
        ShrinkConfig("x", "logit", "half", "all", (("all", 1.5),))
    with pytest.raises(ValueError):
        ShrinkConfig("x", "logit", "base_rate", "all", (("all", 0.5),))
    with pytest.raises(ValueError):
        ShrinkConfig("x", "probit", "half", "all", (("all", 0.5),))
    with pytest.raises(ValueError):
        HeuristicPolicy("v9")


def test_wrap_spec_half_anchor_and_scopes(world, tasks):
    t = next(t for t in tasks if t.mode == "masked" and t.stratum in ("isolated", "hidden-event"))
    ctx = build_context(world, t, k=20)
    spec = HeuristicPolicy().propose(ctx, 1)[0].spec
    assert spec["family"] == "copy" and spec_kind(spec, ctx) == "copy_cross"
    half = ShrinkConfig("t", "logit", "half", "cross_event", (("copy_cross", 0.6),))
    w = wrap_spec(spec, half, ctx)
    assert w == dict(spec, shrink=pytest.approx(0.4))
    w2 = wrap_spec(dict(spec, shrink=0.5), half, ctx)
    assert w2["shrink"] == pytest.approx(1 - 0.5 * 0.6)  # composes with an existing shrink
    allscope = ShrinkConfig("t", "logit", "half", "all", (("all", 1.0),))
    assert wrap_spec(spec, allscope, ctx) == spec  # lam = 1 leaves the spec unchanged
    zero = ShrinkConfig("t", "logit", "sibling_mean", "all", (("all", 0.0),))
    assert wrap_spec(spec, zero, ctx) == {"family": "prior", "p": 0.5}  # no visible siblings -> 0.5
    lin = ShrinkConfig("t", "linear", "half", "all", (("all", 0.5),))
    with pytest.raises(ValueError):
        wrap_spec(spec, lin, ctx)
    assert wrap_spec(spec, None, ctx) == spec
