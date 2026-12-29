import numpy as np
import pytest

from implied.logic import (
    PricedEvent, WorldSpace, check_coherence, coherent_mids, exact_decomposition, i_projection,
    maxent_estimate, probability_bounds,
)


def test_frechet_bounds_random():
    rng = np.random.default_rng(0)
    space = WorldSpace(["A", "B"])
    for _ in range(25):
        pa, pb = rng.uniform(0.01, 0.99, size=2)
        ev = [PricedEvent.point("A", pa), PricedEvent.point("B", pb)]
        b = probability_bounds(space, ev, "A & B")
        assert b.lower == pytest.approx(max(0, pa + pb - 1), abs=1e-7)
        assert b.upper == pytest.approx(min(pa, pb), abs=1e-7)
        o = probability_bounds(space, ev, "A | B")
        assert o.lower == pytest.approx(max(pa, pb), abs=1e-7)
        assert o.upper == pytest.approx(min(1, pa + pb), abs=1e-7)


def test_exact_decomposition_wilson():
    space = WorldSpace(["W", "P"], ["P -> W"])
    ev = [PricedEvent("W", 0.38, 0.40, name="W"), PricedEvent("P", 0.34, 0.36, name="P")]
    dec = exact_decomposition(space, ev, "W & ~P")
    assert dec is not None
    assert dec.weights == {"W": 1.0, "P": -1.0} and dec.intercept == 0.0
    assert dec.value({"W": 0.39, "P": 0.35}) == pytest.approx(0.04)
    b = probability_bounds(space, ev, "W & ~P")
    assert (b.lower, b.upper) == pytest.approx((0.02, 0.06), abs=1e-8)
    assert dec.interval(ev) == pytest.approx((0.02, 0.06))


def test_point_inputs_identify_exactly():
    space = WorldSpace(["W", "P"], ["P -> W"])
    ev = [PricedEvent.point("W", 0.4), PricedEvent.point("P", 0.3)]
    assert probability_bounds(space, ev, "W & ~P").identified


def test_not_identified_has_no_recipe():
    space = WorldSpace(["A", "B"])
    ev = [PricedEvent.point("A", 0.5), PricedEvent.point("B", 0.5)]
    assert exact_decomposition(space, ev, "A & B") is None
    assert exact_decomposition(space, ev, "~A") is not None
    d = exact_decomposition(space, ev, "~A")
    assert d.intercept == pytest.approx(1.0) and d.weights == {"A": -1.0}


def test_partition_coherence_and_repair():
    space = WorldSpace(["X", "Y", "Z"], ["exactly_one(X, Y, Z)"])
    ev = [PricedEvent.point("X", 0.5), PricedEvent.point("Y", 0.4), PricedEvent.point("Z", 0.3)]
    c = check_coherence(space, ev)
    assert not c.coherent and c.violation == pytest.approx(0.2)
    mids = coherent_mids(space, ev)
    assert mids.sum() == pytest.approx(1.0)
    b = probability_bounds(space, ev, "X | Y")
    assert b.lower == pytest.approx(0.7) and b.upper == pytest.approx(0.9)
    assert not b.coherent


def test_bounds_are_superreplication_consistent():
    """Upper bound must not exceed the obvious super-hedge P(A) for target A & B."""
    space = WorldSpace(["A", "B"], ["A -> B"])
    ev = [PricedEvent("A", 0.2, 0.25, name="A"), PricedEvent("B", 0.5, 0.6, name="B")]
    b = probability_bounds(space, ev, "A & B")
    assert b.upper == pytest.approx(0.25) and b.lower == pytest.approx(0.2)


def test_maxent_independence_and_constraints():
    space = WorldSpace(["A", "B"])
    ev = [PricedEvent.point("A", 0.6), PricedEvent.point("B", 0.7)]
    v, proj = maxent_estimate(space, ev, "A & B")
    assert v == pytest.approx(0.42, abs=1e-5)
    assert proj.max_residual < 1e-5


def test_maxent_within_bounds_with_logic():
    space = WorldSpace(["W", "P", "R"], ["P -> W", "R -> ~P"])
    ev = [PricedEvent("W", 0.38, 0.4, name="W"), PricedEvent("P", 0.34, 0.36, name="P")]
    v, _ = maxent_estimate(space, ev, "R & W")
    b = probability_bounds(space, ev, "R & W")
    assert b.lower - 1e-6 <= v <= b.upper + 1e-6


def test_i_projection_keeps_prior_when_unconstrained():
    space = WorldSpace(["A", "B"])
    prior = np.array([0.1, 0.2, 0.3, 0.4])
    proj = i_projection(space, np.zeros((0, 4)), np.zeros(0), prior=prior)
    assert np.allclose(proj.p, prior / prior.sum())


def test_maxent_boundary_case_is_stable():
    space = WorldSpace(["A", "B"], ["A -> B"])
    v, proj = maxent_estimate(space, [PricedEvent.point("A", 0.3), PricedEvent.point("B", 0.3)], "B & ~A")
    assert v < 1e-4 and proj.max_residual < 1e-4
