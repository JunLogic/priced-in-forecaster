import numpy as np
import pytest

from implied.inference import Dependence, Driver, StructuralModel, copula_joint, structural_estimate
from implied.logic import PricedEvent, WorldSpace

sig = lambda x: 1 / (1 + np.exp(-x))


def analytic(p1, p2, b0, b1, b2):
    return sum((p1 if a else 1 - p1) * (p2 if b else 1 - p2) * sig(b0 + b1 * a + b2 * b) for a in (0, 1) for b in (0, 1))


def test_central_matches_law_of_total_probability():
    space = WorldSpace(["D1", "D2", "T"])
    ev = [PricedEvent.point("D1", 0.2), PricedEvent.point("D2", 0.6)]
    m = StructuralModel("T", baseline=-1.0, drivers=[Driver("D1", 2.0), Driver("D2", -1.0)])
    r = structural_estimate(space, ev, m, n_samples=60)
    assert r.central == pytest.approx(analytic(0.2, 0.6, -1.0, 2.0, -1.0), abs=1e-4)
    # no uncertainty anywhere -> degenerate distribution
    assert np.ptp(r.samples) < 1e-4


def test_uncertainty_split_and_sensitivity_signs():
    space = WorldSpace(["D1", "D2", "T"])
    ev = [PricedEvent("D1", 0.15, 0.25, name="D1"), PricedEvent("D2", 0.5, 0.7, name="D2")]
    m = StructuralModel("T", -1.0, 0.5, [Driver("D1", 2.0, 0.5), Driver("D2", -1.0, 0.3)])
    r = structural_estimate(space, ev, m, n_samples=200)
    assert r.quantiles[0.05] < r.central < r.quantiles[0.95]
    assert r.variance_share["parameters"] > r.variance_share["market"]
    assert r.sensitivities["D1"] > 0 > r.sensitivities["D2"]
    assert r.bounds.lower == 0.0 and r.bounds.upper == 1.0


def test_positive_dependence_changes_joint():
    assert copula_joint(0.2, 0.3, 0.0) == pytest.approx(0.06)
    assert copula_joint(0.2, 0.3, 0.7) > 0.06 > copula_joint(0.2, 0.3, -0.7)


def test_logical_constraint_caps_estimate_and_override_moves_it():
    space = WorldSpace(["T", "B", "S"], ["T -> ~B"])
    ev = [PricedEvent.point("B", 0.3), PricedEvent.point("S", 0.5)]
    m = StructuralModel("T", 3.0, 0.0, [Driver("S", 1.0)])
    r = structural_estimate(space, ev, m, n_samples=30)
    assert r.central <= 0.7 + 1e-6 and r.bounds.upper == pytest.approx(0.7)
    r2 = structural_estimate(space, ev, m, n_samples=30, overrides={"B": 0.6})
    assert r2.central < r.central and r2.bounds.upper == pytest.approx(0.4)
    assert any("override" in n for n in r2.notes)


def test_expectation_kind():
    space = WorldSpace(["D"])
    ev = [PricedEvent.point("D", 0.25)]
    m = StructuralModel("Y", baseline=10.0, drivers=[Driver("D", 4.0)], kind="expectation")
    r = structural_estimate(space, ev, m, n_samples=20)
    assert r.central == pytest.approx(11.0, abs=1e-3)
    assert r.bounds is None


def test_missing_symbol_raises():
    space = WorldSpace(["D"])
    with pytest.raises(ValueError):
        structural_estimate(space, [], StructuralModel("T", 0.0, drivers=[Driver("D", 1.0)]), n_samples=5)
