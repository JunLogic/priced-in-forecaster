"""Post-hoc G3 power and cross-event oracle helpers (scripts/posthoc/): pure functions only, no records needed."""

import importlib.util
import math
import os
import sys

import numpy as np

from implied.forecaster.reward import kl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSTHOC = os.path.join(ROOT, "scripts", "posthoc")


def _load(name):
    path = os.path.join(POSTHOC, f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"posthoc_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, POSTHOC)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(POSTHOC)
    return mod


gp = _load("g3_power")
ce = _load("cross_event_oracle")


def test_klv_matches_reward_kl():
    for y in (0.0, 0.03, 0.5, 0.97, 1.0):
        ps = [0.0, 1e-5, 0.2, 0.5, 0.9, 1.0]
        assert np.allclose(ce.klv(y, ps), [kl(y, p) for p in ps], atol=1e-12)


def test_icc_zero_for_iid_and_one_for_constant_events():
    rng = np.random.default_rng(0)
    d = rng.normal(size=4000)
    ev = [i // 4 for i in range(4000)]
    assert abs(gp.icc_anova(d, ev)) < 0.05
    d2 = np.repeat(rng.normal(size=1000), 4)
    assert gp.icc_anova(d2, ev) > 0.99


def test_analytic_halfwidth_design_effect():
    sd, n = 1.0, 400
    iid = gp.analytic_hw(sd, 0.0, [1] * n)
    assert math.isclose(iid, 1.96 / 20)
    # 100 events of 4 with ICC 1: same as 100 independent tasks
    assert math.isclose(gp.analytic_hw(sd, 1.0, [4] * 100), 1.96 / 10)


def test_mde_multiplier():
    assert math.isclose(gp.mde(1.96, 0.05), 1.959964 + 0.841621, rel_tol=1e-5)
    assert gp.mde(1.96, 0.025) > gp.mde(1.96, 0.05)


def test_oracle_selectors_are_ordered():
    y = 0.4
    p = np.array([0.9, 0.35, 0.1, 0.6, 0.05])
    order = np.array([0, 1, 2, 3, 4])
    L, arg = ce.selectors(y, p, order)
    assert L["top1_tfidf"] == kl(y, 0.9)
    assert L["oracle_copy"] == min(kl(y, x) for x in p)
    assert L["oracle_copy_pm_shrink"] <= L["oracle_copy_pm"] <= L["oracle_copy"]
    assert L["oracle_upto3"] <= min(L["oracle_copy"], L["oracle_top2"], L["oracle_top3"]) + 1e-15
    assert math.isclose(L["nearest_fixed_shrink_1.0"], kl(y, 0.5))
