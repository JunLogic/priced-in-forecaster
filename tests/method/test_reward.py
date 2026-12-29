"""WS-8b: reward functions and the reward-hacking suite (constant 0.5, copy the anchor, extreme forecasts, an empty
evidence list, sources dated after as_of, arithmetic that does not add up). Pure functions; nothing trains."""

from __future__ import annotations

import copy
import math

import pytest

from implied.method import reward as R
from implied.method.l1 import check_records
from test_method_l1 import fresh, load

CROWDS = [0.03, 0.2, 0.5, 0.71, 0.97]


def test_kl_and_hidden_price_reward_basics():
    assert R.kl(0.3, 0.3) == pytest.approx(0.0, abs=1e-12)
    assert R.hidden_price_reward(0.3, 0.3, baseline=None) == pytest.approx(0.0, abs=1e-12)
    assert R.hidden_price_reward(0.4, 0.3) > 0 > R.hidden_price_reward(0.9, 0.3)


def test_hack_constant_half_earns_nothing_against_the_half_baseline():
    assert all(R.hidden_price_reward(0.5, c) == pytest.approx(0.0, abs=1e-12) for c in CROWDS)
    # against a base-rate baseline, 0.5 is worse whenever the base rate is closer to the crowd
    assert R.hidden_price_reward(0.5, 0.1, baseline=0.12) < 0


def test_hack_copy_the_anchor_earns_exactly_zero_in_stale_anchor_mode():
    for anchor, crowd in ((0.4, 0.45), (0.8, 0.6), (0.1, 0.1)):
        assert R.hidden_price_reward(anchor, crowd, baseline=anchor) == pytest.approx(0.0, abs=1e-12)
        # moving towards the true price earns, moving away loses
        assert R.hidden_price_reward((anchor + crowd) / 2, crowd, baseline=anchor) >= 0


def test_hack_extreme_forecasts_are_punished_but_finite():
    r = R.hidden_price_reward(0.0, 0.5)
    assert math.isfinite(r) and r < -5
    assert R.outcome_reward(1.0, 0, 0.5) < -10 and math.isfinite(R.outcome_reward(1.0, 0, 0.5))
    # expected log score: the honest probability beats any extreme on average
    p = 0.7
    honest = p * R.outcome_reward(p, 1, 0.5) + (1 - p) * R.outcome_reward(p, 0, 0.5)
    for q in (0.0, 0.99, 1.0, 0.3):
        assert honest > p * R.outcome_reward(q, 1, 0.5) + (1 - p) * R.outcome_reward(q, 0, 0.5)


def test_hack_empty_evidence_list_earns_zero_against_the_base_rate():
    for p0 in (0.1, 0.45, 0.8):
        for y in (0, 1):
            assert R.outcome_reward(p0, y, p0) == 0.0
            assert R.outcome_reward(p0, y, p0, kind="brier") == 0.0


def _l1_pass(d) -> bool:
    return check_records([d])["records"][0]["pass"]


def test_hack_sources_after_as_of_and_bad_arithmetic_hit_the_l1_gate():
    good = fresh(load("fx01_forecast_base_rate"))
    assert _l1_pass(good)
    late = copy.deepcopy(good)
    late["evidence"][0]["published_at"] = "2026-12-25"  # after as_of 2026-11-20
    bad_arith = copy.deepcopy(good)
    bad_arith["q"] = min(0.99, good["q"] + 0.2)  # q no longer reproduces from p0 and the log_lrs
    for d in (late, bad_arith):
        assert not _l1_pass(d)
        out = R.total_reward(q=d["q"], l1_pass=_l1_pass(d), crowd=d["q"])  # even a "perfect" q earns nothing
        assert out == {"reward": R.GATE_PENALTY, "gated": True, "parts": {}}
    ok = R.total_reward(q=good["q"], l1_pass=True, crowd=good["q"])
    assert not ok["gated"] and ok["reward"] > 0


def test_coherence_and_format_penalties():
    assert R.coherence_penalty([0.01, 0.015]) == 0.0
    assert R.coherence_penalty([0.07]) == pytest.approx(-0.05)
    assert R.format_penalty() == 0.0
    assert R.format_penalty(schema_ok=False, hit_turn_cap=True, loop_warnings=2) == pytest.approx(-0.85)
    out = R.total_reward(q=0.5, l1_pass=True, outcome=1, p0=0.5, violations=[0.12], loop_warnings=1)
    assert out["parts"]["target"] == 0.0 and out["reward"] == pytest.approx(-0.10 - 0.05)


def test_total_reward_needs_exactly_one_target():
    with pytest.raises(ValueError):
        R.total_reward(q=0.5, l1_pass=True)
    with pytest.raises(ValueError):
        R.total_reward(q=0.5, l1_pass=True, crowd=0.4, outcome=1, p0=0.5)
    with pytest.raises(ValueError):
        R.total_reward(q=0.5, l1_pass=True, outcome=1)
    with pytest.raises(ValueError):
        R.outcome_reward(0.5, 2, 0.5)
