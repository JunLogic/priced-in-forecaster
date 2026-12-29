"""The arithmetic rule (arithmetic.py): logit/expit, decomposition formulas, H1, recompute."""

import json
import math
from pathlib import Path

import pytest

from implied.method.arithmetic import (ARITH_TOL, FORMULAS, P_CLIP, MethodArithmeticError, apply_h1,
                                       calibrate, clip, combine, expit, forecast_arithmetic, logit,
                                       recompute, safe_eval)
from implied.method.schema import record_from_dict

FIX = Path(__file__).resolve().parent / "fixtures"
EXPECTED = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))


def load(name):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


def test_clip_logit_expit():
    assert clip(0.0) == P_CLIP and clip(1.0) == 1 - P_CLIP and clip(0.3) == 0.3
    assert math.isfinite(logit(0.0)) and math.isfinite(logit(1.0))
    assert logit(0.0) == pytest.approx(math.log(P_CLIP / (1 - P_CLIP)))
    assert logit(0.5) == 0.0
    for p in (1e-5, 0.01, 0.2, 0.5, 0.77, 0.999):
        assert expit(logit(p)) == pytest.approx(p, abs=1e-12)
    assert expit(800) == 1.0 and expit(-800) == 0.0  # no overflow


def test_worked_examples_of_the_skill():
    a = forecast_arithmetic(0.20, [0.70, -0.30])
    assert a["logit_prior"] == pytest.approx(-1.386294, abs=1e-6)
    assert a["sum_log_lr"] == pytest.approx(0.40, abs=1e-12)
    assert a["logit_q_raw"] == pytest.approx(-0.986294, abs=1e-6)
    assert a["q_raw"] == pytest.approx(0.271645, abs=1e-6) and a["q"] == a["q_raw"]
    b = forecast_arithmetic(combine("product", {"s1": 0.6, "s2": 0.5}), [0.9, 0.4])
    assert b["prior"] == pytest.approx(0.30, abs=1e-12)
    assert b["logit_prior"] == pytest.approx(-0.847298, abs=1e-6)
    assert b["q_raw"] == pytest.approx(0.611281, abs=1e-6)
    assert combine("noisy_or", {"s1": 0.10, "s2": 0.15}) == pytest.approx(0.235, abs=1e-12)


def test_no_evidence_means_q_raw_is_prior_and_extremes_are_clipped():
    assert forecast_arithmetic(0.37, [])["q_raw"] == pytest.approx(0.37, abs=1e-12)
    hi = forecast_arithmetic(0.999, [30.0])
    lo = forecast_arithmetic(0.001, [-30.0])
    assert hi["q_raw"] == 1 - P_CLIP and lo["q_raw"] == P_CLIP


def test_combine_formulas():
    subs = {"s1": 0.5, "s2": 0.4, "s3": 0.1}
    assert combine("product", subs) == pytest.approx(0.02)
    assert combine("noisy_or", subs) == pytest.approx(1 - 0.5 * 0.6 * 0.9)
    assert combine("sum_exclusive", subs) == pytest.approx(1.0)
    assert combine("custom_expression", subs, "s1 * (s2 + s3 - s2 * s3)") == pytest.approx(0.5 * 0.46)
    assert set(FORMULAS) == {"product", "noisy_or", "sum_exclusive", "custom_expression"}


@pytest.mark.parametrize("formula,subs,expr", [
    ("sum_exclusive", {"s1": 0.7, "s2": 0.4}, None),
    ("custom_expression", {"s1": 0.7}, "s1 + 0.5"),
    ("custom_expression", {"s1": 0.7}, "s1 - 1"),
    ("custom_expression", {"s1": 0.7}, None),
    ("geometric_mean", {"s1": 0.7}, None),
    ("product", {}, None),
    ("product", {"s1": 1.2}, None),
])
def test_combine_rejects(formula, subs, expr):
    with pytest.raises(MethodArithmeticError):
        combine(formula, subs, expr)


def test_safe_eval_accepts_the_allowed_grammar():
    names = {"s1": 0.5, "s2": 0.2}
    assert safe_eval("min(s1, s2) + max(0.1, s2) / 2 - -0.0", names) == pytest.approx(0.3)
    assert safe_eval("+s1 * (1 - s2)", names) == pytest.approx(0.4)
    assert safe_eval("3", {}) == 3.0


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')", "s1.real", "s1 ** 2", "s1 if s1 else s2", "[s1][0]",
    "abs(s1)", "min(s1, key=s2)", "min()", "'a'", "True", "s9", "s1 / 0", "s1 > s2", "lambda: 1",
    "s1 +", "x" * 600, "s1 % 2", "(s1, s2)",
])
def test_safe_eval_rejects(expr):
    with pytest.raises(MethodArithmeticError):
        safe_eval(expr, {"s1": 0.5, "s2": 0.2})


def test_h1():
    assert apply_h1(0.3, {"a": 0.0, "b": 1.0, "w": 0.0, "base_rate": 0.5}) == pytest.approx(0.3)
    assert apply_h1(0.3, {"a": 0.0, "b": 1.0, "w": 1.0, "base_rate": 0.42}) == pytest.approx(0.42)
    p = {"a": 0.05, "b": 0.9, "w": 0.1, "base_rate": 0.35}
    want = 0.9 * expit(0.05 + 0.9 * logit(0.2)) + 0.1 * 0.35
    assert apply_h1(0.2, p) == pytest.approx(want, abs=1e-12)
    assert calibrate(0.2, "identity", {"a": 9}) == 0.2
    for badp in ({"a": 0, "b": 1, "w": 0}, {"a": 0, "b": 1, "w": 1.5, "base_rate": 0.3},
                 {"a": 0, "b": 1, "w": 0.1, "base_rate": 0.0}, {"a": "x", "b": 1, "w": 0, "base_rate": 0.3},
                 {"a": float("nan"), "b": 1, "w": 0, "base_rate": 0.3}):
        with pytest.raises(MethodArithmeticError):
            apply_h1(0.2, badp)
    with pytest.raises(MethodArithmeticError):
        calibrate(0.2, "isotonic")


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_recompute_matches_expected_json(name):
    """expected.json pins the arithmetic; the HTML demo's JS mirror must agree with it."""
    d = load(name)
    r = recompute(d)
    assert recompute(record_from_dict(d)) == r  # dict and ForecastRecord give the same result
    for k in ("prior", "logit_prior", "sum_log_lr", "logit_q_raw", "q_raw", "q"):
        assert r[k] == pytest.approx(EXPECTED[name][k], abs=1e-12)


@pytest.mark.parametrize("name", [n for n in sorted(EXPECTED) if n.startswith("fx")])
def test_good_fixtures_record_their_own_intermediates(name):
    d, r = load(name), recompute(load(name))
    for k in ("prior", "logit_prior", "sum_log_lr", "logit_q_raw", "q_raw"):
        assert abs(d["updates"][k] - r[k]) <= ARITH_TOL
    assert abs(d["q"] - r["q"]) <= ARITH_TOL


def test_disabled_evidence_is_not_summed():
    d = load("fx03_large_update_disabled")
    r = recompute(d)
    assert r["enabled_ids"] == ["e1", "e2", "e4"] and r["n_enabled"] == 3
    assert r["sum_log_lr"] == pytest.approx(0.8 + 0.6 - 0.2)
    d["evidence"][2]["enabled"] = True
    assert recompute(d)["sum_log_lr"] == pytest.approx(0.8 + 0.6 + 1.5 - 0.2)


def test_prior_source_switches_prior():
    d = load("fx06_custom_expression")   # decomposition present, prior from base rate
    assert recompute(d)["prior"] == 0.45
    assert recompute(d)["combined_p"] == pytest.approx(0.8 * (0.3 + 0.4 - 0.12))
    d["updates"]["prior_source"] = "decomposition"
    assert recompute(d)["prior"] == pytest.approx(0.464)
    d["decomposition"] = None
    with pytest.raises(MethodArithmeticError):
        recompute(d)
