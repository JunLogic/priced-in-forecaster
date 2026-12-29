"""The arithmetic rule of the method (DESIGN_method_v0.md step 5), fixed here and nowhere else.

The rule (changing ANY of it bumps METHOD_VERSION)::

    prior        = base_rate.p0                 if updates.prior_source == "base_rate"
                 = decomposition.combined_p     if updates.prior_source == "decomposition"
    logit_prior  = logit(clip(prior))           logit(p) = ln(p / (1 - p))
    sum_log_lr   = sum of evidence[i].log_lr over items with enabled == True, in list order
    logit_q_raw  = logit_prior + sum_log_lr
    q_raw        = clip(expit(logit_q_raw))     expit(x) = 1 / (1 + exp(-x))
    q            = q_raw                                        (calibration.method "identity")
                 = clip((1 - w) * expit(a + b * logit(q_raw)) + w * base_rate)   ("H1")
    clip(p)      = min(max(p, P_CLIP), 1 - P_CLIP),  P_CLIP = 1e-6 (the one shared constant)

Decomposition formulas (the fixed set ``FORMULAS``), over sub-question probabilities p_i:

* ``product``            P = p_1 * p_2 * ...            (chain rule; give each p conditional)
* ``noisy_or``           P = 1 - (1 - p_1)(1 - p_2)...  (independent routes, any one suffices)
* ``sum_exclusive``      P = p_1 + p_2 + ...            (mutually exclusive routes; must be <= 1)
* ``custom_expression``  an expression over the sub-question ids using only numbers, + - * /,
  unary minus, parentheses, min() and max(); parsed with ``ast`` and walked node by node (never
  ``eval``); the result must lie in [0, 1].

The L1 checker reproduces every recorded intermediate to ``ARITH_TOL`` = 1e-6.

A record in parts (method-v0.6, ``updates.prior_source`` = "parts") applies the rule inside each part and then multiplies or adds the
parts: ``parts_arithmetic``. Records of earlier versions never take that path.

``forecast_arithmetic`` is the pure, plain-number core (floats in, dict out) that the HTML demo
mirrors in JavaScript; ``recompute`` pulls the inputs out of a record (a ForecastRecord or its
dict) and calls it. Sums are plain left-to-right float additions so a JS mirror agrees exactly.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Iterable, Mapping, Optional

P_CLIP = 1e-6
ARITH_TOL = 1e-6
FORMULAS = ("product", "noisy_or", "sum_exclusive", "custom_expression")
H1_PARAMS = ("a", "b", "w", "base_rate")
MAX_EXPRESSION_CHARS = 500
MAX_EXPRESSION_NODES = 200


class MethodArithmeticError(ValueError):
    """An input the arithmetic rule cannot evaluate (bad formula, expression, H1 params...)."""


def clip(p: float) -> float:
    return min(max(float(p), P_CLIP), 1.0 - P_CLIP)


def logit(p: float) -> float:
    """ln(p / (1 - p)) of the CLIPPED probability (finite for every p in [0, 1])."""
    c = clip(p)
    return math.log(c) - math.log1p(-c)


def expit(x: float) -> float:
    """1 / (1 + exp(-x)), numerically stable for large |x| (not clipped)."""
    x = float(x)
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


# --------------------------------------------------------------------------- decomposition

_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
           ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
_FUNCS = {"min": min, "max": max}


def safe_eval(expression: str, names: Mapping[str, float]) -> float:
    """Evaluate a custom decomposition expression without ``eval`` (see ``_safe_eval``). Whatever goes wrong inside
    (a 400-digit literal, too deep nesting, ...) is a ``MethodArithmeticError``."""
    try:
        return _safe_eval(expression, names)
    except MethodArithmeticError:
        raise
    except (ArithmeticError, ValueError, TypeError, RecursionError, MemoryError) as e:
        raise MethodArithmeticError(f"expression cannot be evaluated: {type(e).__name__}: {str(e)[:120]}") from None


def _safe_eval(expression: str, names: Mapping[str, float]) -> float:
    """Evaluate a custom decomposition expression without ``eval``.

    Allowed: int/float literals, the given names, + - * /, unary + and -, parentheses, min(...)
    and max(...) with positional arguments. Anything else (attributes, subscripts, other calls,
    comparisons, ``**``, strings, lambdas...) raises MethodArithmeticError.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise MethodArithmeticError("custom_expression needs a non-empty expression")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise MethodArithmeticError(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise MethodArithmeticError(f"expression does not parse: {e.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_EXPRESSION_NODES:
        raise MethodArithmeticError(f"expression has more than {MAX_EXPRESSION_NODES} nodes")

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise MethodArithmeticError(f"literal {node.value!r} is not a number")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise MethodArithmeticError(f"unknown name {node.id!r} (use sub-question ids)")
            return float(names[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise MethodArithmeticError("division by zero in expression")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords and node.args):
            return float(_FUNCS[node.func.id](*[ev(a) for a in node.args]))
        raise MethodArithmeticError(f"disallowed syntax in expression: {type(node).__name__}")

    value = ev(tree)
    if not math.isfinite(value):
        raise MethodArithmeticError("expression is not finite")
    return value


def combine(formula: str, sub_ps: Mapping[str, float], expression: Optional[str] = None) -> float:
    """The combined probability of a decomposition. ``sub_ps`` maps sub-question id -> p,
    in the record's order (dicts keep insertion order)."""
    ps = [float(p) for p in sub_ps.values()]
    if not ps:
        raise MethodArithmeticError("decomposition has no sub-questions")
    if any(not (0.0 <= p <= 1.0) for p in ps):
        raise MethodArithmeticError("sub-question probabilities must be in [0, 1]")
    if formula == "product":
        out = 1.0
        for p in ps:
            out *= p
    elif formula == "noisy_or":
        none = 1.0
        for p in ps:
            none *= (1.0 - p)
        out = 1.0 - none
    elif formula == "sum_exclusive":
        out = 0.0
        for p in ps:
            out += p
        if out > 1.0 + ARITH_TOL:
            raise MethodArithmeticError(f"sum_exclusive sums to {out:.6f} > 1")
    elif formula == "custom_expression":
        out = safe_eval(expression or "", sub_ps)
    else:
        raise MethodArithmeticError(f"unknown formula {formula!r}; allowed: {', '.join(FORMULAS)}")
    if not (-ARITH_TOL <= out <= 1.0 + ARITH_TOL):
        raise MethodArithmeticError(f"combined probability {out:.6f} is outside [0, 1]")
    return min(max(out, 0.0), 1.0)


# --------------------------------------------------------------------------- calibration

def apply_h1(q_raw: float, params: Mapping[str, Any]) -> float:
    """H1 = Platt scaling then shrinkage to a base rate (DESIGN signal 5).

    q = clip((1 - w) * expit(a + b * logit(q_raw)) + w * base_rate). M4's h1.py fits a, b, w and
    base_rate on earlier dates only; changing this functional form bumps METHOD_VERSION.
    """
    missing = [k for k in H1_PARAMS if k not in params]
    if missing:
        raise MethodArithmeticError(f"H1 params missing {missing}")
    try:
        a, b, w, base = (float(params[k]) for k in H1_PARAMS)
    except (TypeError, ValueError):
        raise MethodArithmeticError("H1 params must be numbers") from None
    if not all(math.isfinite(v) for v in (a, b, w, base)):
        raise MethodArithmeticError("H1 params must be finite")
    if not (0.0 <= w <= 1.0):
        raise MethodArithmeticError(f"H1 shrink weight w={w} is outside [0, 1]")
    if not (0.0 < base < 1.0):
        raise MethodArithmeticError(f"H1 base_rate={base} is outside (0, 1)")
    return clip((1.0 - w) * expit(a + b * logit(q_raw)) + w * base)


def calibrate(q_raw: float, method: str, params: Optional[Mapping[str, Any]] = None) -> float:
    if method == "identity":
        return float(q_raw)
    if method == "H1":
        return apply_h1(q_raw, params or {})
    raise MethodArithmeticError(f"unknown calibration method {method!r}")


# --------------------------------------------------------------------------- the core

def forecast_arithmetic(prior: float, log_lrs: Iterable[float], calibration_method: str = "identity",
                        calibration_params: Optional[Mapping[str, Any]] = None) -> dict:
    """Pure core of step 5 + 6 on plain numbers (``log_lrs`` = the ENABLED items, in order).

    Returns {"prior", "logit_prior", "sum_log_lr", "logit_q_raw", "q_raw", "q"}. The HTML demo
    mirrors this function; tests/method/fixtures/expected.json pins its outputs.
    """
    lp = logit(prior)
    s = 0.0
    for v in log_lrs:
        s += float(v)
    lq = lp + s
    q_raw = clip(expit(lq))
    return {"prior": float(prior), "logit_prior": lp, "sum_log_lr": s, "logit_q_raw": lq,
            "q_raw": q_raw, "q": calibrate(q_raw, calibration_method, calibration_params)}


def share_rate(formula: str, rate: float, n: Optional[int]) -> float:
    """What one of ``n`` parts gets of a rate that describes WHOLE questions: with nothing else known, the parts give the rate back. Without
    this, a chain would become less likely with every link one thinks of."""
    if not n or n == 1:
        return float(rate)
    return float(rate) / n if formula == "sum_exclusive" else float(rate) ** (1.0 / n)


def parts_arithmetic(formula: str, parts: Iterable[Mapping[str, Any]]) -> dict:
    """method-v0.6. ``parts``: [{"id", "start" (a probability), "log_lrs" (its enabled items, in order)}]. Inside a part the
    log-odds add (``forecast_arithmetic``); the parts multiply ("product", a chain) or add ("sum_exclusive", routes).

    Returns the ``forecast_arithmetic`` keys plus "parts": {id: {"start", "sum_log_lr", "p"}}. ``prior`` combines the starts (a sum
    of starts above 1 counts as 1) and ``sum_log_lr`` is the whole move in log-odds, so logit_q_raw = logit_prior + sum_log_lr
    holds here too. A sum of the finished parts above 1 is refused."""
    parts = list(parts)
    if formula not in ("product", "sum_exclusive"):
        raise MethodArithmeticError(f"parts cannot be combined by {formula!r}")
    done = {p["id"]: forecast_arithmetic(p["start"], p["log_lrs"]) for p in parts}
    if len(done) != len(parts):
        raise MethodArithmeticError("duplicate part ids")
    starts = {k: v["prior"] for k, v in done.items()}
    prior = combine("product", starts) if formula == "product" else min(1.0, sum(starts.values()))
    raw = combine(formula, {k: v["q"] for k, v in done.items()})
    q = clip(raw)
    return {"prior": prior, "logit_prior": logit(prior), "sum_log_lr": logit(q) - logit(prior), "logit_q_raw": logit(q),
            "q_raw": q, "q": q, "combined_p": raw,
            "parts": {k: {"start": v["prior"], "sum_log_lr": v["sum_log_lr"], "p": v["q"]} for k, v in done.items()}}


def _parts_of(r: Mapping[str, Any]) -> dict:
    d = r.get("decomposition") or {}
    subs = d.get("sub_questions") or []
    ids = {s["id"] for s in subs}
    enabled = [e for e in (r.get("evidence") or []) if e.get("enabled", True)]
    lost = [e.get("id") for e in enabled if e.get("part") not in ids]
    if lost:
        raise MethodArithmeticError(f"evidence without a known part: {lost}")
    out = parts_arithmetic(d.get("formula"), [{"id": s["id"], "start": s["start"]["p"],
                                               "log_lrs": [e["log_lr"] for e in enabled if e.get("part") == s["id"]]} for s in subs])
    out.update(prior_source="parts", n_enabled=len(enabled), enabled_ids=[e.get("id") for e in enabled])
    return out


def _as_dict(record: Any) -> dict:
    if hasattr(record, "model_dump"):
        return record.model_dump(mode="json")
    if isinstance(record, Mapping):
        return dict(record)
    raise TypeError("record must be a ForecastRecord or a dict")


def recompute(record: Any) -> dict:
    """Recompute every intermediate of a record from its INPUTS (p0, sub-question p's, enabled
    log_lr's, calibration method/params). Raises MethodArithmeticError when an input cannot be
    evaluated. Returns the ``forecast_arithmetic`` dict plus "prior_source", "combined_p"
    (None without a decomposition), "n_enabled" and "enabled_ids"."""
    r = _as_dict(record)
    updates = r.get("updates") or {}
    prior_source = updates.get("prior_source", "base_rate")
    if prior_source == "parts":
        return _parts_of(r)
    decomp = r.get("decomposition")
    combined = None
    if decomp:
        subs = {s["id"]: s["p"] for s in decomp.get("sub_questions") or []}
        combined = combine(decomp.get("formula"), subs, decomp.get("expression"))
    if prior_source == "base_rate":
        prior = float((r.get("base_rate") or {})["p0"])
    elif prior_source == "decomposition":
        if combined is None:
            raise MethodArithmeticError("prior_source is 'decomposition' but there is no decomposition")
        prior = combined
    else:
        raise MethodArithmeticError(f"unknown prior_source {prior_source!r}")
    enabled = [e for e in (r.get("evidence") or []) if e.get("enabled", True)]
    cal = r.get("calibration") or {}
    out = forecast_arithmetic(prior, [e["log_lr"] for e in enabled],
                              cal.get("method", "identity"), cal.get("params") or {})
    out.update(prior_source=prior_source, combined_p=combined, n_enabled=len(enabled),
               enabled_ids=[e.get("id") for e in enabled])
    return out
