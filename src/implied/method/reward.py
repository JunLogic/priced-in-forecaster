"""Reward functions for a future local model (WS-8b): pure, tested, and hard to game. NOTHING here trains anything.

Targets come only from markets and outcomes (never from a frontier model's output):

* ``hidden_price_reward``: -KL(crowd || q), relative to a baseline forecast (0.5, the stratum base rate, or the
  stale anchor in stale_anchor mode, so that copying the anchor earns exactly 0);
* ``outcome_reward``: log or Brier score relative to the base rate p0 (so an empty evidence list earns 0);
* ``coherence_penalty``: minus the summed size of coherence violations (probability units) above a tolerance;
* ``format_penalty``: a schema failure, a run that hit the turn cap, and loop warnings;
* ``total_reward``: the L1 gate first. A record that fails L1 (sources dated after as_of, arithmetic that does not
  reproduce q, a base rate without a tool source, ...) gets ``GATE_PENALTY`` and nothing else, whatever its q.

Probabilities are clipped to [P_CLIP, 1 - P_CLIP] (``arithmetic.clip``), so an extreme forecast is heavily but
finitely punished. ``tests/method/test_reward.py`` holds the reward-hacking suite.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

from .arithmetic import clip

__all__ = ["GATE_PENALTY", "kl", "hidden_price_reward", "outcome_reward", "coherence_penalty", "format_penalty",
           "total_reward"]

GATE_PENALTY = -1.0
COHERENCE_TOL = 0.02
COHERENCE_WEIGHT = 1.0
SCHEMA_PENALTY = 0.5
TURN_CAP_PENALTY = 0.25
LOOP_PENALTY = 0.05


def kl(p: float, q: float) -> float:
    """KL(Bernoulli(p) || Bernoulli(q)) in nats, both clipped."""
    p, q = clip(p), clip(q)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def hidden_price_reward(q: float, crowd: float, baseline: Optional[float] = 0.5) -> float:
    """-KL(crowd || q), minus the same for ``baseline`` (None: no baseline). 0 = as good as the baseline."""
    r = -kl(crowd, q)
    return r if baseline is None else r + kl(crowd, baseline)


def outcome_reward(q: float, outcome: int, p0: float, kind: str = "log") -> float:
    """Score of q on the outcome (0 or 1) minus the score of the base rate p0. 0 = no better than the base rate."""
    if outcome not in (0, 1):
        raise ValueError("outcome must be 0 or 1")
    if kind == "log":
        def s(p):
            p = clip(p)
            return math.log(p if outcome else 1 - p)
    elif kind == "brier":
        def s(p):
            return -(clip(p) - outcome) ** 2
    else:
        raise ValueError("kind is 'log' or 'brier'")
    return s(q) - s(p0)


def coherence_penalty(violations: Iterable[float], tol: float = COHERENCE_TOL, weight: float = COHERENCE_WEIGHT) -> float:
    """``violations``: sizes in probability units (e.g. P(A and B) - P(A)); only the part above ``tol`` counts."""
    return -weight * sum(max(0.0, float(v) - tol) for v in violations)


def format_penalty(schema_ok: bool = True, hit_turn_cap: bool = False, loop_warnings: int = 0) -> float:
    return -((0.0 if schema_ok else SCHEMA_PENALTY) + (TURN_CAP_PENALTY if hit_turn_cap else 0.0)
             + LOOP_PENALTY * max(0, int(loop_warnings)))


def total_reward(*, q: float, l1_pass: bool, crowd: Optional[float] = None, outcome: Optional[int] = None,
                 p0: Optional[float] = None, baseline: Optional[float] = 0.5, kind: str = "log",
                 violations: Iterable[float] = (), schema_ok: bool = True, hit_turn_cap: bool = False,
                 loop_warnings: int = 0) -> dict:
    """One record's reward. Exactly one of ``crowd`` (hidden price) and ``outcome`` (with ``p0``) is the target."""
    if (crowd is None) == (outcome is None):
        raise ValueError("give exactly one target: crowd (hidden price) or outcome (with p0)")
    if not l1_pass:
        return {"reward": GATE_PENALTY, "gated": True, "parts": {}}
    if crowd is not None:
        base = hidden_price_reward(q, crowd, baseline)
    else:
        if p0 is None:
            raise ValueError("an outcome reward needs p0")
        base = outcome_reward(q, outcome, p0, kind)
    parts = {"target": base, "coherence": coherence_penalty(violations),
             "format": format_penalty(schema_ok, hit_turn_cap, loop_warnings)}
    return {"reward": sum(parts.values()), "gated": False, "parts": parts}
