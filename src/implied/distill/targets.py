"""Training targets: the text answer and the soft label.

* text: the probability as a fixed-format string with two decimals, "0.37", clipped to [0.01, 0.99] (the range of the
  frozen system prompt). The loss is the answer-token loss only.
* soft: the Bernoulli(target_p) distribution, clipped to [SOFT_EPS, 1 - SOFT_EPS]; the loss is the cross-entropy to the
  model's probability (``implied.distill.losses``).
"""

from __future__ import annotations

import re
from typing import Optional

__all__ = ["P_MIN", "P_MAX", "SOFT_EPS", "ANSWER_RE", "answer_text", "parse_answer", "soft_target", "logit", "sigmoid"]

import math

P_MIN, P_MAX = 0.01, 0.99
SOFT_EPS = 1e-3
ANSWER_RE = re.compile(r"^\s*(\.\d{1,3}|0(?:\.\d{1,3})?|1(?:\.0{1,3})?)\s*$")


def answer_text(p: float) -> str:
    """"0.37": always two decimals, never outside [0.01, 0.99]."""
    return f"{min(max(float(p), P_MIN), P_MAX):.2f}"


def parse_answer(text: str) -> Optional[float]:
    """The probability in a model's answer, or None when it does not follow the fixed format. Values outside
    [0.01, 0.99] are clipped (the frozen system prompt asks for that range)."""
    m = ANSWER_RE.match(text or "")
    return None if m is None else min(max(float(m.group(1)), P_MIN), P_MAX)


def soft_target(p: float) -> float:
    return min(max(float(p), SOFT_EPS), 1.0 - SOFT_EPS)


def logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(float(x), 30.0), -30.0)))
