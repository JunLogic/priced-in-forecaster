"""Direction of a logical bound between two markets, from contract text only (EXPLORATORY, prompt v4).

The D-50 labellers say only that a candidate is a BOUND on the target, not which side. This module
derives the side in code and returns None whenever the structure does not settle it:

* same question, other deadline, cumulative ("by <date>" or "hit") target: a later candidate deadline
  caps the target (p <= x); an earlier one floors it (p >= x);
* common underlying, direction and unit, different threshold: for above / hit-high a higher candidate
  threshold floors the target and a lower one caps it, reversed for below / hit-low; when deadlines
  differ the candidate must also be at least as hard (floor) or as easy (cap) on the time axis, which
  only cumulative markets allow;
* mutually exclusive outcome of the same event (v4 SIBLING): p <= 1 - x.

Prices come from the caller, read through ``world.View`` at the as-of date.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from implied.context.v4 import (
    OTHER_LEVEL_OTHER_DEADLINE, SAME_DEADLINE_OTHER_LEVEL, SAME_Q_OTHER_DEADLINE, SIBLING, Contract, Deadline,
    market_shape, relation_type,
)
from implied.priors.conditional_base_rate import market_type

CUMULATIVE_TYPES = ("BY_DATE", "HIT")


@dataclass(frozen=True)
class Bound:
    market_id: str
    title: str
    side: Literal["upper", "lower"]
    value: float              # the bound on the target's probability
    price: float              # the candidate's as-of price
    reason: str


def _cumulative(contract: Contract) -> bool:
    return market_type(contract.title, contract.rules) in CUMULATIVE_TYPES


def bound_side(target: Contract, t_deadline: Deadline, clue: Contract, c_deadline: Deadline) -> tuple[str, str] | None:
    """Return (side, kind) where side is 'upper' or 'lower' and kind is 'p' or '1-p', or None."""
    relation = relation_type(target, t_deadline, clue, c_deadline)
    if relation == SIBLING:
        return "upper", "1-p"
    dates = t_deadline.date is not None and c_deadline.date is not None
    if relation == SAME_Q_OTHER_DEADLINE:
        if not dates or not (_cumulative(target) and _cumulative(clue)):
            return None
        return ("upper", "p") if c_deadline.date > t_deadline.date else ("lower", "p")
    if relation in (SAME_DEADLINE_OTHER_LEVEL, OTHER_LEVEL_OTHER_DEADLINE):
        a, b = market_shape(target), market_shape(clue)
        if a.threshold is None or b.threshold is None or a.threshold == b.threshold or not dates:
            return None
        upward = a.direction in ("above", "hit-high")
        harder = (b.threshold > a.threshold) == upward     # candidate event implies the target event
        if c_deadline.date == t_deadline.date:
            return ("lower", "p") if harder else ("upper", "p")
        if not (_cumulative(target) and _cumulative(clue)):
            return None
        later = c_deadline.date > t_deadline.date
        if harder and not later:
            return "lower", "p"      # harder level, no more time: candidate implies target
        if not harder and later:
            return "upper", "p"      # easier level, more time: target implies candidate
        return None
    return None


def make_bound(target: Contract, t_deadline: Deadline, clue: Contract, c_deadline: Deadline, price: float) -> Bound | None:
    found = bound_side(target, t_deadline, clue, c_deadline)
    if found is None or price is None:
        return None
    side, kind = found
    value = 1.0 - price if kind == "1-p" else price
    reasons = {
        ("upper", "1-p"): "mutually exclusive with the target, so the target cannot exceed 1 minus its price",
        ("upper", "p"): "the target can only happen if this market also resolves Yes",
        ("lower", "p"): "if this market resolves Yes the target must also resolve Yes",
    }
    return Bound(clue.market_id, clue.title, side, float(value), float(price), reasons[side, kind])


@dataclass(frozen=True)
class BoundSet:
    lower: float | None
    upper: float | None
    bounds: tuple[Bound, ...]

    @property
    def consistent(self) -> bool:
        return self.lower is None or self.upper is None or self.lower <= self.upper

    def clip(self, p: float) -> float:
        if self.lower is not None:
            p = max(p, self.lower)
        if self.upper is not None:
            p = min(p, self.upper)
        return p

    def tightness(self, baseline: float) -> float:
        """Distance from the baseline to the nearest stated bound."""
        return min(abs(v - baseline) for v in (self.lower, self.upper) if v is not None)


def combine(bounds: list[Bound]) -> BoundSet | None:
    if not bounds:
        return None
    lowers = [b.value for b in bounds if b.side == "lower"]
    uppers = [b.value for b in bounds if b.side == "upper"]
    return BoundSet(max(lowers) if lowers else None, min(uppers) if uppers else None, tuple(bounds))
