"""Deterministic forecasting frameworks for masked v4 contexts."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from implied.context.v4 import (
    OTHER_LEVEL_OTHER_DEADLINE,
    SAME_DEADLINE_OTHER_LEVEL,
    SAME_Q_OTHER_DEADLINE,
    SIBLING,
    ClueContext,
    MarketContext,
    MarketShape,
)
from implied.forecaster.ladder import isotonic


@dataclass(frozen=True)
class Estimate:
    probability: float | None
    explanation: dict


def _estimate(p: float, **explanation) -> Estimate:
    return Estimate(min(0.99, max(0.01, p)), explanation)


def _logit(p: float) -> float:
    p = min(1 - 1e-4, max(1e-4, p))
    return math.log(p / (1 - p))


def _sigmoid(log_odds: float) -> float:
    return 1 / (1 + math.exp(-log_odds))


def _hazard(p: float, days: int, target_days: int) -> float:
    return 1.0 if p == 1 else -math.expm1(math.log1p(-p) * target_days / days)


def _on_date(p: float, days: int, target_days: int) -> tuple[float, float]:
    factor = min(4, max(0.25, math.sqrt(days / target_days)))
    return _sigmoid(_logit(p) * factor), factor


def _temporal_clues(target: MarketContext, clues: Sequence[ClueContext], kinds: set[str]) -> list[ClueContext]:
    return [c for c in clues if c.relation == SAME_Q_OTHER_DEADLINE and c.market_type in kinds
            and c.deadline.days is not None and c.deadline.days > 0 and c.deadline.days != target.deadline.days
            and c.history.as_of is not None]


def deadline_by(target: MarketContext, clues: Sequence[ClueContext]) -> Estimate:
    """Transfer p across horizons as 1 − (1 − p)^(T2/T1).

    Keep the nearest observed deadline on each side. Combine in log odds with
    weights proportional to 1 / abs(log(T1/T2)).
    """
    kinds = {"BY_DATE", "HIT"}
    days = target.deadline.days
    if target.market_type not in kinds or days is None or days <= 0:
        return Estimate(None, {"reason": "target_type_or_horizon"})
    inputs = _temporal_clues(target, clues, kinds)
    chosen = [
        min(side, key=lambda c: abs(math.log(c.deadline.days / days)))
        for side in ([c for c in inputs if c.deadline.days < days], [c for c in inputs if c.deadline.days > days])
        if side
    ]
    if not chosen:
        return Estimate(None, {"reason": "no_positive_horizon_same_question"})
    estimates = [_hazard(c.history.as_of, c.deadline.days, days) for c in chosen]
    weights = [1 / abs(math.log(c.deadline.days / days)) for c in chosen]
    p = estimates[0] if len(estimates) == 1 else _sigmoid(float(np.average([_logit(p) for p in estimates], weights=weights)))
    return _estimate(p, clues=[c.market_id for c in chosen], target_days=days,
                     transferred=estimates, weights=weights, clue_days=[c.deadline.days for c in chosen])


def deadline_on(target: MarketContext, clues: Sequence[ClueContext]) -> Estimate:
    """Transfer logit(p) times sqrt(T1/T2), with the multiplier clipped to [1/4, 4].

    Select the nearest deadline in log days if several clues qualify.
    """
    days = target.deadline.days
    if target.market_type != "ON_DATE" or days is None or days <= 0:
        return Estimate(None, {"reason": "target_type_or_horizon"})
    inputs = _temporal_clues(target, clues, {"ON_DATE"})
    if not inputs:
        return Estimate(None, {"reason": "no_positive_horizon_same_question"})
    clue = min(inputs, key=lambda c: abs(math.log(c.deadline.days / days)))
    p, factor = _on_date(clue.history.as_of, clue.deadline.days, days)
    return _estimate(p, clues=[clue.market_id], target_days=days, clue_days=[clue.deadline.days], factor=factor)


def _fit_ladder(shape: MarketShape, inputs: Sequence[tuple[float, float, ClueContext]]) -> Estimate:
    if shape.threshold is None or shape.threshold <= 0 or shape.direction is None:
        return Estimate(None, {"reason": "target_threshold_or_direction"})
    levels = defaultdict(list)
    for threshold, price, clue in inputs:
        levels[threshold].append((price, clue.market_id))
    points = [(x, float(np.mean([p for p, _ in levels[x]])), [mid for _, mid in levels[x]]) for x in sorted(levels)]
    increasing = shape.direction in {"below", "hit-low"}
    reliable = [point for point in points if point[1] > 0.06]
    floor_removed = 0
    if points:
        edge = (min if increasing else max)(point[0] for point in (reliable or points))
        far_tail = shape.threshold < edge if increasing else shape.threshold > edge
        if far_tail and len(reliable) != len(points):
            floor_removed = len(points) - len(reliable)
            points = reliable
    used = [mid for _, _, ids in points for mid in ids]
    info = {"clues": used, "rungs": len(points), "floor_removed": floor_removed}
    if len(points) < 2:
        return Estimate(None, {**info, "reason": "fewer_than_two_distinct_rungs"})
    x = np.log([level for level, _, _ in points])
    y = isotonic([_logit(p) for _, p, _ in points], increasing=increasing)
    target_x = math.log(shape.threshold)
    if x[0] <= target_x <= x[-1]:
        log_odds = float(np.interp(target_x, x, y))
        return _estimate(_sigmoid(log_odds), **info, method="interpolate", log_odds=log_odds)
    edge, neighbor = (0, 1) if target_x < x[0] else (-1, -2)
    step = (y[edge] - y[neighbor]) / (x[edge] - x[neighbor]) * (target_x - x[edge])
    cap = float(np.max(np.abs(np.diff(y))))
    log_odds = float(y[edge] + np.clip(step, -cap, cap))
    return _estimate(_sigmoid(log_odds), **info, method="extrapolate", log_odds=log_odds, logit_step_cap=cap)


def ladder(shape: MarketShape, clues: Sequence[ClueContext]) -> Estimate:
    """Fit monotone log odds against log thresholds, pooling equal levels.

    Interpolate linearly or extrapolate using the two edge rungs with the log
    odds step capped at the largest fitted adjacent step. On the low-probability
    side beyond the last reliable rung, exclude rungs at or below 0.06.
    """
    return _fit_ladder(shape, [(c.threshold, c.history.as_of, c) for c in clues
                               if c.relation == SAME_DEADLINE_OTHER_LEVEL and c.direction == shape.direction
                               and c.threshold_unit == shape.unit and c.threshold is not None and c.threshold > 0
                               and c.history.as_of is not None])


def partition(sibling_ids: frozenset[str], clues: Sequence[ClueContext]) -> Estimate:
    """Take 1 − Σ sibling p if every other mutually exclusive outcome is priced.

    If Σ p exceeds one, divide each sibling probability by Σ p before taking
    the residual. The common output floor then sets a zero residual to 0.01.
    """
    visible = {c.market_id: c.history.as_of for c in clues if c.relation == SIBLING and c.history.as_of is not None}
    if not sibling_ids:
        return Estimate(None, {"reason": "no_exhaustive_partition"})
    if missing := sibling_ids - visible.keys():
        return Estimate(None, {"reason": "missing_siblings", "missing": sorted(missing)})
    total = math.fsum(visible[mid] for mid in sorted(sibling_ids))
    return _estimate(1 - min(1, total), clues=sorted(sibling_ids), sibling_sum=total, renormalized=total > 1)


def combined(target: MarketContext, shape: MarketShape, clues: Sequence[ClueContext]) -> Estimate:
    """Experimental. Transfer each off-date rung to T2, then fit and read the ladder at the target level."""
    days = target.deadline.days
    kind = target.market_type
    if days is None or days <= 0 or kind not in {"BY_DATE", "HIT", "ON_DATE"}:
        return Estimate(None, {"reason": "target_type_or_horizon", "experimental": True})
    if any(c.relation in {SAME_Q_OTHER_DEADLINE, SAME_DEADLINE_OTHER_LEVEL} for c in clues):
        return Estimate(None, {"reason": "direct_date_or_level_clue", "experimental": True})
    transfers = []
    for clue in clues:
        horizon, price = clue.deadline.days, clue.history.as_of
        if (clue.relation != OTHER_LEVEL_OTHER_DEADLINE or clue.underlying_key != shape.underlying_key
                or clue.threshold is None or clue.threshold <= 0 or clue.threshold_unit != shape.unit
                or clue.direction != shape.direction or horizon is None or horizon <= 0 or horizon == days or price is None):
            continue
        if kind == "ON_DATE" and clue.market_type == "ON_DATE":
            transferred, _ = _on_date(price, horizon, days)
        elif kind in {"BY_DATE", "HIT"} and clue.market_type in {"BY_DATE", "HIT"}:
            transferred = _hazard(price, horizon, days)
        else:
            continue
        transfers.append((clue.threshold, transferred, clue))
    fit = _fit_ladder(shape, transfers)
    return Estimate(fit.probability, {**fit.explanation, "experimental": True, "target_days": days,
                                     "transferred": {c.market_id: p for _, p, c in transfers}})


FRAMEWORK_RELATIONS = {
    "F-DEADLINE-BY": SAME_Q_OTHER_DEADLINE,
    "F-DEADLINE-ON": SAME_Q_OTHER_DEADLINE,
    "F-LADDER": SAME_DEADLINE_OTHER_LEVEL,
    "F-PARTITION": SIBLING,
    "F-COMBINED": OTHER_LEVEL_OTHER_DEADLINE,
}


def forecast(target: MarketContext, shape: MarketShape, clues: Sequence[ClueContext],
             sibling_ids: frozenset[str]) -> dict[str, Estimate]:
    return {
        "F-DEADLINE-BY": deadline_by(target, clues),
        "F-DEADLINE-ON": deadline_on(target, clues),
        "F-LADDER": ladder(shape, clues),
        "F-PARTITION": partition(sibling_ids, clues),
        "F-COMBINED": combined(target, shape, clues),
    }
