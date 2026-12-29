"""Context v4 for Kalshi worlds: the same schema, with Kalshi deadlines, strike terms and structure.

:mod:`implied.context.v4` reads Polymarket wording and falls back to ``close_time``. Here the deadline is
``KalshiWorld.deadline`` (never ``close_time``, D-52), thresholds come from the strike fields, relations and the
partition roster from :mod:`implied.forecaster.kalshi_structure`. Prices are read only through the task's view.

Relations, target against clue:

* ``SIBLING``: another outcome of the same mutually exclusive event;
* ``SAME_Q_OTHER_DEADLINE``, ``SAME_DEADLINE_OTHER_LEVEL``, ``OTHER_LEVEL_OTHER_DEADLINE``: the same question (same
  series, same wording once levels and dates are masked) at another date, level, or both. A recurring release for
  another period counts as another deadline;
* ``SAME_FAMILY_OTHER_SUBJECT``: the same series, another subject;
* ``OTHER``: everything else, including a related question listed under a different series.
"""

from __future__ import annotations

from collections.abc import Sequence

from implied.data.kalshi_world import KalshiWorld
from implied.forecaster import kalshi_structure as ks
from implied.forecaster.world import DAY, View
from implied.priors.conditional_base_rate import market_type

from .v4 import (OTHER, OTHER_LEVEL_OTHER_DEADLINE, SAME_DEADLINE_OTHER_LEVEL, SAME_FAMILY_OTHER_SUBJECT,
                 SAME_Q_OTHER_DEADLINE, SIBLING, ClueContext, ContextV4, Deadline, MarketContext, PriceHistory,
                 _utc_date, render, summarize_rules)

__all__ = ["relation_type", "partition_roster", "market_context", "build_context", "render"]


def relation_type(world: KalshiWorld, target_id: str, clue_id: str) -> str:
    a, b = ks.rung(world.markets[target_id]), ks.rung(world.markets[clue_id])
    if a.event == b.event and a.exclusive:
        return SIBLING
    if a.series_ticker != b.series_ticker:
        return OTHER
    if not ks.same_question(a, b):
        return SAME_FAMILY_OTHER_SUBJECT
    level, dated = ks.differences(a, b)
    if level:
        return OTHER_LEVEL_OTHER_DEADLINE if dated else SAME_DEADLINE_OTHER_LEVEL
    return SAME_Q_OTHER_DEADLINE if dated else OTHER


def partition_roster(world: KalshiWorld, target_id: str, as_of: int) -> frozenset[str]:
    """The other members of the target's exclusive event, only where coverage can be shown: numeric buckets listed
    by ``as_of`` whose strikes cover the range. A list of named candidates never qualifies: a loaded world can lack
    members (markets without prices), and nothing as-of says the list is complete."""
    return ks.complement_set(world, target_id, as_of)


def market_context(world: KalshiWorld, market_id: str, as_of: int) -> MarketContext:
    m = world.markets[market_id]
    stated = world.deadline(market_id, as_of)
    summary, truncated = summarize_rules(m.rules)
    return MarketContext(market_id, m.title, Deadline(stated.date, stated.source, stated.days, False), summary,
                         truncated, market_type(m.title, m.rules))


def _unit(yes_sub: str) -> str:
    return "$" if "$" in yes_sub else "%" if "%" in yes_sub else ""


def build_context(world: KalshiWorld, view: View, target_id: str,
                  clues: Sequence[tuple[str, float]]) -> ContextV4:
    """Keep the given clue order (``(market id, strength)``) and read each clue's three prices through ``view``.
    Answer keys must have been removed before (``kalshi_structure.label`` and the labellers, D-50)."""
    target = ks.rung(world.markets[target_id])
    visible = []
    for mid, strength in clues:
        current = market_context(world, mid, view.as_of)
        r = ks.rung(world.markets[mid])
        same = ks.same_question(target, r)
        history = PriceHistory(*(view.price(mid, view.as_of - days * DAY) for days in (0, 7, 30)))
        visible.append(ClueContext(
            current.market_id, current.title, current.deadline, current.rules_summary, current.rules_truncated,
            current.market_type, strength, relation_type(world, target_id, mid),
            f"{r.series_ticker}|{target.title_key if same else r.title_key}", r.level,
            r.direction if r.direction in ("above", "below") else None,
            _unit(str((world.markets[mid].raw or {}).get("yes_sub_title") or "")), history,
        ))
    return ContextV4(_utc_date(view.as_of).isoformat(), market_context(world, target_id, view.as_of), tuple(visible))
