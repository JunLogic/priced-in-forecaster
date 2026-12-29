"""Target selection for one snapshot: eligible markets, at most 4 per event, at most 300 per snapshot, seeded.

Eligible (the cohort's rules, ``scripts/kalshi_confirm/build_cohort.py``): a stated deadline that parses (Kalshi:
``kalshi_deadlines.stated_deadline``; Polymarket: ``context.v4.deadline_for``, the function behind pm.db tasks) that lies at
least 10 days after the snapshot (horizon 7 + margin 3), a price in [0.03, 0.97], volume of at least 5,000 (Kalshi
contracts, Polymarket dollars: the unit differs and the floor is the cohort's number for both). D-70: events of the D-54
exclusion list ARE allowed in the live log (live forecasts are scored on future prices and are never training data), so the
D-54 filter is OFF by default; ``exclude_d54=True`` turns it on (used only as a filter). The draw is a pure function of the
snapshot's markets and its date.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Optional

from ..context import v4
from ..data.kalshi_deadlines import stated_deadline
from ..data.models import Market
from ..forecaster import exclusions as excl_mod

MARGIN_DAYS, HORIZON = 3, 7
BAND, MIN_VOLUME = (0.03, 0.97), 5000
PER_EVENT, PER_SNAPSHOT = 4, 300
MIN_DEADLINE_DAYS = HORIZON + MARGIN_DAYS


def seed_for(as_of: int) -> int:
    """The snapshot date as an integer (YYYYMMDD): the draw is seeded by the snapshot's date."""
    return int(datetime.fromtimestamp(as_of, timezone.utc).strftime("%Y%m%d"))


def _key(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def deadline_of(m: dict, as_of: int) -> tuple[Optional[str], Optional[str]]:
    """(ISO date, source) from the wording; None when nothing parses."""
    if m["venue"] == "kalshi":
        import json
        raw = json.loads(m["raw"] or "{}")
        d, src = stated_deadline(m["title"] or "", m["rules"] or "", raw.get("event_ticker") or m["event_id"] or "",
                                 m["open_time"])
        return (d.isoformat() if d else None), src
    d = v4.deadline_for(v4.Contract(m["market_id"], m["title"] or "", m["rules"] or "", m["event_id"], m["open_time"],
                                    m["close_time"]), as_of)
    return d.date, d.source


def eligible(markets: list, as_of: int, exclusions=None, exclude_d54: bool = False) -> tuple[list, dict]:
    """(eligible market dicts with ``deadline``/``deadline_source``, funnel counts per venue). The D-54 filter runs only
    when ``exclude_d54`` is true (default OFF per D-70); ``exclusions`` then defaults to the repo's list."""
    if exclude_d54 and exclusions is None:
        exclusions = excl_mod.load_exclusions()
    if not exclude_d54:
        exclusions = None
    today = datetime.fromtimestamp(as_of, timezone.utc).date()
    funnel: dict = {}
    out = []
    for m in markets:
        f = funnel.setdefault(m["venue"], {"in_scope": 0, "deadline_parsed": 0, "deadline_10d": 0, "price_band": 0,
                                           "volume": 0, "not_excluded": 0})
        f["in_scope"] += 1
        date_, src = deadline_of(m, as_of)
        if date_ is None:
            continue
        f["deadline_parsed"] += 1
        if (datetime.fromisoformat(date_).date() - today).days < MIN_DEADLINE_DAYS:
            continue
        f["deadline_10d"] += 1
        if m["price"] is None or not BAND[0] <= m["price"] <= BAND[1]:
            continue
        f["price_band"] += 1
        if (m["volume"] or 0) < MIN_VOLUME:
            continue
        f["volume"] += 1
        if exclusions is not None and exclusions.has_market(Market(id=m["market_id"], venue=m["venue"], title="",
                                                                   series=m["event_id"] or "")):
            continue
        f["not_excluded"] += 1
        out.append({**m, "deadline": date_, "deadline_source": src})
    return out, funnel


def select_targets(markets: list, as_of: int, exclusions=None, per_event: int = PER_EVENT, cap: int = PER_SNAPSHOT,
                   seed: Optional[int] = None, exclude_d54: bool = False) -> tuple[list, dict]:
    """Deterministic draw: events of each venue ordered by a seeded hash, at most ``per_event`` markets of an event
    (seeded hash order), venues taking turns event by event, until ``cap`` targets. Returns (targets in rank order,
    funnel)."""
    seed = seed_for(as_of) if seed is None else seed
    pool, funnel = eligible(markets, as_of, exclusions, exclude_d54)
    by_venue: dict = {}
    for m in pool:
        by_venue.setdefault(m["venue"], {}).setdefault(m["event_id"] or m["market_id"], []).append(m)
    queues = {}
    for v, events in sorted(by_venue.items()):
        queues[v] = [sorted(events[e], key=lambda m: _key(seed, e, m["market_id"]))[:per_event]
                     for e in sorted(events, key=lambda e: _key(seed, e))]
        funnel[v]["events"] = len(events)
        funnel[v]["after_event_cap"] = sum(len(x) for x in queues[v])
    targets, i = [], 0
    while len(targets) < cap and any(i < len(q) for q in queues.values()):
        for v in sorted(queues):
            if i < len(queues[v]):
                for m in queues[v][i]:
                    if len(targets) < cap:
                        targets.append({**m, "rank": len(targets) + 1})
        i += 1
    for v in funnel:
        funnel[v]["selected"] = sum(t["venue"] == v for t in targets)
    return targets, funnel
