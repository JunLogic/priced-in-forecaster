"""Supply, sports-share and title-audit counts (§4.0, §13). They run BEFORE sampling and draw no random numbers.

* eligible masked market-days and events, sports vs non-sports (``splits.is_sports``), overall and per pre-hiding
  stratum (the ``g3_supply.eligible_by_stratum`` count, on both classes);
* the title audit (``SPORTS_TITLE``) among eligible non-sports market-days: a check only, it never adds or removes a
  task. The audit's match count among the tasks the builder drew is added after the draw (``audit_drawn``).

The share of contexts with a sports candidate and the count of tasks whose spec uses a sports input need the
tasks' contexts, so the scorer reports them (``scorer.sports_input_stats``), still before any truth is read.
"""

from __future__ import annotations

from ..splits import is_sports
from ..world import World
from .common import SPORTS_TITLE, STRATA, count_by_stratum, enumerate_eligible


def _share(sp: dict, ns: dict) -> dict:
    out = {}
    for key in ("all", "ladder", "siblings", "isolated"):
        s, n = sp.get(key, {"market_days": 0, "events": 0}), ns.get(key, {"market_days": 0, "events": 0})
        den_d, den_e = s["market_days"] + n["market_days"], s["events"] + n["events"]
        out[key] = {"market_days": s["market_days"] / den_d if den_d else None,
                    "events": s["events"] / den_e if den_e else None}
    return out


def title_audit(days, markets_by_id: dict) -> dict:
    """Title-keyword matches among eligible non-sports market-days (a check of the registered rule)."""
    hit_days = [d for d in days if SPORTS_TITLE.search(markets_by_id[d.market_id].title or "")]
    return {"market_days": len(hit_days), "markets": len({d.market_id for d in hit_days}),
            "events": len({d.event for d in hit_days}),
            "examples": sorted({(d.market_id, markets_by_id[d.market_id].title) for d in hit_days})[:20],
            "note": "check only: the rule's recall on known sports markets is about 62%, so 0 matches is not proof"}


def audit_drawn(tasks, markets_by_id: dict) -> dict:
    """The audit's match count among the G3 targets actually drawn (reported, changes nothing)."""
    hits = [t for t in tasks if SPORTS_TITLE.search(markets_by_id[t.target_id].title or "")]
    return {"tasks": len(hits), "events": len({t.meta.get("event") or t.target_id for t in hits}),
            "task_ids": [t.task_id for t in hits][:50]}


def supply_report(world: World, split, nonsports_days=None, sports_days=None) -> dict:
    """Counts for ``split``'s window. ``nonsports_days`` may be passed in to avoid enumerating twice."""
    markets = world.index.markets
    ns = [m for m in markets if not is_sports(m)]
    sp = [m for m in markets if is_sports(m)]
    ns_days = nonsports_days if nonsports_days is not None else enumerate_eligible(world, ns, split.start_ts, split.end_ts)
    sp_days = sports_days if sports_days is not None else enumerate_eligible(world, sp, split.start_ts, split.end_ts)
    by_id = {m.id: m for m in markets}
    c_ns, c_sp = count_by_stratum(ns_days), count_by_stratum(sp_days)
    return {
        "window": {"as_of_from": split.start, "truth_until": split.end},
        "non_sports": c_ns, "sports": c_sp,
        "sports_share": _share(c_sp, c_ns),
        "note": ("pre-hiding strata (hidden-event is a 25% per-market-day draw from ladder and siblings days at build "
                 "time); events are counted separately per class, so a mixed event appears in both"),
        "title_audit_non_sports_eligible": title_audit(ns_days, by_id),
        "eligible_non_sports_strata_order": list(STRATA),
    }
