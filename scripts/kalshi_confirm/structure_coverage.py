"""Kalshi structure coverage on the eligible window (descriptive; read-only, no network).

    python scripts/kalshi_confirm/structure_coverage.py

An eligible target is a market with at least one as-of from 2026-09-01 to 11-23 that passes as-of eligibility (14
days of history, at least 10 days to the stated deadline, not closed, a price at most 4 days old in [0.03, 0.97],
at least 5,000 contracts by then) and has a truth price at as-of + 7. Reported:

* the share of those targets' events in each class (members: the event's loaded markets listed by 11-23);
* the share of targets for which the structural rules remove at least one answer key from the candidate list
  (``build_context``, k = 20 plus siblings, at one seeded eligible as-of per target), and the same for the title
  rules the bake-off used before.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

from implied.data.kalshi_world import load_kalshi_world
from implied.data.models import to_ts
from implied.forecaster import kalshi_structure as ks
from implied.forecaster.ladder import parse_key
from implied.forecaster.tasks import ForecastTask, build_context
from implied.forecaster.world import DAY

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "feasibility"))
from labeller_quality import ladder_relation, norm_title  # noqa: E402

DEFAULT_DB = r"E:\priced-in-pc\kalshi.db"
SEED, K, EXAMPLES = 20261205, 20, 3
FIRST, LAST = "2026-09-01", "2026-11-23"


def old_label(world, target_id: str, cand_id: str):
    """The title rules as they applied to a Kalshi world before (no ``negRisk`` there)."""
    t, c = world.markets[target_id], world.markets[cand_id]
    if t.series != c.series:
        return None
    if norm_title(t.title) == norm_title(c.title):
        return "EQUIVALENT"
    keys = [parse_key(m.title, None, world.cache.first_ts(m.id)) for m in (c, t)]
    return "BOUND" if ladder_relation(*keys) else None


def eligible_days(world) -> dict[str, list[int]]:
    first, last = to_ts(FIRST), to_ts(LAST)
    out = {}
    for m in world.index.markets:
        bounds = world.task_bounds(m, 7.0, 3.0, 14)
        if bounds is None:
            continue
        days = []
        for t in range(first, last + 1, DAY):
            if not bounds[0] <= t <= bounds[1]:
                continue
            price = world.cache.at(m.id, t)
            if (price is not None and 0.03 <= price <= 0.97 and world.task_open(m.id, t)
                    and world.cache.at(m.id, t + 7 * DAY, max_age=2 * DAY) is not None
                    and world.cumulative_volume(m.id, t) >= 5000):
                days.append(t)
        if days:
            out[m.id] = days
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--out", help="also write the JSON here")
    args = ap.parse_args()
    world = load_kalshi_world(args.db, window=(FIRST, LAST))
    days = eligible_days(world)
    rng = random.Random(SEED)

    events = sorted({world.markets[m].series for m in days})
    classes, covered, sizes = {}, 0, defaultdict(list)
    for event in events:
        members = ks.listed_members(world, event, to_ts(LAST))
        s = ks.classify_event([world.markets[m] for m in members])
        classes[event] = s.kind
        covered += s.covered
        sizes[s.kind].append(len(members))
    by_class = Counter(classes.values())
    targets_by_class = Counter(classes[world.markets[m].series] for m in days)

    new, old, reasons, per_class = Counter(), Counter(), Counter(), defaultdict(Counter)
    removed = Counter()
    for mid in sorted(days):
        t = rng.choice(days[mid])
        ctx = build_context(world, ForecastTask("t", mid, t, 7, "masked", "siblings"), k=K)
        found = {c.market_id: ks.label(world, mid, c.market_id, t) for c in ctx.candidates}
        keys = {c: why for c, (lab, why) in found.items() if lab}
        before = [c for c in found if old_label(world, mid, c)]
        kind = classes[world.markets[mid].series]
        for name, n in (("new", len(keys)), ("old", len(before))):
            counter = new if name == "new" else old
            counter["targets_with_a_key"] += n > 0
            counter["keys"] += n
        removed["candidates"] += len(found)
        per_class[kind]["targets"] += 1
        per_class[kind]["with_a_key"] += bool(keys)
        per_class[kind]["with_a_cross_event_key"] += any(w.endswith(":cross-event") or w == "same-question"
                                                         for w in keys.values())
        reasons.update(keys.values())
        old["keys_the_new_rules_miss"] += len(set(before) - set(keys))

    examples = {}
    for kind in ks.CLASSES:
        pool = [e for e in events if classes[e] == kind and 2 <= len(ks.listed_members(world, e, to_ts(LAST))) <= 40]
        pool = pool or [e for e in events if classes[e] == kind]
        shown = []
        for event in random.Random(SEED).sample(pool, min(EXAMPLES, len(pool))):
            members = sorted(ks.listed_members(world, event, to_ts(LAST)))
            r = [ks.rung(world.markets[m]) for m in members[:2]]
            shown.append({"event": event, "markets": len(members), "title": world.markets[members[0]].title,
                          "first_two": [{"market": x.market_id[7:], "direction": x.direction,
                                         "value": str(x.value) if x.direction or x.deadline else None} for x in r]})
        examples[kind] = shown

    out = {
        "window": [FIRST, LAST], "markets_loaded": len(world.markets), "eligible_targets": len(days),
        "eligible_market_days": sum(map(len, days.values())), "eligible_events": len(events),
        "events_by_class": {k: by_class[k] for k in ks.CLASSES},
        "event_share_by_class": {k: round(by_class[k] / len(events), 4) for k in ks.CLASSES},
        "covered_bucket_partitions": covered,
        "single_market_events": sum(len(ks.listed_members(world, e, to_ts(LAST))) == 1 for e in events),
        "targets_by_class": {k: targets_by_class[k] for k in ks.CLASSES},
        "candidates_seen": removed["candidates"],
        "new_rules": {**new, "share_of_targets": round(new["targets_with_a_key"] / len(days), 4)},
        "title_rules": {**old, "share_of_targets": round(old["targets_with_a_key"] / len(days), 4)},
        "new_keys_by_reason": dict(sorted(reasons.items())),
        "targets_by_class_with_keys": {k: dict(per_class[k]) for k in ks.CLASSES},
        "examples": examples,
    }
    text = json.dumps(out, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
