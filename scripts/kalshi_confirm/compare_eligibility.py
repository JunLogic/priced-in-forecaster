"""Masked-task eligibility on an as-of window: the old last-price rule against the as-of rule (descriptive).

    python scripts/kalshi_confirm/compare_eligibility.py [--window 2026-10-01 2026-10-31]

A "task" here is a (market, as-of day) pair that the builder could draw. Both rules want 14 days of history, a
price at the as-of (at most 4 days old) in [0.03, 0.97] and a truth price at as-of + 7 (at most 2 days old).

* old: the as-of is at least 10 days before the market's last pre-December price (what the unchanged TaskBuilder
  did on a Kalshi world, where close_time is absent);
* new: the as-of is at least 10 days before the stated deadline, and the market had not closed by it.

With ``--min-volume``, old filters on lifetime volume and new on volume up to the as-of. Read-only, no network.
Measurement code: it reads the scorer to explain the differences.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from implied.data.kalshi_scorer import KalshiScorer
from implied.data.kalshi_world import SEAL_TS, load_kalshi_world
from implied.data.models import to_ts
from implied.forecaster.world import DAY, World

DEFAULT_DB = r"E:\priced-in-pc\kalshi.db"
HORIZON, MARGIN, HISTORY, BAND = 7, 3.0, 14, (0.03, 0.97)


def compare(world, scorer, first: int, last: int, min_volume: float | None) -> dict:
    pairs = Counter()
    markets, events = {k: set() for k in ("old", "new")}, {k: set() for k in ("old", "new")}
    lost, gained, unscorable = Counter(), Counter(), Counter()
    records = scorer.records(world.markets)
    for market in world.index.markets:
        mid, record = market.id, records[market.id]
        old_lo, old_hi = World.task_bounds(world, market, HORIZON, MARGIN, HISTORY)
        new_bounds = world.task_bounds(market, HORIZON, MARGIN, HISTORY)
        lifetime = record.lifetime_volume
        if min_volume is not None and lifetime is None:  # sealed: all it traded before the seal
            lifetime = world.cumulative_volume(mid, SEAL_TS)
        for t in range(first, last + 1, DAY):
            price = world.cache.at(mid, t)
            if price is None or not BAND[0] <= price <= BAND[1]:
                continue
            as_of_ok = bool(new_bounds and new_bounds[0] <= t <= new_bounds[1] and world.task_open(mid, t)
                            and (min_volume is None or world.cumulative_volume(mid, t) >= min_volume))
            truth = world.cache.at(mid, t + HORIZON * DAY, max_age=2 * DAY) is not None
            old = old_lo <= t <= old_hi and truth and (min_volume is None or lifetime >= min_volume)
            new = as_of_ok and truth
            if as_of_ok and not truth:
                closes = record.close_time is not None and record.close_time <= t + HORIZON * DAY
                unscorable["closed_within_the_horizon" if closes else "no_fresh_price_at_horizon"] += 1
            for name, ok in (("old", old), ("new", new)):
                if ok:
                    markets[name].add(mid)
                    events[name].add(market.series)
            if old and new:
                pairs["both"] += 1
            elif old:
                pairs["old_only"] += 1
                if new_bounds is None:
                    lost["no_stated_deadline"] += 1
                elif t > new_bounds[1]:
                    lost["deadline_less_than_10_days_ahead" if t <= new_bounds[1] + 10 * DAY
                         else "stated_deadline_already_passed"] += 1
                elif not world.task_open(mid, t):
                    lost["closed_by_as_of"] += 1
                else:
                    lost["volume_not_yet_reached"] += 1
            elif new:
                pairs["new_only"] += 1
                if t > old_hi:
                    closes = record.close_time is not None and record.close_time <= t + 11 * DAY
                    gained["last_price_under_10_days_ahead_closed_within_11" if closes
                           else "last_price_under_10_days_ahead_other"] += 1
                else:
                    gained["lifetime_volume_below_threshold"] += 1
    return {
        "min_volume": min_volume,
        "tasks_old": pairs["both"] + pairs["old_only"], "tasks_new": pairs["both"] + pairs["new_only"],
        "tasks_both": pairs["both"], "tasks_old_not_new": pairs["old_only"], "tasks_new_not_old": pairs["new_only"],
        "markets_old": len(markets["old"]), "markets_new": len(markets["new"]),
        "markets_old_not_new": len(markets["old"] - markets["new"]),
        "markets_new_not_old": len(markets["new"] - markets["old"]),
        "events_old": len(events["old"]), "events_new": len(events["new"]),
        "why_old_not_new": dict(lost), "why_new_not_old": dict(gained),
        "as_of_eligible_without_a_truth_price": dict(unscorable),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--window", nargs=2, default=("2026-10-01", "2026-10-31"), metavar=("FIRST", "LAST"))
    ap.add_argument("--min-volume", type=float, default=5000.0)
    args = ap.parse_args()
    world = load_kalshi_world(args.db, window=tuple(args.window))
    scorer = KalshiScorer(args.db)
    first, last = (to_ts(v) for v in args.window)
    sources = Counter()
    for m in world.markets.values():
        sources[str(world.deadline(m.id, first).source)] += 1
    out = {"window": list(args.window), "markets_loaded": len(world.markets), "deadline_sources": dict(sources),
           "results": [compare(world, scorer, first, last, v) for v in (None, args.min_volume)]}
    scorer.close()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
