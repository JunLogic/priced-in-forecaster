"""An in-memory :class:`World` over one venue of one snapshot, so the cohort's own context code runs unchanged.

The world holds every in-scope open market of the venue (the candidate pool) with one price each, at the snapshot time.
``Market.series`` is the event (Kalshi event ticker, Polymarket event slug), as in ``kalshi_world`` and pm.db. No
outcome, no close time (``close_time`` stays None as in the Kalshi world: deadlines come from the wording). The price
cache reports a market's first time as its listing time, which is what the labeller shows as the listing date.
"""

from __future__ import annotations

import json
from typing import Optional, Sequence

import numpy as np

from ..data.models import Market, PricePoint
from ..data.store import MarketStore
from ..forecaster import kalshi_structure
from ..forecaster.world import PriceCache, World


class LivePriceCache(PriceCache):
    def __init__(self, store: MarketStore, opened: dict):
        super().__init__(store)
        self._opened = opened

    def first_ts(self, market_id: str) -> Optional[int]:
        s = self.series.get(market_id)
        if s is None:
            return None
        o = self._opened.get(market_id)
        return int(min(o, s[0][0])) if o else int(s[0][0])


class LiveWorld(World):
    def __init__(self, rows: list, as_of: int, venue: str):
        store = MarketStore(":memory:")
        markets, points, opened = [], [], {}
        for r in rows:
            if r["venue"] != venue:
                continue
            raw = json.loads(r["raw"] or "{}")
            markets.append(Market(id=r["market_id"], venue=venue, title=r["title"] or "", rules=r["rules"] or "",
                                  category=r["category"] or "", open_time=r["open_time"], series=r["event_id"] or "",
                                  token_id=r["token_id"] or "", raw=raw))
            points.append(PricePoint(r["market_id"], as_of, r["price"]))  # D-49 rule price, no book (the cache would re-mid it)
            if r["open_time"]:
                opened[r["market_id"]] = int(r["open_time"])
        store.upsert_markets(markets)
        store.insert_prices(points)
        self.venue, self.as_of = venue, as_of
        self.store = store
        self.cache = LivePriceCache(store, opened)
        self.markets = {m.id: m for m in store.all_markets()}
        self.index = self._new_index()

    def ladder_siblings(self, target_id: str, sibs: Sequence[str]) -> tuple[list, Optional[str]]:
        if self.venue == "kalshi":
            return kalshi_structure.ladder_siblings(self, target_id, sibs)
        return super().ladder_siblings(target_id, sibs)
