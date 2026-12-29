"""Leak-proof market access for the app (invariant 1, D-16).

* :class:`MarketData` loads one store (``pm.db`` historical or ``live.db`` live) once:
  market metadata with outcomes **stripped**, a :class:`~implied.forecaster.world.PriceCache`,
  and each market's *listing time* (the earliest moment it could have been known).
* :class:`AppView` is what the pipeline gets. Prices go through
  :class:`~implied.forecaster.world.View` (reads after ``as_of`` or of hidden markets raise
  :class:`LeakError`); on top of that, **metadata reads** (title, rules, event) and the
  **retrieval universe** are restricted to markets listed by ``as_of`` and not hidden.
  A market listed after ``as_of`` is not retrievable and its metadata read raises.
* ``live`` mode is ``AppView(as_of=now)`` over ``live.db``; bid/ask/volume come from the
  latest sync. In ``as_of`` mode bid/ask/volume are **not** shown: ``pm.db`` only has
  snapshot-time values for them, which would be look-ahead (see PROGRESS.md).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ..data.models import Market
from ..data.store import MarketStore
from ..forecaster.ladder import LadderKey, parse_key
from ..forecaster.world import DAY, LeakError, PriceCache, View
from .provenance import store_hash

__all__ = ["MarketData", "AppView", "Quote", "LeakError", "SPORTS"]

SPORTS = {"sports", "esports", "soccer", "tennis", "nba", "nfl", "mlb", "nhl", "ufc", "golf", "cricket", "f1",
          "basketball", "football", "baseball", "hockey", "boxing", "mma", "2026 fifa world cup", "chess",
          "counter strike 2", "league of legends", "dota 2", "valorant", "games"}
_HISTORICAL_RAW = {"event_title", "event_id", "listed_at", "negRisk", "groupItemTitle"}


@dataclass
class Quote:
    price: Optional[float]
    bid: Optional[float]
    ask: Optional[float]
    volume: Optional[float]
    last_trade_at: Optional[int]
    stale: bool


class MarketData:
    """One store, loaded once. ``mode`` is "as_of" (pm.db) or "live" (live.db)."""

    def __init__(self, path, mode: str = "as_of", name: Optional[str] = None):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"market store not found: {self.path}")
        self.mode = mode
        self.name = name or self.path.name
        self.store = MarketStore(self.path, readonly=True)
        self.cache = PriceCache(self.store)
        rows = self.store.conn.execute("SELECT * FROM markets").fetchall()
        # outcomes hidden at load time: nothing in the app can read Market.outcome (invariant 2)
        ms = [MarketStore._row_to_market(r, hide_outcome=True) for r in rows]
        if mode == "as_of":
            ms = [replace(m, bid=None, ask=None, volume=None, last_price=None, resolve_time=None,
                          raw={k: v for k, v in (m.raw or {}).items() if k in _HISTORICAL_RAW}) for m in ms]
        self.markets: dict[str, Market] = {m.id: m for m in ms if m.id in self.cache.series}
        self.ids: list[str] = list(self.markets)
        self.pos = {mid: i for i, mid in enumerate(self.ids)}
        self.listed_at = np.array([self._listed(self.markets[i]) for i in self.ids], dtype=np.int64)
        self.close = np.array([self.markets[i].close_time or 2**62 for i in self.ids], dtype=np.int64)
        self.by_event: dict[str, list[str]] = {}
        for mid in self.ids:
            ev = self.markets[mid].series
            if ev:
                self.by_event.setdefault(ev, []).append(mid)
        self.event_listed_at = {ev: min(self.listed_at[self.pos[mid]] for mid in mids)
                                for ev, mids in self.by_event.items()}
        self._keys: dict[str, LadderKey] = {}
        self.hash = store_hash(self.path)
        meta = {}
        try:
            meta = dict(self.store.conn.execute("SELECT key, value FROM meta").fetchall())
        except Exception:
            pass
        self.meta = meta

    def _listed(self, m: Market) -> int:
        """Listing time = latest of (venue open time, first price, venue created time): never early."""
        cands = [self.cache.first_ts(m.id), m.open_time, (m.raw or {}).get("listed_at")]
        cands = [int(c) for c in cands if c is not None]
        return max(cands) if cands else 2**62

    def key(self, mid: str) -> LadderKey:
        if mid not in self._keys:
            m = self.markets[mid]
            self._keys[mid] = parse_key(m.title, m.close_time, self.cache.first_ts(mid) or m.open_time)
        return self._keys[mid]

    def last_ts(self) -> Optional[int]:
        """Latest price timestamp in the store (the snapshot time)."""
        if not self.cache.series:
            return None
        return int(max(s[0][-1] for s in self.cache.series.values()))

    def view(self, as_of: Optional[int] = None, hidden: Iterable[str] = ()) -> "AppView":
        if as_of is None:
            as_of = int(time.time()) if self.mode == "live" else (self.last_ts() or int(time.time()))
        return AppView(self, int(as_of), frozenset(hidden))


class AppView:
    """Prices, metadata and the retrieval universe as of ``as_of``, with ``hidden`` masked."""

    def __init__(self, data: MarketData, as_of: int, hidden: frozenset = frozenset(),
                 max_age_days: float = 4.0, stale_days: float = 3.0, stale_hours_live: float = 24.0):
        self.data = data
        self.as_of = int(as_of)
        self.hidden = frozenset(hidden)
        self.prices = View(data.cache, self.as_of, self.hidden)  # every price read goes through here
        self.max_age = int(max_age_days * DAY)
        self.stale_s = int(stale_hours_live * 3600) if data.mode == "live" else int(stale_days * DAY)
        self._open: Optional[np.ndarray] = None

    @property
    def mode(self) -> str:
        return self.data.mode

    # -------------------------------------------------------------- universe
    def open_mask(self) -> np.ndarray:
        """Listed by as_of, not closed, not hidden, and with a price within max_age before as_of."""
        if self._open is None:
            d = self.data
            mask = (d.listed_at <= self.as_of) & (d.close > self.as_of)
            for h in self.hidden:
                if h in d.pos:
                    mask[d.pos[h]] = False
            for i in np.flatnonzero(mask):
                if d.cache.at(d.ids[i], self.as_of, max_age=self.max_age) is None:
                    mask[i] = False
            self._open = mask
        return self._open

    def open_ids(self) -> list[str]:
        return [self.data.ids[i] for i in np.flatnonzero(self.open_mask())]

    def visible(self, mid: str) -> bool:
        i = self.data.pos.get(mid)
        return i is not None and bool(self.open_mask()[i])

    def _guard(self, mid: str) -> None:
        if mid in self.hidden:
            raise LeakError(f"{mid} is hidden in this view")
        i = self.data.pos.get(mid)
        if i is None:
            raise KeyError(mid)
        if self.data.listed_at[i] > self.as_of:
            raise LeakError(f"{mid} was listed after as_of {self.as_of}")

    # -------------------------------------------------------------- reads
    def market(self, mid: str) -> Market:
        """Metadata (outcome already stripped). Raises LeakError if hidden or listed after as_of."""
        self._guard(mid)
        return self.data.markets[mid]

    def key(self, mid: str) -> LadderKey:
        self._guard(mid)
        return self.data.key(mid)

    def event_of(self, mid: str) -> str:
        return self.market(mid).series

    def event_first_listing(self, mid: str) -> int:
        event = self.event_of(mid)
        return int(self.data.event_listed_at.get(event, self.data.listed_at[self.data.pos[mid]]))

    def first_price_at(self, mid: str) -> Optional[int]:
        self._guard(mid)
        return self.data.cache.first_ts(mid)

    def siblings(self, mid: str) -> list[str]:
        ev = self.market(mid).series
        return [x for x in self.visible_event_ids(ev) if x != mid]

    def visible_event_ids(self, event: str) -> list[str]:
        return [mid for mid in self.data.by_event.get(event, []) if self.visible(mid)]

    def price(self, mid: str, t: Optional[int] = None) -> Optional[float]:
        self._guard(mid)
        if t is not None and t <= self.as_of and t < self.data.listed_at[self.data.pos[mid]]:
            raise LeakError(f"{mid} was listed after {t}")
        return self.prices.price(mid, t)

    def quote(self, mid: str) -> Quote:
        self._guard(mid)
        p = self.prices.price(mid)  # View: raises on hidden / future
        s = self.data.cache.series.get(mid)
        last = None
        if s is not None:
            i = int(np.searchsorted(s[0], self.as_of, side="right")) - 1
            last = int(s[0][i]) if i >= 0 else None
        stale = last is None or (self.as_of - last) > self.stale_s
        bid = ask = vol = None
        if self.mode == "live":
            r = self.data.store.conn.execute(
                "SELECT bid, ask FROM prices WHERE market_id = ? AND ts <= ? ORDER BY ts DESC LIMIT 1",
                (mid, self.as_of)).fetchone()
            if r is not None:
                bid, ask = r["bid"], r["ask"]
            m = self.data.markets[mid]
            vol = m.volume
            v24 = (m.raw or {}).get("volume24hr")
            if v24 is not None and float(v24) <= 0:
                stale = True
        return Quote(p, bid, ask, vol, last, stale)

    def as_of_dt(self) -> datetime:
        return datetime.fromtimestamp(self.as_of, tz=timezone.utc)
