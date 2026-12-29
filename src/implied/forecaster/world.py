"""Fast, leak-proof access to market history for training and evaluation.

* :class:`PriceCache` loads every price series into memory once (one SQL query).
* :class:`MarketIndex` fits TF-IDF once over all markets and answers "which
  markets open at time t look related to this text?".
* :class:`View` is the *only* object the executor gets. It answers price queries
  at times <= ``as_of`` and refuses hidden markets. Leakage is therefore
  prevented by construction rather than by convention: a bug that peeks at the
  future raises :class:`LeakError` instead of silently inflating scores.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np

from ..data.models import Market
from ..data.store import MarketStore
from .ladder import LadderKey, ladder_dimension, parse_key

__all__ = ["PriceCache", "MarketIndex", "View", "LeakError", "World", "DAY"]

DAY = 86400


class LeakError(RuntimeError):
    """Raised when code asks for information it must not see."""


class PriceCache:
    def __init__(self, store: MarketStore):
        rows = store.conn.execute(
            "SELECT market_id, ts, price, bid, ask FROM prices ORDER BY market_id, ts").fetchall()
        self.series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cur, ts, vs = None, [], []

        def flush():
            if cur is not None and ts:
                self.series[cur] = (np.array(ts, dtype=np.int64), np.array(vs, dtype=float))

        for mid, t, price, bid, ask in rows:
            if mid != cur:
                flush()
                cur, ts, vs = mid, [], []
            v = 0.5 * (bid + ask) if bid is not None and ask is not None and ask >= bid else price
            if v is None:
                continue
            ts.append(int(t))
            vs.append(float(min(max(v, 0.0), 1.0)))
        flush()

    def at(self, market_id: str, t: int, max_age: Optional[int] = 4 * DAY) -> Optional[float]:
        s = self.series.get(market_id)
        if s is None:
            return None
        i = int(np.searchsorted(s[0], t, side="right")) - 1
        if i < 0:
            return None
        if max_age is not None and t - s[0][i] > max_age:
            return None
        return float(s[1][i])

    def first_ts(self, market_id: str) -> Optional[int]:
        s = self.series.get(market_id)
        return int(s[0][0]) if s is not None else None

    def last_ts(self, market_id: str) -> Optional[int]:
        s = self.series.get(market_id)
        return int(s[0][-1]) if s is not None else None


class MarketIndex:
    """TF-IDF over all markets, fitted once; queries filter to markets open at t."""

    def __init__(self, markets: Sequence[Market], cache: PriceCache):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.markets = [m for m in markets if m.id in cache.series]
        self.by_id = {m.id: m for m in self.markets}
        self.pos = {m.id: i for i, m in enumerate(self.markets)}
        self.cache = cache
        docs = [f"{m.title} {m.title} {(m.raw or {}).get('event_title', '')} {m.category} {m.rules[:300]}" for m in self.markets]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1, max_features=200_000)
        self.X = self.vec.fit_transform(docs) if docs else None
        self.first = np.array([cache.first_ts(m.id) for m in self.markets], dtype=np.int64)
        self.last = np.array([cache.last_ts(m.id) for m in self.markets], dtype=np.int64)
        self.close = np.array([m.close_time or 2**62 for m in self.markets], dtype=np.int64)
        self._keys: dict[str, LadderKey] = {}
        self.by_series: dict[str, list[str]] = {}
        for m in self.markets:
            if m.series:
                self.by_series.setdefault(m.series, []).append(m.id)

    def key(self, market_id: str) -> LadderKey:
        if market_id not in self._keys:
            m = self.by_id[market_id]
            self._keys[market_id] = parse_key(m.title, m.close_time, self.cache.first_ts(market_id) or m.open_time)
        return self._keys[market_id]

    def open_mask(self, t: int) -> np.ndarray:
        return (self.first <= t) & (self.last >= t - 4 * DAY) & (self.close > t)

    def similarity(self, text: str) -> np.ndarray:
        q = self.vec.transform([text])
        return (self.X @ q.T).toarray().ravel()

    def search(self, text: str, t: int, k: int = 30, exclude: Iterable[str] = ()) -> list[tuple[str, float]]:
        s = self.similarity(text)
        mask = self.open_mask(t)
        for e in exclude:
            if e in self.pos:
                mask[self.pos[e]] = False
        s = np.where(mask, s, -1.0)
        order = np.argsort(-s)[:k]
        return [(self.markets[i].id, float(s[i])) for i in order if s[i] > 0]

    def siblings(self, market_id: str, t: int) -> list[str]:
        m = self.by_id[market_id]
        if not m.series:
            return []
        mask = self.open_mask(t)
        return [x for x in self.by_series.get(m.series, []) if x != market_id and mask[self.pos[x]]]


@dataclass
class View:
    """What a plan is allowed to see: prices at times <= as_of, excluding hidden markets."""

    cache: PriceCache
    as_of: int
    hidden: frozenset = field(default_factory=frozenset)
    target_id: str = ""
    target_visible: bool = False

    def price(self, market_id: str, t: Optional[int] = None) -> Optional[float]:
        t = self.as_of if t is None else int(t)
        if t > self.as_of:
            raise LeakError(f"asked for {market_id} at {t} > as_of {self.as_of}")
        if market_id in self.hidden or (market_id == self.target_id and not self.target_visible):
            raise LeakError(f"{market_id} is hidden in this task")
        return self.cache.at(market_id, t)

    def earlier(self, t: int) -> "View":
        """A stricter view at an earlier time (for fitting on history)."""
        return View(self.cache, min(int(t), self.as_of), self.hidden, self.target_id, self.target_visible)


class World:
    """Store + cache + index, built once and shared by task builders, executors and policies."""

    def __init__(self, store: MarketStore):
        self.store = store
        self.cache = PriceCache(store)
        self.markets = {m.id: m for m in store.all_markets()}
        self.index = MarketIndex(list(self.markets.values()), self.cache)

    def without(self, market_ids: Iterable[str]) -> "World":
        """The same world with these markets gone from :attr:`markets` and from the index (so from targets,
        siblings and candidates). Store and price cache are shared."""
        drop = set(market_ids)
        out = copy.copy(self)
        out.markets = {i: m for i, m in self.markets.items() if i not in drop}
        out.index = out._new_index()
        return out

    def _new_index(self) -> MarketIndex:
        return MarketIndex(list(self.markets.values()), self.cache)

    # ------------------------------------------------- venue hooks (a Kalshi world overrides these)
    def new_view(self, as_of: int, hidden: frozenset = frozenset(), target_id: str = "",
                 target_visible: bool = False) -> View:
        return View(self.cache, as_of, hidden, target_id, target_visible)

    def ladder_siblings(self, target_id: str, sibs: Sequence[str]) -> tuple[list[str], Optional[str]]:
        """Siblings on a ladder with the target, and the ladder dimension if there is one. Here: siblings sharing
        the target's title template."""
        tk = self.index.key(target_id)
        same = [s for s in sibs if self.index.key(s).template == tk.template]
        dim = ladder_dimension([tk] + [self.index.key(s) for s in same]) if same else None
        return same, dim

    def task_bounds(self, market: Market, horizon_days: float, margin_days: float,
                    min_history_days: float) -> Optional[tuple[int, int]]:
        """First and last time a task on ``market`` may be dated, or None for a market that gets no tasks."""
        ts = self.cache.series[market.id][0]
        lo = int(ts[0] + min_history_days * DAY)
        hi = int(min(ts[-1], (market.close_time or ts[-1])) - (horizon_days + margin_days) * DAY)
        return lo, hi

    def task_open(self, market_id: str, t: int) -> bool:
        """A further test on a task dated ``t`` inside :meth:`task_bounds`."""
        return True

    def cumulative_volume(self, market_id: str, t: int) -> float:
        """Volume traded up to ``t``."""
        raise NotImplementedError("this world has no as-of volume")
