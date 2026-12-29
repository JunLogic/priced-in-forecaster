"""Sealed, filtered :class:`World` over ``kalshi.db`` (D-48 scope, D-49 seal, D-52 as-of safety).

``kalshi.db`` holds 3.24M markets, and many of its columns are only known after the fact. This loader copies the
selected markets and their pre-December daily prices into an in-memory store that never receives those columns,
then builds the usual :class:`World` on it.

* **Whitelist, not blacklist.** Only the columns in :data:`SOURCE_COLUMNS` can be read from the source file (an
  SQLite authorizer enforces it), and only the ``raw`` keys in :data:`RAW_ALLOWED` are copied.
* ``close_time``, ``resolve_time``, ``outcome``, lifetime ``volume`` and the snapshot quotes are NULL in the
  World. Kalshi rewrites ``close_time`` when a market closes early, so it is not as-of safe (D-52).
* The one use of ``close_time``: a :class:`~implied.data.kalshi_closure.ClosureOracle` that answers whether a
  market had already closed by ``t``. It is read on its own connection and never copied into the store.
* Deadlines come from the wording (:mod:`implied.data.kalshi_deadlines`), task eligibility from the deadline and
  closure by the task date, and volume from the daily candles up to that date.
* Nothing at or after :data:`SEAL_TS` (2026-12-01 00:00Z) is loaded.
* Settlement facts for scoring live in :mod:`implied.data.kalshi_scorer`, which this module does not import.

See ``docs/build/KALSHI_WORLD_LOADER.md`` and ``docs/build/KALSHI_ASOF_METADATA.md``.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence, Union

import numpy as np

from ..forecaster import kalshi_structure
from ..forecaster.splits import is_sports
from ..forecaster.world import DAY, LeakError, MarketIndex, PriceCache, View, World
from .kalshi_closure import ClosureOracle
from .kalshi_deadlines import KalshiDeadline, kalshi_deadline, stated_deadline
from .models import Market, to_ts
from .store import MarketStore

__all__ = ["load_kalshi_world", "load_kalshi_events", "count_sealed", "KalshiEvent", "KalshiWorld", "KalshiStore",
           "KalshiPriceCache", "KalshiMarketIndex", "KalshiView", "SEAL_TS", "OPEN_MAX_AGE", "CORE_CATEGORIES",
           "RAW_ALLOWED", "SOURCE_COLUMNS", "CLOSURE_COLUMNS", "EVENT_COLUMNS", "SEALED_COLUMNS"]

SEAL_TS = to_ts("2026-12-01")  # D-49: first sealed second
OPEN_MAX_AGE = 4 * DAY  # the staleness limit of PriceCache.at and MarketIndex.open_mask

# D-48 core, as stored in markets.category (the Kalshi series category, lower case).
CORE_CATEGORIES = frozenset({
    "business", "climate and weather", "commodities", "companies", "economics", "elections", "financials", "health",
    "politics", "science and technology", "transportation", "world"})

# Keys of markets.raw that are copied: wording, strike terms and series metadata. Everything else is dropped,
# including result, expiration_value, settlement_value_dollars, expected_expiration_time, can_close_early,
# listing and _sealed.
RAW_ALLOWED = ("event_title", "event_sub_title", "mutually_exclusive", "tags", "frequency", "kalshi_category",
               "market_type", "yes_sub_title", "no_sub_title", "strike_type", "floor_strike", "cap_strike",
               "custom_strike")

_MARKET_SELECT = ("id", "venue", "title", "rules", "category", "open_time", "url", "token_id", "series",
                  "series_ticker", "event_ticker", "raw")
SOURCE_COLUMNS = {
    "markets": frozenset(_MARKET_SELECT),
    "prices": frozenset({"market_id", "ts", "price", "bid", "ask", "volume"}),  # volume = that day's candle only
    "kalshi_series": frozenset({"series_ticker", "scope"}),
}
# What the closure connection may read: nothing but the id and the time that goes into the ClosureOracle.
CLOSURE_COLUMNS = {"markets": frozenset({"id", "close_time"})}
# load_kalshi_events: event metadata and wording for every event, priced or not. No price, outcome or close time.
EVENT_COLUMNS = {
    "kalshi_events": frozenset({"event_ticker", "series_ticker", "title", "sub_title", "open_time", "recurring",
                                "cap_pick"}),
    "kalshi_series": frozenset({"series_ticker", "scope", "category", "tags"}),
    "markets": frozenset({"id", "title", "rules", "open_time", "event_ticker"}),
}
SEALED_COLUMNS = {"markets": frozenset({"id", "sealed"})}  # count_sealed only
_CHUNK = 500

Timestamp = Union[int, str]


class KalshiStore(MarketStore):
    """The in-memory store behind a :class:`KalshiWorld`. It has no outcomes and no close times."""

    closures = ClosureOracle({}, SEAL_TS)  # the loader replaces this

    def markets_open_at(self, as_of: int, venue: Optional[str] = None) -> list[Market]:
        """Markets opened by ``as_of``, with a price in the :data:`OPEN_MAX_AGE` before it, not closed by it."""
        q = ("SELECT * FROM markets WHERE open_time <= ? AND EXISTS (SELECT 1 FROM prices p WHERE "
             "p.market_id = markets.id AND p.ts <= ? AND p.ts >= ?)")
        args: list = [as_of, as_of, as_of - OPEN_MAX_AGE]
        if venue:
            q += " AND venue = ?"
            args.append(venue)
        return [self._row_to_market(r, True) for r in self.conn.execute(q + " ORDER BY id", args)
                if not self.closures.closed_by(r["id"], as_of)]

    def resolved_markets(self, resolved_after: Optional[int] = None, venue: Optional[str] = None) -> list[Market]:
        raise LeakError("a Kalshi world holds no outcomes; scoring code uses implied.data.kalshi_scorer")

    def outcome(self, market_id: str) -> Optional[int]:
        raise LeakError("a Kalshi world holds no outcomes; scoring code uses implied.data.kalshi_scorer")


class KalshiPriceCache(PriceCache):
    """:class:`PriceCache` that takes ``prices.price`` as it is, streamed row by row.

    kalshi.db already stores the D-49 rule price. The base class recomputes ``0.5 * (bid + ask)``, which differs
    from the stored value in the last bit on about a quarter of the rows with a book.
    """

    def __init__(self, store: MarketStore):
        self.series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cur, ts, vs = None, [], []

        def flush():
            if cur is not None and ts:
                self.series[cur] = (np.array(ts, dtype=np.int64), np.array(vs, dtype=float))

        rows = store.conn.cursor()
        rows.row_factory = None
        for mid, t, price in rows.execute("SELECT market_id, ts, price FROM prices ORDER BY market_id, ts"):
            if mid != cur:
                flush()
                cur, ts, vs = mid, [], []
            if price is not None:
                ts.append(int(t))
                vs.append(float(price))
        flush()


class KalshiMarketIndex(MarketIndex):
    """:class:`MarketIndex` whose "open at t" uses only what is known at t.

    A market is open at ``t`` when its latest price at or before ``t`` is at most :data:`OPEN_MAX_AGE` old and it
    had not closed by ``t``. The base rule uses ``close_time`` (absent here) and the market's last price ever,
    which lets a market with a gap at ``t`` and a later price take a sibling or search slot.
    """

    def __init__(self, markets: Sequence[Market], cache: PriceCache, closures: ClosureOracle):
        super().__init__(markets, cache)
        self._closed = closures.masker([m.id for m in self.markets])
        series = [cache.series[m.id][0] for m in self.markets]
        lengths = np.array([len(s) for s in series], dtype=np.int64)
        self._rank = np.arange(len(series), dtype=np.int64) << 32
        self._begin = np.cumsum(lengths) - lengths
        self._ts = np.concatenate(series)
        self._key = np.repeat(self._rank, lengths) + self._ts  # sorted: by market, then time

    def open_mask(self, t: int) -> np.ndarray:
        i = np.searchsorted(self._key, self._rank + int(t), side="right") - 1
        return (i >= self._begin) & (int(t) - self._ts[np.maximum(i, 0)] <= OPEN_MAX_AGE) & ~self._closed(t)


@dataclass
class KalshiView(View):
    """A :class:`View` that can also ask whether a market had closed, no later than ``as_of``."""

    closures: Optional[ClosureOracle] = None

    def closed_by(self, market_id: str, t: Optional[int] = None) -> bool:
        t = self.as_of if t is None else int(t)
        if t > self.as_of:
            raise LeakError(f"asked whether {market_id} had closed by {t} > as_of {self.as_of}")
        if market_id in self.hidden or (market_id == self.target_id and not self.target_visible):
            raise LeakError(f"{market_id} is hidden in this task")
        return self.closures.closed_by(market_id, t)

    def earlier(self, t: int) -> "KalshiView":
        return replace(self, as_of=min(int(t), self.as_of))


class KalshiWorld(World):
    """A :class:`World` on a sanitised copy of part of kalshi.db. Build it with :func:`load_kalshi_world`."""

    def __init__(self, store: KalshiStore, load_report: dict):
        self.store = store
        self.cache = KalshiPriceCache(store)
        self.markets = {m.id: m for m in store.all_markets()}
        self.index = self._new_index()
        self.load_report = load_report

    def _new_index(self) -> KalshiMarketIndex:
        return KalshiMarketIndex(list(self.markets.values()), self.cache, self.store.closures)

    def new_view(self, as_of: int, hidden: frozenset = frozenset(), target_id: str = "",
                 target_visible: bool = False) -> KalshiView:
        return KalshiView(self.cache, as_of, hidden, target_id, target_visible, self.store.closures)

    def deadline(self, market_id: str, as_of: int) -> KalshiDeadline:
        """The stated deadline (:mod:`implied.data.kalshi_deadlines`) and the days from ``as_of`` to it."""
        m = self.markets[market_id]
        return kalshi_deadline(m.title, m.rules, m.raw["event_ticker"], m.open_time, as_of)

    def ladder_siblings(self, target_id: str, sibs: Sequence[str]) -> tuple[list[str], Optional[str]]:
        """From strike terms and wording (:mod:`implied.forecaster.kalshi_structure`). Members of a mutually
        exclusive event are never ladder rungs."""
        return kalshi_structure.ladder_siblings(self, target_id, sibs)

    def task_bounds(self, market: Market, horizon_days: float, margin_days: float,
                    min_history_days: float) -> Optional[tuple[int, int]]:
        """From ``min_history_days`` after the first price to ``horizon + margin`` days before 00:00 UTC of the
        stated deadline day. A market without a stated deadline gets no tasks. Neither end uses the last price,
        ``close_time`` or anything else about how the market ended."""
        stated, _ = stated_deadline(market.title, market.rules, market.raw["event_ticker"], market.open_time)
        if stated is None:
            return None
        lo = int(self.cache.first_ts(market.id) + min_history_days * DAY)
        return lo, int(to_ts(stated.isoformat()) - (horizon_days + margin_days) * DAY)

    def task_open(self, market_id: str, t: int) -> bool:
        return not self.store.closures.closed_by(market_id, t)

    def cumulative_volume(self, market_id: str, t: int) -> float:
        """Contracts traded in daily candles ending at or before ``t``. (Every candle with volume has a price
        row, so the price rows carry the whole candle volume.)"""
        return float(self.store.conn.execute("SELECT total(volume) FROM prices WHERE market_id = ? AND ts <= ?",
                                             (market_id, int(t))).fetchone()[0])


# --------------------------------------------------------------------------- source reads
def _authorize(allowed, action, table, column, *_):
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if column in allowed.get(table, ()) else sqlite3.SQLITE_DENY
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _open_source(path: Union[str, Path], columns: Optional[dict] = None) -> sqlite3.Connection:
    """Read-only connection that can read only ``columns`` (default :data:`SOURCE_COLUMNS`)."""
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.set_authorizer(partial(_authorize, SOURCE_COLUMNS if columns is None else columns))
    return conn


def _read_closures(path: Union[str, Path], ids: Sequence[str]) -> ClosureOracle:
    """Closes before the seal, straight into the oracle."""
    src = _open_source(path, CLOSURE_COLUMNS)
    try:
        return ClosureOracle({mid: t for chunk in _chunks(ids) for mid, t in src.execute(
            f"SELECT id, close_time FROM markets WHERE id IN ({_marks(chunk)}) AND close_time < ?",
            [*chunk, SEAL_TS])}, SEAL_TS)
    finally:
        src.close()


def _chunks(items: Sequence[str]) -> Iterator[Sequence[str]]:
    for i in range(0, len(items), _CHUNK):
        yield items[i:i + _CHUNK]


def _marks(items: Sequence) -> str:
    return ",".join("?" * len(items))


def _priced_ids(src: sqlite3.Connection) -> list[str]:
    """Every market id with a price row: one seek per market on the (market_id, ts) index."""
    q = ("WITH RECURSIVE ids(id) AS (SELECT min(market_id) FROM prices UNION ALL "
         "SELECT (SELECT min(market_id) FROM prices WHERE market_id > ids.id) FROM ids WHERE ids.id IS NOT NULL) "
         "SELECT id FROM ids WHERE id IS NOT NULL")
    return [r[0] for r in src.execute(q)]


def _priced_between(src: sqlite3.Connection, ids: Iterable[str], lo: int, hi: int) -> list[str]:
    q = "SELECT 1 FROM prices WHERE market_id = ? AND ts >= ? AND ts <= ? AND ts < ? LIMIT 1"
    return [i for i in ids if src.execute(q, (i, lo, hi, SEAL_TS)).fetchone()]


def _clean_market(row: dict) -> Market:
    source = json.loads(row["raw"]) if row["raw"] else {}
    raw = {k: source[k] for k in RAW_ALLOWED if k in source}
    raw["series_ticker"] = row["series_ticker"]
    raw["event_ticker"] = row["event_ticker"]
    return Market(id=row["id"], venue=row["venue"], title=row["title"] or "", rules=row["rules"] or "",
                  category=row["category"] or "", open_time=row["open_time"], url=row["url"] or "",
                  token_id=row["token_id"] or "", series=row["series"] or "", raw=raw)


def _as_list(name: str, values) -> list[str]:
    if isinstance(values, str):
        raise TypeError(f"{name} takes a list of strings, not one string")
    return sorted(set(values))


@dataclass(frozen=True)
class KalshiEvent:
    """Listing-time facts of one event, for cohort selection, twins and clusters. No price, outcome or close time."""

    ticker: str
    series_ticker: str
    title: str
    sub_title: str
    category: str  # the series category, lower case
    open_time: int  # the first market of the event opened
    recurring: bool
    cap_pick: bool  # the ingest's seeded pick of one recurring event per series and close month (D-56 item 5)
    deadline: Optional[str]  # latest stated deadline over the event's markets (D-52 parser), ISO date
    market_ids: tuple  # every market of the event opened before the seal, priced or not


def load_kalshi_events(db_path: Union[str, Path]) -> tuple[list[KalshiEvent], dict]:
    """Every D-48 core, non-sports event opened before the seal, whether or not any of its markets has candles,
    and a count of what was dropped. Sorted by ticker."""
    src = _open_source(db_path, EVENT_COLUMNS)
    try:
        series = {st: (scope, (cat or "").lower(), json.loads(tags or "[]")) for st, scope, cat, tags in
                  src.execute("SELECT series_ticker, scope, category, tags FROM kalshi_series")}
        report = {"events_opened_before_seal": 0, "not_core_series": 0, "other_category": 0, "sports": 0,
                  "events_of_sports_series": 0}
        rows = {}
        for et, st, title, sub, opened, recurring, pick in src.execute(
                "SELECT event_ticker, series_ticker, title, sub_title, open_time, recurring, cap_pick "
                "FROM kalshi_events WHERE open_time < ?", (SEAL_TS,)):
            report["events_opened_before_seal"] += 1
            scope, cat, tags = series.get(st, (None, "", []))
            sporty = scope == "sports" or is_sports(Market(id="", venue="kalshi", title="", category=cat,
                                                           raw={"tags": tags}))
            report["events_of_sports_series"] += sporty
            if scope != "core":
                report["sports" if sporty else "not_core_series"] += 1
            elif cat not in CORE_CATEGORIES:
                report["other_category"] += 1
            elif sporty:
                report["sports"] += 1
            else:
                rows[et] = (st, title or "", sub or "", cat, int(opened), bool(recurring), bool(pick))
        latest: dict = {}
        ids: dict = {}
        cur = src.execute("SELECT id, title, rules, open_time, event_ticker FROM markets WHERE open_time < ?",
                          (SEAL_TS,))
        while chunk := cur.fetchmany(20_000):
            for mid, title, rules, opened, et in chunk:
                if et not in rows:
                    continue
                ids.setdefault(et, []).append(mid)
                stated, _ = stated_deadline(title or "", rules or "", et, opened)
                if stated is not None and (et not in latest or stated > latest[et]):
                    latest[et] = stated
    finally:
        src.close()
    events = [KalshiEvent(et, *rows[et], latest[et].isoformat() if et in latest else None,
                          tuple(sorted(ids.get(et, ())))) for et in sorted(rows)]
    return events, report


def count_sealed(db_path: Union[str, Path], market_ids: Iterable[str]) -> int:
    """How many of these markets are sealed (no outcome before the seal). A count only, for reporting the share of
    sealed targets: which ones they are is not returned."""
    ids = _as_list("market_ids", market_ids)
    src = _open_source(db_path, SEALED_COLUMNS)
    try:
        return sum(src.execute(f"SELECT count(*) FROM markets WHERE id IN ({_marks(c)}) AND sealed = 1",
                               list(c)).fetchone()[0] for c in _chunks(ids))
    finally:
        src.close()


def load_kalshi_world(db_path: Union[str, Path], *, categories: Optional[Iterable[str]] = None,
                      market_ids: Optional[Iterable[str]] = None, event_tickers: Optional[Iterable[str]] = None,
                      window: Optional[tuple[Timestamp, Timestamp]] = None) -> KalshiWorld:
    """Load part of kalshi.db into a :class:`KalshiWorld`. Give exactly one of the three selectors.

    :param categories: a subset of :data:`CORE_CATEGORIES` (default: all of them). Sports never load.
    :param market_ids: ``kalshi:<ticker>`` ids. Only these load, so list whole events to keep siblings.
    :param event_tickers: every market of these events.
    :param window: ``(first_as_of, last_as_of)``, dates or epoch seconds, both inclusive. Loads every market with
        a price from 4 days before the first as-of to the last one, that is every market that can be open at an
        as-of in the window. Each loaded market keeps its whole price history up to the seal, so truths at
        as-of + h are there.

    Markets must be in a core series, opened before :data:`SEAL_TS` and have a price before it.
    ``world.load_report`` counts what was loaded and what the filters dropped.
    """
    given = [n for n, v in (("market_ids", market_ids), ("event_tickers", event_tickers), ("window", window))
             if v is not None]
    if len(given) != 1:
        raise ValueError(f"give exactly one of market_ids, event_tickers, window (got {given or 'none'})")
    cats = CORE_CATEGORIES if categories is None else frozenset(c.lower() for c in _as_list("categories", categories))
    if not cats or cats - CORE_CATEGORIES:
        raise ValueError(f"categories must be a non-empty subset of the D-48 core: {sorted(cats - CORE_CATEGORIES)}")
    if window is not None:
        first, last = (to_ts(v) for v in window)
        if first is None or last is None or not first <= last < SEAL_TS:
            raise ValueError(f"window needs first <= last < 2026-12-01, got {window}")

    dropped = {"not_found": 0, "not_core_series": 0, "other_category": 0, "sports": 0, "opened_after_seal": 0,
               "no_price_before_seal": 0}
    src = _open_source(db_path)
    store = KalshiStore(":memory:")
    try:
        core = {r[0] for r in src.execute("SELECT series_ticker FROM kalshi_series WHERE scope = 'core'")}
        events = None
        if market_ids is not None:
            candidates = _as_list("market_ids", market_ids)
        else:
            candidates = _priced_ids(src)
            if window is not None:
                candidates = _priced_between(src, candidates, first - OPEN_MAX_AGE, last)
            else:
                events = set(_as_list("event_tickers", event_tickers))

        markets: dict[str, Market] = {}
        found = 0
        for chunk in _chunks(candidates):
            cur = src.execute(f"SELECT {', '.join(_MARKET_SELECT)} FROM markets WHERE id IN ({_marks(chunk)})", chunk)
            for values in cur:
                row = dict(zip(_MARKET_SELECT, values))
                if events is not None and row["event_ticker"] not in events:
                    continue
                found += 1
                if row["venue"] != "kalshi" or row["series_ticker"] not in core:
                    dropped["not_core_series"] += 1
                elif row["category"] not in cats:
                    dropped["other_category"] += 1
                elif row["open_time"] is None or row["open_time"] >= SEAL_TS:
                    dropped["opened_after_seal"] += 1
                else:
                    m = _clean_market(row)
                    if is_sports(m):  # the registered D-48 rule, on top of the series scope
                        dropped["sports"] += 1
                    else:
                        markets[m.id] = m
        if market_ids is not None:
            dropped["not_found"] = len(candidates) - found

        priced: set[str] = set()
        n_rows = 0
        for chunk in _chunks(sorted(markets)):
            cur = src.execute(
                f"SELECT market_id, ts, price, bid, ask, volume FROM prices WHERE market_id IN ({_marks(chunk)}) "
                "AND ts < ? ORDER BY market_id, ts", [*chunk, SEAL_TS])
            while rows := cur.fetchmany(20_000):
                store.conn.executemany("INSERT INTO prices VALUES (?,?,?,?,?,?)", rows)
                priced.update(r[0] for r in rows)
                n_rows += len(rows)
    finally:
        src.close()

    dropped["no_price_before_seal"] = len(markets) - len(priced)
    keep = [markets[i] for i in sorted(priced)]
    if not keep:
        raise ValueError(f"no market to load; dropped: {dropped}")
    store.upsert_markets(keep)
    store.conn.commit()
    store.closures = _read_closures(db_path, [m.id for m in keep])
    report = {"selector": given[0], "categories": sorted(cats), "markets": len(keep),
              "events": len({m.series for m in keep}), "price_rows": n_rows, "dropped": dropped}
    if events is not None:
        report["events_requested"] = len(events)
    return KalshiWorld(store, report)
