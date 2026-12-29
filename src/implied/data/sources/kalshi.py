"""Kalshi adapter (public market data, no authentication).

Endpoints (checked against docs.kalshi.com, 2026-12-03):

* Base ``https://external-api.kalshi.com/trade-api/v2`` (``api.elections.kalshi.com``
  also supported).
* ``GET /historical/cutoff``: ``market_settled_ts`` etc. Markets settled before
  ``market_settled_ts`` are served only by ``/historical/markets`` and
  ``/historical/markets/{ticker}/candlesticks``; the cutoff moves forward over time,
  so read it at run time and route each market (:func:`route_of`).
* ``GET /events`` (``series_ticker``, ``status``, ``min_close_ts``, limit <= 200):
  every event, including those whose markets are historical. Carries
  ``mutually_exclusive``. There is no ``/historical/events``.
* ``GET /markets`` (``series_ticker``, ``event_ticker``, ``min_close_ts``, ``status``,
  ``mve_filter``, limit <= 1000) and ``GET /historical/markets`` (``series_ticker``,
  ``event_ticker``, ``mve_filter``; no timestamp filters).
* Candles: live ``GET /series/{series}/markets/{ticker}/candlesticks`` and batch
  ``GET /markets/candlesticks`` (``market_tickers`` <= 100, <= 10,000 periods in all);
  historical ``GET /historical/markets/{ticker}/candlesticks``. ``period_interval`` in
  {1, 60, 1440}; <= 5,000 periods per single-market request.

Number formats. Market objects carry fixed-point dollar strings (``yes_bid_dollars``)
and fractional contract counts (``volume_fp``). **Live candles** use ``close_dollars``,
``volume_fp``, ``open_interest_fp``. **Historical candles** use ``close``, ``volume``,
``open_interest`` but the values are *dollar strings* ("0.0200"), not cents. Very old
payloads used integer cents; :func:`dollars` treats a JSON integer as cents and a string
or float as dollars.

Price rule (D-49), :func:`rule_price`: mid of yes bid/ask when both sides exist and the
spread is <= 10c; else the last trade if it is <= 7 days old; else no price. A yes bid of
0 or a yes ask of 1 is an empty side, not a quote. The result is clipped to the D-8 tick
floor [0.01, 0.99] (Kalshi's 1c tick; deci-cent markets quote in 0.1c and are censored the
same way).

Grouping. ``Market.series`` is the **event ticker** (pm.db's ``series`` is the Polymarket
event); the Kalshi series ticker stays in ``raw['series_ticker']``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Optional

from ..models import Market, PricePoint, to_ts
from .base import HttpClient, parse_float

__all__ = ["parse_market", "parse_event", "parse_candles", "parse_candlesticks", "rule_price", "rule_prices",
           "dollars", "route_of", "Candle", "RuledPrice", "KalshiClient", "KALSHI_URL", "DEFAULT_RPS",
           "SPREAD_MAX", "STALE_MAX_S", "TICK_FLOOR", "FINAL_STATUSES"]

KALSHI_URL = "https://external-api.kalshi.com/trade-api/v2"
DEFAULT_RPS = 2.5  # measured unauthenticated budget (KALSHI_SCOPE K1): 2.5 req/s drew no 429s, ~4 req/s drew 16%
SPREAD_MAX = 0.10
STALE_MAX_S = 7 * 86400
TICK_FLOOR = 0.01
FINAL_STATUSES = frozenset({"settled", "finalized", "determined"})


def dollars(v: Any) -> Optional[float]:
    """Parse a Kalshi price: JSON int = legacy cents; string/float = dollars."""
    if v is None or v == "" or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v / 100.0
    return parse_float(v)


def _field(d: Optional[dict], name: str) -> Optional[float]:
    """``name_dollars`` (live) else ``name`` (historical dollar string or legacy int cents)."""
    d = d or {}
    v = d.get(f"{name}_dollars")
    if v not in (None, ""):
        return parse_float(v)
    return dollars(d.get(name))


def _num(d: dict, *names: str) -> Optional[float]:
    for n in names:
        v = parse_float(d.get(n))
        if v is not None:
            return v
    return None


def _empty_side(bid: Optional[float], ask: Optional[float]) -> tuple[Optional[float], Optional[float]]:
    """Bid 0 / ask 1 mean nobody is quoting that side."""
    if bid is not None and bid <= 0.0:
        bid = None
    if ask is not None and ask >= 1.0:
        ask = None
    return bid, ask


def parse_market(d: dict, category: str = "", series_ticker: Optional[str] = None) -> Market:
    result = str(d.get("result") or "").lower()
    outcome = 1 if result == "yes" else 0 if result == "no" else None
    title = d.get("title") or ""
    sub = d.get("yes_sub_title") or d.get("subtitle") or ""
    if sub and sub not in title:
        title = f"{title} — {sub}" if title else sub
    rules = " ".join(x for x in [d.get("rules_primary"), d.get("rules_secondary")] if x)
    ticker = d.get("ticker", "")
    event = d.get("event_ticker") or ""
    sticker = series_ticker or d.get("series_ticker") or (event.split("-")[0] if event else "")
    bid, ask = _empty_side(_field(d, "yes_bid"), _field(d, "yes_ask"))
    raw = dict(d)
    raw.setdefault("series_ticker", sticker)
    return Market(
        id=f"kalshi:{ticker}",
        venue="kalshi",
        title=title,
        rules=rules,
        category=str(category or d.get("category") or "").lower(),
        open_time=to_ts(d.get("open_time")),
        close_time=to_ts(d.get("close_time")),
        resolve_time=to_ts(d.get("settlement_ts") or d.get("expiration_time")) if outcome is not None else None,
        outcome=outcome,
        url=f"https://kalshi.com/markets/{sticker.lower()}" if sticker else "",
        token_id=ticker,
        series=event or sticker,
        last_price=_field(d, "last_price"),
        bid=bid,
        ask=ask,
        volume=_num(d, "volume_fp", "volume"),
        raw=raw,
    )


def parse_event(e: dict) -> dict:
    """The event fields an ingest keeps (``mutually_exclusive`` marks partitions)."""
    return {
        "event_ticker": e.get("event_ticker") or "",
        "series_ticker": e.get("series_ticker") or "",
        "title": e.get("title") or "",
        "sub_title": e.get("sub_title") or "",
        "category": e.get("category") or "",
        "mutually_exclusive": bool(e.get("mutually_exclusive")),
        "strike_date": to_ts(e.get("strike_date")),
        "strike_period": e.get("strike_period") or "",
    }


@dataclass
class Candle:
    """One normalised candle. ``bid``/``ask`` are None for an empty side; ``last`` is that period's
    last trade (None when nothing traded)."""
    ts: int
    bid: Optional[float]
    ask: Optional[float]
    last: Optional[float]
    volume: Optional[float]
    open_interest: Optional[float]


def parse_candles(payload: Any) -> list[Candle]:
    """Live (``*_dollars``/``*_fp``) and historical (dollar strings) candles, sorted by ts."""
    items = payload.get("candlesticks", []) if isinstance(payload, dict) else (payload or [])
    out = []
    for c in items:
        ts = c.get("end_period_ts")
        if ts is None:
            continue
        bid, ask = _empty_side(_field(c.get("yes_bid"), "close"), _field(c.get("yes_ask"), "close"))
        out.append(Candle(ts=int(ts), bid=bid, ask=ask, last=_field(c.get("price"), "close"),
                          volume=_num(c, "volume_fp", "volume"), open_interest=_num(c, "open_interest_fp", "open_interest")))
    out.sort(key=lambda x: x.ts)
    return out


@dataclass
class RuledPrice:
    ts: int
    price: Optional[float]  # after the rule and the tick-floor clip; None = missing
    raw_price: Optional[float]  # before the clip
    source: str  # "mid" | "last" | "last_carried" | "none"
    last_trade_ts: Optional[int]


def _clip(x: float) -> float:
    return min(max(x, TICK_FLOOR), 1.0 - TICK_FLOOR)


def rule_price(c: Candle, last_trade: Optional[tuple[int, float]]) -> RuledPrice:
    """D-49 price for one candle, given the latest trade (ts, price) at or before it."""
    if c.bid is not None and c.ask is not None and c.ask >= c.bid and round(c.ask - c.bid, 6) <= SPREAD_MAX:
        v = round(0.5 * (c.bid + c.ask), 6)  # finest Kalshi tick is 0.001, so 6 dp is exact
        return RuledPrice(c.ts, _clip(v), v, "mid", last_trade[0] if last_trade else None)
    if last_trade is not None and c.ts - last_trade[0] <= STALE_MAX_S:
        src = "last" if last_trade[0] == c.ts else "last_carried"
        return RuledPrice(c.ts, _clip(last_trade[1]), last_trade[1], src, last_trade[0])
    return RuledPrice(c.ts, None, None, "none", last_trade[0] if last_trade else None)


def rule_prices(candles: Iterable[Candle]) -> list[RuledPrice]:
    out, last = [], None
    for c in sorted(candles, key=lambda x: x.ts):
        if c.last is not None:
            last = (c.ts, c.last)
        out.append(rule_price(c, last))
    return out


def parse_candlesticks(market_id: str, payload: Any) -> list[PricePoint]:
    """Daily ``prices`` rows under the D-49 rule. Days with no rule price are dropped.

    ``bid``/``ask`` are set only when the rule used the mid and the clip did not move it,
    so readers that prefer the book mid (``PricePoint.mid``, ``forecaster.world.PriceCache``)
    see exactly ``price``. The full book is kept by the ingest in a side table.
    """
    candles = parse_candles(payload)
    out = []
    for c, r in zip(candles, rule_prices(candles)):
        if r.price is None:
            continue
        book = r.source == "mid" and r.price == r.raw_price
        out.append(PricePoint(market_id=market_id, ts=r.ts, price=r.price, bid=c.bid if book else None,
                              ask=c.ask if book else None, volume=c.volume))
    return out


def route_of(m: dict, cutoff_ts: Optional[int]) -> str:
    """"historical" if the market settled before the cutoff, else "live"."""
    if cutoff_ts is None:
        return "live"
    status = str(m.get("status") or "").lower()
    settle = to_ts(m.get("settlement_ts"))
    if status in FINAL_STATUSES and settle is not None and settle < cutoff_ts:
        return "historical"
    return "live"


class KalshiClient:
    def __init__(self, base_url: str = KALSHI_URL, rps: float = DEFAULT_RPS, retries: int = 5):
        self.http = HttpClient(base_url, min_interval=1.0 / rps, retries=retries)
        self._cutoff: Optional[tuple[float, int]] = None

    # ------------------------------------------------------------------ routing
    def cutoff(self, max_age_s: float = 3600.0) -> int:
        """``market_settled_ts`` from /historical/cutoff, cached for ``max_age_s``."""
        if self._cutoff is None or time.time() - self._cutoff[0] > max_age_s:
            ts = to_ts(self.http.get("historical/cutoff").get("market_settled_ts"))
            if ts is None:
                raise ValueError("historical/cutoff returned no market_settled_ts")
            self._cutoff = (time.time(), ts)
        return self._cutoff[1]

    # ----------------------------------------------------------------- listings
    def _pages(self, path: str, key: str, params: dict, limit: Optional[int]) -> Iterator[dict]:
        cursor, n, seen = None, 0, set()
        while True:
            payload = self.http.get(path, {**params, "cursor": cursor})
            items = payload.get(key) or []
            for d in items:
                yield d
                n += 1
                if limit is not None and n >= limit:
                    return
            cursor = payload.get("cursor")
            if not cursor or not items or cursor in seen:
                return
            seen.add(cursor)

    def iter_events(self, series_ticker: Optional[str] = None, status: Optional[str] = None,
                    min_close_ts: Optional[int] = None, limit: Optional[int] = None) -> Iterator[dict]:
        yield from self._pages("events", "events", {"limit": 200, "series_ticker": series_ticker, "status": status,
                                                    "min_close_ts": min_close_ts}, limit)

    def iter_market_dicts(self, status: Optional[str] = None, limit: Optional[int] = 1000, page_size: int = 1000,
                          series_ticker: Optional[str] = None, event_ticker: Optional[str] = None,
                          min_close_ts: Optional[int] = None, historical: bool = False,
                          mve_filter: Optional[str] = "exclude") -> Iterator[dict]:
        if historical:
            # /historical/markets takes no status/timestamp filters and only one of series_ticker, event_ticker,
            # mve_filter ("filters are mutually exclusive"; series_ticker + mve_filter is a 400). With a ticker
            # filter, multivariate markets are dropped here by mve_collection_ticker instead.
            ticker_filter = series_ticker or event_ticker
            params = {"limit": min(page_size, 1000), "series_ticker": series_ticker, "event_ticker": event_ticker,
                      "mve_filter": None if ticker_filter else mve_filter}
            for d in self._pages("historical/markets", "markets", params, limit):
                if ticker_filter and mve_filter == "exclude" and d.get("mve_collection_ticker"):
                    continue
                yield d
        else:
            params = {"limit": min(page_size, 1000), "status": status, "series_ticker": series_ticker,
                      "event_ticker": event_ticker, "min_close_ts": min_close_ts, "mve_filter": mve_filter}
            yield from self._pages("markets", "markets", params, limit)

    def iter_markets(self, status: Optional[str] = None, limit: int = 1000, page_size: int = 1000,
                     series_ticker: Optional[str] = None, historical: bool = False,
                     mve_filter: Optional[str] = "exclude", **kw) -> Iterator[Market]:
        for d in self.iter_market_dicts(status=status, limit=limit, page_size=page_size, series_ticker=series_ticker,
                                        historical=historical, mve_filter=mve_filter, **kw):
            yield parse_market(d)

    # ------------------------------------------------------------------ candles
    def candle_payload(self, ticker: str, series_ticker: str, start: int, end: int, period: int = 1440,
                       historical: bool = False) -> dict:
        path = (f"historical/markets/{ticker}/candlesticks" if historical
                else f"series/{series_ticker}/markets/{ticker}/candlesticks")
        return self.http.get(path, {"start_ts": start, "end_ts": end, "period_interval": period})

    def batch_candle_payload(self, tickers: list[str], start: int, end: int, period: int = 1440) -> dict:
        """Live markets only: <= 100 tickers and <= 10,000 periods in total."""
        if len(tickers) > 100:
            raise ValueError("batch candlesticks take at most 100 tickers")
        if len(tickers) * ((end - start) // (period * 60) + 1) > 10_000:
            raise ValueError("batch candlesticks take at most 10,000 periods in total")
        return self.http.get("markets/candlesticks", {"market_tickers": ",".join(tickers), "start_ts": start,
                                                      "end_ts": end, "period_interval": period})

    def candlesticks(self, market: Market, start: int, end: int, period: int = 1440,
                     historical: Optional[bool] = None) -> list[PricePoint]:
        """D-49 daily prices for one market. ``historical=None`` routes by the live cutoff."""
        if historical is None:
            historical = route_of(market.raw or {}, self.cutoff()) == "historical"
        sticker = (market.raw or {}).get("series_ticker") or market.token_id.split("-")[0]
        payload = self.candle_payload(market.token_id, sticker, start, end, period, historical)
        return parse_candlesticks(market.id, payload)
