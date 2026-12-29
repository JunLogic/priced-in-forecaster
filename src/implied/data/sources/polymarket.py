"""Polymarket adapter (Gamma metadata + CLOB price history).

Endpoints (checked against docs.polymarket.com, October 2026):

* ``GET https://gamma-api.polymarket.com/markets`` and ``/markets/keyset``:
  market objects. Listing is cursor-based on the keyset endpoint
  (``next_cursor`` -> ``after_cursor``); the legacy offset form is also tried.
* ``GET https://clob.polymarket.com/prices-history?market=<token_id>``
  with ``startTs``, ``endTs``, ``interval`` and ``fidelity`` (minutes);
  returns ``{"history": [{"t": ..., "p": ...}]}``.

Parsing is deliberately defensive: ``outcomes``, ``outcomePrices`` and
``clobTokenIds`` may be JSON-encoded strings, and several date field spellings
exist. Only binary YES/NO markets are normalised; others are skipped.
"""

from __future__ import annotations

from typing import Iterator, Optional

from ..models import Market, PricePoint, to_ts
from .base import HttpClient, parse_float, parse_json_field

__all__ = ["parse_market", "parse_event", "parse_price_history", "PolymarketClient", "GAMMA_URL", "CLOB_URL"]

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"


def _first(d: dict, *keys):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def parse_market(d: dict) -> Optional[Market]:
    """Normalise one Gamma market object. Returns None for non-binary markets."""
    outcomes = parse_json_field(d.get("outcomes")) or ["Yes", "No"]
    if not isinstance(outcomes, list) or len(outcomes) != 2:
        return None
    labels = [str(o).strip().lower() for o in outcomes]
    yes_idx = labels.index("yes") if "yes" in labels else 0
    prices = parse_json_field(d.get("outcomePrices"))
    tokens = parse_json_field(d.get("clobTokenIds")) or []
    last = None
    if isinstance(prices, list) and len(prices) == 2:
        last = parse_float(prices[yes_idx])
    last = parse_float(d.get("lastTradePrice")) if last is None else last
    token = str(tokens[yes_idx]) if isinstance(tokens, list) and len(tokens) == 2 else ""
    closed = bool(d.get("closed"))
    outcome = None
    if closed and isinstance(prices, list) and len(prices) == 2:
        p_yes = parse_float(prices[yes_idx])
        if p_yes is not None and (p_yes >= 0.99 or p_yes <= 0.01):
            outcome = 1 if p_yes >= 0.99 else 0
    mid = str(_first(d, "id", "conditionId", "slug"))
    event = d.get("events")
    series = ""
    if isinstance(event, list) and event:
        series = str(event[0].get("slug") or event[0].get("id") or "")
    return Market(
        id=f"polymarket:{mid}",
        venue="polymarket",
        title=str(_first(d, "question", "title") or ""),
        rules=str(d.get("description") or ""),
        category=str(_first(d, "category") or ""),
        open_time=to_ts(_first(d, "startDateIso", "startDate", "createdAt")),
        close_time=to_ts(_first(d, "endDateIso", "endDate")),
        resolve_time=to_ts(_first(d, "closedTime", "umaEndDate")) if closed else None,
        outcome=outcome,
        url=f"https://polymarket.com/market/{d['slug']}" if d.get("slug") else "",
        token_id=token,
        series=series,
        last_price=last,
        bid=parse_float(d.get("bestBid")),
        ask=parse_float(d.get("bestAsk")),
        volume=parse_float(_first(d, "volumeNum", "volume", "volume24hr")),
        raw=d,
    )


_SKIP_TAGS = {"all", "featured", "hide from new", "recurring", "trending", "breaking news", "new"}


def parse_event(e: dict, max_markets: Optional[int] = None, keep_raw: bool = False) -> list[Market]:
    """Normalise a Gamma *event* into its binary markets.

    Events group sibling markets (date ladders such as "by November 30" / "by
    December 31", threshold ladders, candidate fields), which is exactly the
    structure the forecaster needs. Every market gets ``series`` = event slug and
    a category taken from the event's first substantive tag.
    """
    tags = [str(t.get("label", "")).strip() for t in e.get("tags") or [] if isinstance(t, dict)]
    cat = next((t.lower() for t in tags if t and t.lower() not in _SKIP_TAGS), "")
    slug = str(e.get("slug") or e.get("id") or "")
    out = []
    markets = e.get("markets") or []
    if max_markets is not None and len(markets) > max_markets:
        markets = sorted(markets, key=lambda m: -(parse_float(m.get("volumeNum")) or 0.0))[:max_markets]
    for d in markets:
        m = parse_market({**d, "events": [{"slug": slug}]})
        if m is None:
            continue
        m.category = m.category or cat
        m.raw = d if keep_raw else {"event_title": e.get("title", ""), "groupItemTitle": d.get("groupItemTitle", ""),
                                     "negRisk": bool(e.get("negRisk")), "tags": tags[:6]}
        out.append(m)
    return out


def parse_price_history(market_id: str, payload: dict) -> list[PricePoint]:
    hist = payload.get("history", []) if isinstance(payload, dict) else []
    out = []
    for h in hist:
        t, p = h.get("t"), parse_float(h.get("p"))
        if t is not None and p is not None:
            out.append(PricePoint(market_id=market_id, ts=int(t), price=p))
    return out


class PolymarketClient:
    def __init__(self, gamma_url: str = GAMMA_URL, clob_url: str = CLOB_URL):
        self.gamma = HttpClient(gamma_url)
        self.clob = HttpClient(clob_url)

    def iter_markets(self, closed: Optional[bool] = None, limit: int = 1000, page_size: int = 100) -> Iterator[Market]:
        """Yield binary markets, trying the keyset (cursor) endpoint, then legacy offsets."""
        params = {"limit": page_size}
        if closed is not None:
            params["closed"] = "true" if closed else "false"
        n = 0
        try:
            cursor = None
            while n < limit:
                payload = self.gamma.get("markets/keyset", {**params, "after_cursor": cursor})
                if isinstance(payload, dict):
                    items = payload.get("data") or payload.get("markets") or []
                else:
                    items = payload or []
                for d in items:
                    m = parse_market(d)
                    if m:
                        n += 1
                        yield m
                        if n >= limit:
                            return
                cursor = payload.get("next_cursor") if isinstance(payload, dict) else None
                if not cursor or not items:
                    return
        except Exception:
            if n:
                return
        offset = 0
        while n < limit:
            items = self.gamma.get("markets", {**params, "offset": offset})
            if not items:
                return
            for d in items:
                m = parse_market(d)
                if m:
                    n += 1
                    yield m
                    if n >= limit:
                        return
            offset += len(items)

    def iter_events(self, closed: Optional[bool] = None, end_date_min: Optional[str] = None,
                    end_date_max: Optional[str] = None, limit: int = 500, page_size: int = 100,
                    order: str = "volume") -> Iterator[dict]:
        """Yield raw event objects (with nested markets), highest volume first by default."""
        params = {"limit": page_size, "order": order, "ascending": "false",
                  "end_date_min": end_date_min, "end_date_max": end_date_max}
        if closed is not None:
            params["closed"] = "true" if closed else "false"
        offset, n = 0, 0
        while n < limit:
            items = self.gamma.get("events", {**params, "offset": offset})
            if not items:
                return
            for e in items:
                yield e
                n += 1
                if n >= limit:
                    return
            offset += len(items)

    def price_history(self, market: Market, start: Optional[int] = None, end: Optional[int] = None, fidelity: int = 1440) -> list[PricePoint]:
        if not market.token_id:
            return []
        params = {"market": market.token_id, "fidelity": fidelity}
        if start is None and end is None:
            params["interval"] = "max"
        else:
            params.update({"startTs": start, "endTs": end})
        return parse_price_history(market.id, self.clob.get("prices-history", params))
