"""Live Kalshi reader for the bank: public, read-only, no key. Reuses the live log's client and scope.

``implied.live.collect`` does the fetching (``Fetcher``: polite pause, gzip, retries on 429/5xx), the scope (D-48
core categories, ``splits.is_sports``) and the D-49 price (``kalshi_rows``). This module adds what the bank needs on
top of those rows: open interest, 24 h volume, spread, the two rules fields apart, the early-close condition, the
event's settlement sources, and every event's member list (for families). Every response body can be kept byte for
byte with its SHA-256 (``collect.RawStore``), so a bank can be rebuilt offline (``ReplayFetcher``).

Stale anchors come from the public candlesticks endpoint (``GET /series/{series}/markets/{ticker}/candlesticks``),
hourly candles, the D-49 rule applied per candle by ``implied.data.sources.kalshi.rule_prices``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Iterable, Optional

from ...data.models import to_ts
from ...data.sources.kalshi import parse_candles, rule_prices
from ...live.collect import Fetcher, RawStore, kalshi_rows, kalshi_scope

__all__ = ["KALSHI_PUBLIC_URL", "MIN_INTERVAL_S", "ANCHOR_KS", "ANCHOR_PERIOD_MIN", "ANCHOR_MAX_GAP_S",
           "rows_from_page", "pull", "candle_path", "anchor_prices", "GzipRawStore", "ReplayFetcher", "make_fetcher", "PULL_FILE",
           "raw_as_of"]

KALSHI_PUBLIC_URL = "https://api.elections.kalshi.com/trade-api/v2"
MIN_INTERVAL_S = 0.3  # ~3 requests/s at most; the measured unauthenticated budget is 2.5-4 req/s (KALSHI_SCOPE K1)
ANCHOR_KS = (3, 5, 7)
_CORE_ALIAS = "financials"  # a D-48 core category; ``pull(also_categories=...)`` restores the real name
ANCHOR_PERIOD_MIN = 60  # hourly candles
ANCHOR_MAX_GAP_S = 24 * 3600  # the anchor candle must end within this long before t-k
MEMBER_KEYS = ("ticker", "status", "market_type", "strike_type", "floor_strike", "cap_strike", "yes_sub_title",
               "title")


def _f(d: dict, *names: str) -> Optional[float]:
    for n in names:
        v = d.get(n)
        if v not in (None, ""):
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest().upper()


def rows_from_page(payload: dict, scope: dict, now: int, page_name: str = "", page_sha256: str = "") -> tuple:
    """(market rows, events, counts) from one ``/events?with_nested_markets=true`` page.

    Rows are the live log's in-scope rows with a D-49 price, enriched. ``events`` maps every event ticker of the
    page whose category is in scope to its title, flags, settlement sources and member list (all binary markets,
    priced or not)."""
    base, counts = kalshi_rows(payload, scope, now)
    by_ticker, events = {}, {}
    for e in payload.get("events", []):
        st = e.get("series_ticker") or ""
        cat, tags = scope.get(st, ((e.get("category") or "").lower(), []))
        et = e.get("event_ticker") or ""
        events[et] = {"event_ticker": et, "series_ticker": st, "title": e.get("title") or "",
                      "sub_title": e.get("sub_title") or "", "mutually_exclusive": bool(e.get("mutually_exclusive")),
                      "category": cat, "tags": list(tags)[:6],
                      "settlement_sources": [{"name": s.get("name") or "", "url": s.get("url") or ""}
                                             for s in e.get("settlement_sources") or [] if isinstance(s, dict)],
                      "markets": [{k: d.get(k) for k in MEMBER_KEYS} for d in e.get("markets") or []]}
        for d in e.get("markets") or []:
            by_ticker[d.get("ticker")] = (d, e, cat, tags)
    rows = []
    for r in base:
        ticker = r["token_id"]
        d, e, cat, tags = by_ticker[ticker]
        bid, ask = r["bid"], r["ask"]
        spread = round(ask - bid, 6) if bid is not None and ask is not None else None
        source = "mid" if spread is not None and 0 <= spread <= 0.10 + 1e-9 else "last"
        et = r["event_id"]
        rows.append({
            "market_id": r["market_id"], "ticker": ticker, "event_ticker": et, "series_ticker": r["series_id"],
            "category": cat, "tags": list(tags)[:6], "title": r["title"], "market_title": d.get("title") or "",
            "yes_sub_title": d.get("yes_sub_title") or "", "no_sub_title": d.get("no_sub_title") or "",
            "rules_primary": d.get("rules_primary") or "", "rules_secondary": (d.get("rules_secondary") or "").strip(),
            "open_time": r["open_time"], "close_time": r["close_time"], "expiration_time": r["expiry_time"],
            "can_close_early": bool(d.get("can_close_early")), "early_close_condition": d.get("early_close_condition") or "",
            "event_title": e.get("title") or "", "event_sub_title": e.get("sub_title") or "",
            "mutually_exclusive": bool(e.get("mutually_exclusive")), "strike_type": d.get("strike_type"),
            "floor_strike": d.get("floor_strike"), "cap_strike": d.get("cap_strike"),
            "settlement_sources": events[et]["settlement_sources"] if et in events else [],
            "price": round(r["price"], 6), "price_source": source, "bid": bid, "ask": ask, "spread": spread,
            "last_price": r["last_price"], "volume": r["volume"] or 0.0,
            "volume_24h": _f(d, "volume_24h_fp", "volume_24h") or 0.0,
            "open_interest": _f(d, "open_interest_fp", "open_interest") or 0.0,
            "updated_time": to_ts(d.get("updated_time")), "raw_file": page_name, "raw_sha256": page_sha256})
    return rows, events, counts


def pull(fetch=None, store: Optional[RawStore] = None, now: Optional[int] = None, max_pages: int = 10_000,
         page_size: int = 200, say: Callable = print, also_categories: Iterable[str] = ()) -> tuple:
    """Every open event with nested markets. Returns (rows, events, funnel). ``store`` keeps the raw bodies.
    ``also_categories``: series categories taken in addition to the D-48 core scope (the pilot's crypto stratum,
    D-86); their rows and events keep their own category name."""
    import time as _time
    fetch = fetch or Fetcher(KALSHI_PUBLIC_URL, min_interval=MIN_INTERVAL_S)
    now = int(now if now is not None else _time.time())
    body = fetch.get("series")
    if store is not None:
        store.save("kalshi_series.json", body)
    scope = kalshi_scope(json.loads(body))
    extra = {c.lower() for c in also_categories}
    alias = {st: cat for st, (cat, _) in scope.items() if cat in extra}
    for st in alias:  # ride through the live log's D-48 filter under a core name, then get the real name back
        scope[st] = (_CORE_ALIAS, scope[st][1])
    rows, events = [], {}
    funnel = {"events": 0, "markets": 0, "out_of_scope": 0, "not_binary_or_not_open": 0, "no_price": 0, "pages": 0,
              "series_listed": len(scope)}
    cursor = None
    for page in range(1, max_pages + 1):
        body = fetch.get("events", {"status": "open", "with_nested_markets": "true", "limit": page_size,
                                    "cursor": cursor})
        name = f"kalshi_events_{page:05d}.json"
        if store is not None:
            store.save(name, body)
        payload = json.loads(body)
        if not isinstance(payload.get("events"), list) or not payload["events"] and payload.get("cursor"):
            raise RuntimeError(f"page {page} of the event list holds no events, so the download is not complete")
        r, ev, c = rows_from_page(payload, scope, now, name, _sha(body))
        for x in r:
            if x["series_ticker"] in alias:
                x["category"] = alias[x["series_ticker"]]
        for x in ev.values():
            if x["series_ticker"] in alias:
                x["category"] = alias[x["series_ticker"]]
        rows += r
        events.update(ev)
        for k, v in c.items():
            funnel[k] += v
        funnel["pages"] = page
        if page % 20 == 0:
            say(f"kalshi page {page}: {funnel['events']} events, {len(rows)} priced in-scope markets")
        cursor = payload.get("cursor")
        if not cursor or not payload.get("events"):
            break
    seen, dedup = set(), []
    for r in rows:
        if r["market_id"] not in seen:
            seen.add(r["market_id"])
            dedup.append(r)
    funnel["priced_in_scope_markets"] = len(dedup)
    return dedup, events, funnel


def candle_path(series_ticker: str, ticker: str) -> str:
    return f"series/{series_ticker}/markets/{ticker}/candlesticks"


def anchor_prices(fetch, row: dict, as_of: int, ks: Iterable[int] = ANCHOR_KS, store: Optional[RawStore] = None,
                  period_min: int = ANCHOR_PERIOD_MIN) -> dict:
    """{k: {k_days, price, ts, at_ts, source}} for each k whose anchor exists: the D-49 price of the last hourly
    candle ending at or before ``as_of - k days`` (and within ``ANCHOR_MAX_GAP_S`` of it). One request per market."""
    ks = sorted(set(int(k) for k in ks))
    start, end = as_of - (max(ks) + 1) * 86400, as_of
    body = fetch.get(candle_path(row["series_ticker"], row["ticker"]),
                     {"start_ts": start, "end_ts": end, "period_interval": period_min})
    if store is not None:
        store.save(f"candles_{row['ticker']}.json", body)
    ruled = rule_prices(parse_candles(json.loads(body)))
    out = {}
    for k in ks:
        cut = as_of - k * 86400
        before = [r for r in ruled if r.ts <= cut]
        if not before:
            continue
        last = before[-1]
        if last.price is None or cut - last.ts > ANCHOR_MAX_GAP_S:
            continue
        out[k] = {"k_days": k, "price": float(last.price), "ts": int(last.ts), "source": last.source,
                  "raw_sha256": _sha(body)}
    return out


class GzipRawStore(RawStore):
    """``collect.RawStore`` that writes each body gzipped (``<name>.gz``: a full pull is 400 MB plain, 18 MB gzipped).
    The manifest keeps ``<name>`` -> SHA-256 of the body as received (uncompressed), like the live log."""

    def save(self, name: str, body: bytes) -> str:
        (self.dir / f"{name}.gz").write_bytes(gzip.compress(body, compresslevel=6, mtime=0))
        self.manifest[name] = _sha(body)
        return self.manifest[name]


PULL_FILE = "pull.json"  # in raw/: {"as_of", "bank_id"} of the pull


def raw_as_of(raw_dir) -> Optional[int]:
    """The as_of of a saved pull: ``raw/pull.json``, or the manifest of the bank the folder belongs to (banks before
    v0.3); None if neither says."""
    for p in (Path(raw_dir) / PULL_FILE, Path(raw_dir).parent / "manifest.json"):
        if p.is_file():
            v = json.loads(p.read_text(encoding="utf-8")).get("as_of")
            if v is not None:
                return int(v)
    return None


class ReplayFetcher:
    """Serves a saved raw folder (``kalshi_series.json``, ``kalshi_events_NNNNN.json``, ``candles_<ticker>.json``,
    each plain or ``.gz``) in place of the network, so a bank can be rebuilt offline from its raw files."""

    _CANDLES = re.compile(r"^series/[^/]+/markets/([^/]+)/candlesticks$")

    def __init__(self, raw_dir):
        self.dir, self.page, self.calls = Path(raw_dir), 0, []

    def _read(self, name: str) -> Optional[bytes]:
        if (self.dir / name).exists():
            return (self.dir / name).read_bytes()
        if (self.dir / f"{name}.gz").exists():
            return gzip.decompress((self.dir / f"{name}.gz").read_bytes())
        return None

    def get(self, path: str, params: Optional[dict] = None) -> bytes:
        self.calls.append(path)
        if path == "series":
            body = self._read("kalshi_series.json")
            if body is None:
                raise RuntimeError(f"no kalshi_series.json in {self.dir}")
            return body
        if path == "events":
            self.page += 1
            body = self._read(f"kalshi_events_{self.page:05d}.json")
            return body if body is not None else b'{"events": [], "cursor": ""}'
        m = self._CANDLES.match(path)
        body = self._read(f"candles_{m.group(1)}.json") if m else None
        if body is not None:
            return body
        raise RuntimeError(f"GET {path} -> not in the raw folder {self.dir}")


def make_fetcher(raw_dir=None):
    return ReplayFetcher(raw_dir) if raw_dir else Fetcher(KALSHI_PUBLIC_URL, min_interval=MIN_INTERVAL_S)
