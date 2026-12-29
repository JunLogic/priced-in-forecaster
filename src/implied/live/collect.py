"""Collector: open non-sports markets from the public Kalshi and Polymarket APIs, stored as one immutable snapshot.

Only public market data is read (no key, no account). Every response body is written byte for byte under
``live_raw/<snapshot_id>/`` and hashed (SHA-256); the manifest of those hashes goes into the snapshot row. A venue
that cannot be reached is recorded as such in ``snapshots.venues``; it never stops the other venue.

Scope is D-48/D-61: Kalshi markets whose series category is in ``kalshi_world.CORE_CATEGORIES`` and that
``splits.is_sports`` does not flag; Polymarket markets that ``splits.is_sports`` does not flag. Prices follow the
D-49 rule (mid of bid and ask when both exist and the spread is at most 10 cents, else the last trade if it is at most
seven days old), clipped to [0.01, 0.99].
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from ..data.kalshi_world import CORE_CATEGORIES
from ..data.models import Market, to_ts
from ..data.sources import polymarket as pm_src
from ..data.sources.base import decode_body, parse_float
from ..data.sources.kalshi import KALSHI_URL, parse_market as kalshi_parse
from ..forecaster.splits import is_sports

USER_AGENT = "implied-research/0.1 (public read-only market snapshot)"
SPREAD_MAX, STALE_DAYS, CLIP = 0.10, 7, (0.01, 0.99)
KALSHI_RAW_KEYS = ("event_ticker", "series_ticker", "mutually_exclusive", "strike_type", "floor_strike", "cap_strike",
                   "custom_strike", "yes_sub_title", "no_sub_title", "market_type", "event_title", "event_sub_title")


# ------------------------------------------------------------------ HTTP (bytes in, bytes out)
POLYMARKET_LIVE_FROM = datetime(2027, 1, 4, 0, 0, tzinfo=timezone.utc)      # D-77, D-85.2


class LiveReadRefused(RuntimeError):
    """A live Polymarket read before ``POLYMARKET_LIVE_FROM``."""


def refuse_early_polymarket(url: str) -> None:
    """D-85.2: no live Polymarket read before the G3 pull. Asked by every ``Fetcher.get``; the time is the computer's clock."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
    if (host == "polymarket.com" or host.endswith(".polymarket.com")) and time.time() < POLYMARKET_LIVE_FROM.timestamp():
        raise LiveReadRefused(f"no live Polymarket read before {POLYMARKET_LIVE_FROM:%Y-%m-%d %H:%M} UTC (D-85.2)")


class Fetcher:
    """GET with a polite pause, gzip and retries; returns the raw body bytes (what gets hashed and stored)."""

    def __init__(self, base_url: str, min_interval: float = 0.3, retries: int = 3, timeout: float = 90.0,
                 user_agent: str = USER_AGENT):
        self.user_agent = user_agent
        self.base, self.min_interval, self.retries, self.timeout, self._last = base_url.rstrip("/"), min_interval, retries, timeout, 0.0

    def get(self, path: str, params: Optional[dict] = None) -> bytes:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        url = f"{self.base}/{path.lstrip('/')}" + (("?" + urllib.parse.urlencode(params)) if params else "")
        refuse_early_polymarket(url)
        delay = 1.0
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent, "Accept": "application/json",
                                                       "Accept-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:  # certificate checks stay on
                    body, enc = r.read(), r.headers.get("Content-Encoding", "")
                return gzip.decompress(body) if ("gzip" in enc.lower() or body[:2] == b"\x1f\x8b") else body
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise RuntimeError(f"GET {url} -> {e.code}") from e
            except urllib.error.URLError as e:
                if attempt < self.retries and not _is_tls(e):
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise RuntimeError(f"GET {url} failed: {e.reason}") from e
        raise RuntimeError(f"GET {url} failed after retries")


def _is_tls(e) -> bool:
    import ssl
    return isinstance(getattr(e, "reason", None), ssl.SSLError)


class RawStore:
    """``live_raw/<snapshot_id>/``: every response body as received, with its SHA-256 in ``manifest``."""

    def __init__(self, root, snapshot_id: str):
        self.dir = Path(root) / snapshot_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.manifest: dict = {}

    def save(self, name: str, body: bytes) -> str:
        path = self.dir / name
        path.write_bytes(body)
        self.manifest[name] = hashlib.sha256(body).hexdigest().upper()
        return self.manifest[name]

    def manifest_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest().upper()


# ------------------------------------------------------------------ prices
def rule_price(bid, ask, last, last_age_days: Optional[float]) -> Optional[float]:
    """D-49: mid of bid/ask when both exist and spread <= 10c, else last trade if <= 7 days old, else None."""
    p = None
    if bid is not None and ask is not None and ask >= bid and ask - bid <= SPREAD_MAX + 1e-9:
        p = 0.5 * (bid + ask)
    elif last is not None and last_age_days is not None and last_age_days <= STALE_DAYS:
        p = last
    return None if p is None else min(max(p, CLIP[0]), CLIP[1])


def _age_days(ts: Optional[int], now: int) -> Optional[float]:
    return None if ts is None else (now - ts) / 86400.0


# ------------------------------------------------------------------ Kalshi
def kalshi_scope(series_payload: dict) -> dict:
    """{series_ticker: (category lower case, tags)} of every series the API lists."""
    return {s["ticker"]: ((s.get("category") or "").lower(), list(s.get("tags") or []))
            for s in series_payload.get("series", []) if s.get("ticker")}


def kalshi_rows(events_payload: dict, scope: dict, now: int) -> tuple[list, dict]:
    """(snapshot_markets rows, counts) from one /events page with nested markets."""
    rows, counts = [], {"events": 0, "markets": 0, "out_of_scope": 0, "not_binary_or_not_open": 0, "no_price": 0}
    for e in events_payload.get("events", []):
        counts["events"] += 1
        st = e.get("series_ticker") or ""
        cat, tags = scope.get(st, ((e.get("category") or "").lower(), []))
        for d in e.get("markets") or []:
            counts["markets"] += 1
            if d.get("market_type", "binary") != "binary" or d.get("status") not in ("active", "open"):
                counts["not_binary_or_not_open"] += 1
                continue
            probe = Market(id="", venue="kalshi", title="", category=cat, raw={"tags": tags})
            if cat not in CORE_CATEGORIES or is_sports(probe):
                counts["out_of_scope"] += 1
                continue
            m = kalshi_parse({**d, "series_ticker": st})
            raw = {k: d.get(k) for k in KALSHI_RAW_KEYS if d.get(k) is not None}
            raw.update(event_ticker=d.get("event_ticker") or e.get("event_ticker"), series_ticker=st,
                       event_title=e.get("title") or "", event_sub_title=e.get("sub_title") or "",
                       mutually_exclusive=bool(e.get("mutually_exclusive")), tags=tags[:6], kalshi_category=cat)
            updated = to_ts(d.get("updated_time"))
            price = rule_price(m.bid, m.ask, m.last_price, _age_days(updated, now))
            if price is None:
                counts["no_price"] += 1
                continue
            rows.append({"market_id": m.id, "venue": "kalshi", "event_id": raw["event_ticker"], "series_id": st,
                         "title": m.title, "rules": m.rules, "category": cat, "open_time": m.open_time,
                         "close_time": m.close_time, "expiry_time": to_ts(d.get("latest_expiration_time")
                                                                         or d.get("expected_expiration_time")),
                         "price": price, "bid": m.bid, "ask": m.ask, "last_price": m.last_price, "volume": m.volume,
                         "token_id": m.token_id, "raw": json.dumps(raw, sort_keys=True, ensure_ascii=False)})
    return rows, counts


def collect_kalshi(store: RawStore, now: int, fetch: Optional[Fetcher] = None, max_pages: int = 10_000,
                   page_size: int = 200, say: Callable = print) -> tuple[list, dict]:
    fetch = fetch or Fetcher(KALSHI_URL, min_interval=0.2)
    scope = kalshi_scope(json.loads(_save(store, "kalshi_series.json", fetch.get("series"))))
    rows, total = [], {"events": 0, "markets": 0, "out_of_scope": 0, "not_binary_or_not_open": 0, "no_price": 0,
                       "pages": 0, "series_listed": len(scope)}
    cursor = None
    for page in range(1, max_pages + 1):
        body = fetch.get("events", {"status": "open", "with_nested_markets": "true", "limit": page_size,
                                    "cursor": cursor})
        _save(store, f"kalshi_events_{page:05d}.json", body)
        payload = json.loads(body)
        r, c = kalshi_rows(payload, scope, now)
        rows += r
        for k, v in c.items():
            total[k] += v
        total["pages"] = page
        if page % 25 == 0:
            say(f"kalshi page {page}: {total['events']} events, {len(rows)} in scope")
        cursor = payload.get("cursor")
        if not cursor or not payload.get("events"):
            break
    seen, dedup = set(), []
    for r in rows:  # a market listed twice across pages keeps its first row
        if r["market_id"] not in seen:
            seen.add(r["market_id"])
            dedup.append(r)
    total["in_scope_markets"] = len(dedup)
    return dedup, total


def _save(store: RawStore, name: str, body: bytes) -> bytes:
    store.save(name, body)
    return body


# ------------------------------------------------------------------ Polymarket
def polymarket_rows(events: list, now: int) -> tuple[list, dict]:
    rows, counts = [], {"events": 0, "markets": 0, "out_of_scope": 0, "not_binary": 0, "no_price": 0, "closed": 0}
    for e in events:
        counts["events"] += 1
        parsed = pm_src.parse_event(e, keep_raw=False)
        counts["not_binary"] += len(e.get("markets") or []) - len(parsed)
        for m, d in zip(parsed, [x for x in (e.get("markets") or []) if pm_src.parse_market(x) is not None]):
            counts["markets"] += 1
            if d.get("closed") or d.get("active") is False:
                counts["closed"] += 1
                continue
            if is_sports(m):
                counts["out_of_scope"] += 1
                continue
            bid, ask = parse_float(d.get("bestBid")), parse_float(d.get("bestAsk"))
            last = m.last_price if m.last_price is not None else parse_float(d.get("lastTradePrice"))
            price = rule_price(bid, ask, last, 0.0 if last is not None else None)
            if price is None:
                counts["no_price"] += 1
                continue
            raw = {"event_title": e.get("title") or "", "tags": m.raw.get("tags", []), "groupItemTitle":
                   d.get("groupItemTitle", ""), "negRisk": bool(e.get("negRisk")), "slug": d.get("slug", "")}
            rows.append({"market_id": m.id, "venue": "polymarket", "event_id": m.series, "series_id": m.series,
                         "title": m.title, "rules": m.rules, "category": m.category, "open_time": m.open_time,
                         "close_time": m.close_time, "expiry_time": m.close_time, "price": price, "bid": bid,
                         "ask": ask, "last_price": last, "volume": m.volume, "token_id": m.token_id,
                         "raw": json.dumps(raw, sort_keys=True, ensure_ascii=False)})
    return rows, counts


def collect_polymarket(store: RawStore, now: int, fetch: Optional[Fetcher] = None, max_pages: int = 400,
                       page_size: int = 100, say: Callable = print) -> tuple[list, dict]:
    fetch = fetch or Fetcher(pm_src.GAMMA_URL, min_interval=0.4)
    rows, total = [], {"events": 0, "markets": 0, "out_of_scope": 0, "not_binary": 0, "no_price": 0, "closed": 0,
                       "pages": 0}
    for page in range(1, max_pages + 1):
        body = fetch.get("events", {"closed": "false", "active": "true", "limit": page_size,
                                    "offset": (page - 1) * page_size, "order": "volume", "ascending": "false"})
        _save(store, f"polymarket_events_{page:05d}.json", body)
        events = json.loads(body)
        if not isinstance(events, list) or not events:
            break
        r, c = polymarket_rows(events, now)
        rows += r
        for k, v in c.items():
            total[k] += v
        total["pages"] = page
        if page % 25 == 0:
            say(f"polymarket page {page}: {total['events']} events, {len(rows)} in scope")
    seen, dedup = set(), []
    for r in rows:
        if r["market_id"] not in seen:
            seen.add(r["market_id"])
            dedup.append(r)
    total["in_scope_markets"] = len(dedup)
    return dedup, total


# ------------------------------------------------------------------ one snapshot
def snapshot_id_for(now: datetime) -> str:
    return now.strftime("%Y%m%dT%H%M%SZ")


def take_snapshot(raw_root, now: Optional[datetime] = None, fetchers: Optional[dict] = None, venues=("kalshi", "polymarket"),
                  max_pages: Optional[dict] = None, say: Callable = print) -> tuple[dict, list]:
    """Collect every venue; returns (snapshot row, market rows). Nothing is written to a database here."""
    now = now or datetime.now(timezone.utc)
    sid, ts = snapshot_id_for(now), int(now.timestamp())
    store = RawStore(raw_root, sid)
    fetchers, max_pages = fetchers or {}, max_pages or {}
    rows, status = [], {}
    for venue, fn in (("kalshi", collect_kalshi), ("polymarket", collect_polymarket)):
        if venue not in venues:
            status[venue] = {"status": "skipped"}
            continue
        try:
            kw = {"max_pages": max_pages[venue]} if venue in max_pages else {}
            r, counts = fn(store, ts, fetchers.get(venue), say=say, **kw)
            rows += r
            status[venue] = {"status": "ok", **counts}
        except Exception as e:  # recorded; the other venue still goes in
            status[venue] = {"status": "unreachable", "error": str(e)[:400]}
            say(f"{venue}: {status[venue]}")
    snap = {"snapshot_id": sid, "created_utc": now.isoformat(), "as_of": ts, "venues": json.dumps(status, sort_keys=True),
            "raw_manifest": json.dumps(store.manifest, sort_keys=True), "manifest_sha256": store.manifest_sha256(),
            "code_version": None}
    return snap, rows
