"""``implied sync``: pull active markets into ``live.db`` (D-16).

Polymarket: active events by volume from the public Gamma API (existing adapter), binary
markets above a volume floor. Each market's metadata is upserted (``listed_at``,
``updated_at``, ``liquidity``, ``volume24hr``, event id/title kept in ``raw``) and one
price row per sync is written at the sync time (rounded to the minute) with bid/ask/last,
so re-running within a minute is a no-op and later runs add a snapshot, never duplicates.

Kalshi (optional, ``--kalshi-pages N``): open markets through the existing adapter with
``mve_filter=exclude`` (otherwise the listing is all multivariate parlays), volume floor.

The store is never deleted or overwritten; ``live.db`` is created if missing.
"""

from __future__ import annotations

import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from ..data.models import Market, PricePoint, to_ts
from ..data.sources.base import parse_float
from ..data.sources.polymarket import PolymarketClient, parse_market
from ..data.store import MarketStore
from .offline import OfflineError, offline_enabled

__all__ = ["sync_live", "polymarket_event_markets", "record_snapshot"]

_SKIP_TAGS = {"all", "featured", "hide from new", "recurring", "trending", "breaking news", "new"}


def backup_history(path):
    """Preserve the historical store before an online sync."""
    if not path or not Path(path).is_file():
        return
    source = Path(path)
    folder = source.parent / "backups"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    target = folder / f"pm-{stamp}.db"
    if target.exists():
        target = folder / f"pm-{stamp}-{time.time_ns()}.db"
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    if target.stat().st_size != source.stat().st_size:
        raise OSError(f"Incomplete historical backup: {target}")


def _meta_table(store: MarketStore) -> None:
    store.conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    store.conn.commit()


def polymarket_event_markets(e: dict, min_volume: float) -> list[tuple[Market, dict]]:
    """Binary markets of one Gamma event with the live fields the app needs."""
    tags = [str(t.get("label", "")).strip() for t in e.get("tags") or [] if isinstance(t, dict)]
    cat = next((t.lower() for t in tags if t and t.lower() not in _SKIP_TAGS), "")
    slug = str(e.get("slug") or e.get("id") or "")
    out = []
    for d in e.get("markets") or []:
        if d.get("closed") or d.get("active") is False:
            continue
        m = parse_market({**d, "events": [{"slug": slug}]})
        if m is None or not m.token_id or (m.volume or 0) < min_volume:
            continue
        m.category = m.category or cat
        m.outcome = None  # live markets are unresolved by construction
        m.raw = {"event_title": e.get("title", ""), "event_id": str(e.get("id", "")),
                 "groupItemTitle": d.get("groupItemTitle", ""), "negRisk": bool(e.get("negRisk")),
                 "tags": tags[:6], "liquidity": parse_float(d.get("liquidityNum") or d.get("liquidity")),
                 "volume24hr": parse_float(d.get("volume24hr")), "listed_at": to_ts(d.get("createdAt")),
                 "updated_at": to_ts(d.get("updatedAt"))}
        out.append((m, d))
    return out


def record_snapshot(store: MarketStore, markets: Iterable[Market], ts: int) -> tuple[int, int, int]:
    """Upsert metadata and write one price row per market at ``ts``. Returns (total, new, updated)."""
    markets = list(markets)
    existing = {r[0] for r in store.conn.execute("SELECT id FROM markets")}
    store.upsert_markets(markets)
    pts = []
    for m in markets:
        p = m.last_price
        if m.bid is not None and m.ask is not None and 0 < m.ask - m.bid <= 0.1:
            p = 0.5 * (m.bid + m.ask)  # tight book: mid is the better point estimate
        if p is None:
            continue
        pts.append(PricePoint(m.id, ts, min(max(float(p), 0.0), 1.0), m.bid, m.ask, (m.raw or {}).get("volume24hr")))
    store.insert_prices(pts)
    new = sum(1 for m in markets if m.id not in existing)
    return len(markets), new, len(markets) - new


def _kalshi_markets(pages: int, min_volume: float) -> list[Market]:
    from ..data.sources.kalshi import KalshiClient, parse_market as kparse

    k = KalshiClient()
    out, cursor = [], None
    for _ in range(pages):
        p = k.http.get("markets", {"limit": 1000, "status": "open", "mve_filter": "exclude", "cursor": cursor})
        for d in p.get("markets", []):
            m = kparse(d)
            if (m.volume or 0) >= min_volume and m.title:
                m.raw = {"event_title": d.get("event_ticker", ""), "event_id": d.get("event_ticker", ""),
                         "volume24hr": parse_float(d.get("volume_24h_fp") or d.get("volume_24h")),
                         "listed_at": to_ts(d.get("open_time")), "updated_at": to_ts(d.get("updated_time"))}
                m.series = d.get("event_ticker") or m.series
                out.append(m)
        cursor = p.get("cursor")
        if not cursor:
            break
    return out


def sync_live(db_path, max_events: int = 400, min_volume: float = 1000.0, kalshi_pages: int = 0,
              client: Optional[PolymarketClient] = None, now: Optional[int] = None, log=print) -> dict:
    if offline_enabled():
        raise OfflineError("IMPLIED_OFFLINE=1: sync needs the network")
    t0 = time.time()
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = MarketStore(db_path)
    _meta_table(store)
    client = client or PolymarketClient()
    ts = int(now if now is not None else time.time())
    ts -= ts % 60
    markets: dict[str, Market] = {}
    n_events = 0
    for e in client.iter_events(closed=False, limit=max_events):
        n_events += 1
        for m, _ in polymarket_event_markets(e, min_volume):
            markets[m.id] = m
    kalshi_err = None
    if kalshi_pages:
        try:
            for m in _kalshi_markets(kalshi_pages, min_volume):
                markets[m.id] = m
        except Exception as ex:  # Kalshi is optional: log and keep the Polymarket snapshot
            kalshi_err = str(ex)[:200]
            log(f"kalshi sync failed: {kalshi_err}")
    total, new, updated = record_snapshot(store, markets.values(), ts)
    store.conn.execute("INSERT OR REPLACE INTO meta VALUES ('last_synced', ?)", (str(ts),))
    store.conn.commit()
    by_venue: dict[str, int] = {}
    for m in markets.values():
        by_venue[m.venue] = by_venue.get(m.venue, 0) + 1
    out = {"ok": True, "events": n_events, "markets": total, "new": new, "updated": updated,
           "by_venue": by_venue, "store": str(db_path), "store_counts": store.count(),
           "seconds": round(time.time() - t0, 1), "synced_at": ts}
    if kalshi_err:
        out["kalshi_error"] = kalshi_err
    store.close()
    log(str(out))
    return out
