"""Bulk ingestion with resume support.

``ingest_polymarket_events`` pulls events (closed and/or active) in a date
window, keeps their binary markets above a volume floor, and fetches daily price
histories. Markets that already have prices in the store are skipped, so an
interrupted run can simply be restarted.
"""

from __future__ import annotations

import sys
import time
from typing import Optional

from .sources.polymarket import PolymarketClient, parse_event
from .store import MarketStore

__all__ = ["ingest_polymarket_events"]


def ingest_polymarket_events(store: MarketStore, closed: Optional[bool], end_date_min: Optional[str] = None,
                             end_date_max: Optional[str] = None, max_events: int = 500,
                             max_markets_per_event: int = 25, min_volume: float = 5_000.0,
                             prices: bool = True, fidelity: int = 1440, client: Optional[PolymarketClient] = None,
                             log=print) -> dict:
    client = client or PolymarketClient()
    t0 = time.time()
    markets = []
    for e in client.iter_events(closed=closed, end_date_min=end_date_min, end_date_max=end_date_max, limit=max_events):
        for m in parse_event(e, max_markets=max_markets_per_event):
            if (m.volume or 0) >= min_volume and m.token_id:
                markets.append(m)
    store.upsert_markets(markets)
    log(f"metadata: {len(markets)} markets from <= {max_events} events in {time.time() - t0:.0f}s")
    fetched = skipped = failed = 0
    if prices:
        for i, m in enumerate(markets):
            if store.conn.execute("SELECT 1 FROM prices WHERE market_id = ? LIMIT 1", (m.id,)).fetchone():
                skipped += 1
                continue
            try:
                store.insert_prices(client.price_history(m, fidelity=fidelity))
                fetched += 1
            except Exception as ex:  # one bad market must not stop the run
                failed += 1
                print(f"  prices failed for {m.id}: {ex}", file=sys.stderr)
            if (i + 1) % 200 == 0:
                log(f"  prices {i + 1}/{len(markets)} ({time.time() - t0:.0f}s)")
    out = {"markets": len(markets), "prices_fetched": fetched, "skipped": skipped, "failed": failed,
           "seconds": round(time.time() - t0), **store.count()}
    log(str(out))
    return out
