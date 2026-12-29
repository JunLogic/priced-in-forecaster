"""Extend a historical Polymarket SQLite snapshot with bounded daily histories."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from shutil import copyfileobj
from threading import local

from implied.data.models import from_ts, to_ts
from implied.data.sources.polymarket import PolymarketClient, parse_event
from implied.data.store import MarketStore

DAY = 86_400
_worker = local()


def download(work):
    market, start, end = work
    if not hasattr(_worker, "client"):
        _worker.client = PolymarketClient()
    # "max" matches the original ingest and avoids paging all pre-window history.
    # Only use it when the entire source history is still within the snapshot cutoff.
    if end - start > 14 * DAY and time.time() < end:
        return [point for point in _worker.client.price_history(market) if start <= point.ts < end]
    points = []
    while start < end:
        stop = min(end, start + 14 * DAY)
        points.extend(
            point for point in _worker.client.price_history(market, start=start, end=stop - 1)
            if start <= point.ts < stop
        )
        start = stop
    return points


def refresh(source: Path, dest: Path, start_date: str, end_date: str) -> None:
    start, end = to_ts(start_date), to_ts(end_date) + DAY
    if dest.exists():
        raise FileExistsError(dest)
    old = MarketStore(source, readonly=True)
    first_price = old.conn.execute("SELECT MIN(ts) FROM prices").fetchone()[0]
    existing = {market.id: market for market in old.all_markets()}
    recent = {
        row[0] for row in old.conn.execute(
            "SELECT DISTINCT market_id FROM prices WHERE ts >= ? AND ts < ?", (start - 4 * DAY, start)
        )
    }
    old.close()
    jobs = {
        market.id: (market, start, end)
        for market in existing.values()
        if market.venue == "polymarket" and market.token_id
        and (market.close_time is None or market.close_time >= start or market.id in recent)
    }

    client = PolymarketClient()
    events = [
        *client.iter_events(closed=True, end_date_min=from_ts(start), end_date_max=from_ts(end), limit=700),
        *client.iter_events(closed=False, limit=300),
    ]
    new = {}
    for event in events:
        created = {
            f"polymarket:{market['id']}": to_ts(market.get("createdAt"))
            for market in event.get("markets") or [] if "id" in market
        }
        for market in parse_event(event, max_markets=25):
            if market.id in existing or not market.token_id or (market.volume or 0) < 20_000:
                continue
            opened = max(market.open_time or 0, created.get(market.id) or 0)
            if not opened or opened >= end:
                continue
            market.open_time = opened
            if market.resolve_time is not None and market.resolve_time >= end:
                market.resolve_time = market.outcome = None
            market.last_price = market.bid = market.ask = market.volume = None
            new[market.id] = market
            jobs[market.id] = (market, max(first_price, opened), end)

    histories = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        for (market_id, _), points in zip(jobs.items(), pool.map(download, jobs.values()), strict=True):
            if points:
                histories[market_id] = points
    if not any(end - DAY <= point.ts < end for points in histories.values() for point in points):
        raise RuntimeError("source returned no daily price points on the requested final date")

    with source.open("rb") as src, dest.open("xb") as dst:
        copyfileobj(src, dst)
    snapshot = MarketStore(dest)
    try:
        with snapshot.conn:
            for market_id, points in histories.items():
                if market_id in new:
                    market = new[market_id]
                    row = market.to_row()
                    columns = ",".join(row)
                    placeholders = ",".join("?" for _ in row)
                    snapshot.conn.execute(f"INSERT INTO markets ({columns}) VALUES ({placeholders})",
                                          tuple(row.values()))
                snapshot.conn.executemany(
                    "INSERT OR IGNORE INTO prices (market_id,ts,price,bid,ask,volume) VALUES (?,?,?,?,?,?)",
                    [(p.market_id, p.ts, p.price, p.bid, p.ask, p.volume) for p in points],
                )
    finally:
        snapshot.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--start", required=True, help="first date to extend prices for existing markets (UTC)")
    parser.add_argument("--through", required=True, help="last date to ingest (UTC, inclusive)")
    args = parser.parse_args()
    refresh(args.source, args.dest, args.start, args.through)
