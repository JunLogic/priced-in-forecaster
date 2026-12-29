"""Resolver: the t+7 price and the final outcome of logged markets, written to ``resolutions`` (separate from the log).

Nothing here touches ``forecast_log``. A row is written once per (snapshot, market, kind): ``t7`` is the D-49 rule price
from candles at or before as-of + 7 days (at most 2 days old, as the confirmation's truth rule); ``final`` is 1/0 when the
venue reports the market settled YES/NO (a voided or scalar settlement is stored with value NULL and never scored).
Response bodies are saved under ``live_raw/resolve/`` and hashed into the row. Fetchers are injected: tests pass fakes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from ..data.sources import kalshi as k_src, polymarket as p_src
from ..data.sources.base import parse_float, parse_json_field
from .collect import rule_price

DAY = 86400
HORIZON = 7
MAX_AGE = 2 * DAY


def _utc(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def pick_t7(points: list, t7: int) -> Optional[float]:
    """Rule price of the last candle at or before ``t7`` and at most 2 days older. ``points``: PricePoint list."""
    best = None
    for p in points:
        if p.ts <= t7 and (best is None or p.ts > best.ts):
            best = p
    if best is None or t7 - best.ts > MAX_AGE:
        return None
    return rule_price(best.bid, best.ask, best.price, (t7 - best.ts) / DAY)


def due_pairs(con, now_ts: int) -> list:
    """Distinct logged (snapshot, market) whose horizon has passed and that have no t7 row yet."""
    return [dict(r) for r in con.execute(
        "SELECT DISTINCT f.snapshot_id, f.market_id, f.venue, f.as_of, m.token_id, m.series_id, m.event_id "
        "FROM forecast_log f JOIN snapshot_markets m ON m.snapshot_id = f.snapshot_id AND m.market_id = f.market_id "
        "WHERE f.as_of + ? <= ? AND NOT EXISTS (SELECT 1 FROM resolutions r WHERE r.snapshot_id = f.snapshot_id "
        "AND r.market_id = f.market_id AND r.kind = 't7') ORDER BY f.snapshot_id, f.market_id", (HORIZON * DAY, now_ts))]


def pending_final(con) -> list:
    return [dict(r) for r in con.execute(
        "SELECT DISTINCT f.snapshot_id, f.market_id, f.venue, f.as_of, m.token_id, m.series_id FROM forecast_log f "
        "JOIN snapshot_markets m ON m.snapshot_id = f.snapshot_id AND m.market_id = f.market_id "
        "WHERE NOT EXISTS (SELECT 1 FROM resolutions r WHERE r.snapshot_id = f.snapshot_id AND r.market_id = f.market_id "
        "AND r.kind = 'final') ORDER BY f.snapshot_id, f.market_id")]


def _save(raw_root, name: str, body: bytes) -> str:
    d = Path(raw_root) / "resolve"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    if not p.exists():
        p.write_bytes(body)
    return hashlib.sha256(body).hexdigest().upper()


def t7_kalshi(fetch, row: dict, raw_root) -> tuple:
    """(value or None, body sha256). Live candles first, the historical endpoint if the market has since settled."""
    t7 = row["as_of"] + HORIZON * DAY
    ticker = row["market_id"].split(":", 1)[1]
    params = {"start_ts": t7 - 3 * DAY, "end_ts": t7 + 3600, "period_interval": 60}
    last_err = None
    for path in (f"series/{row['series_id']}/markets/{ticker}/candlesticks", f"historical/markets/{ticker}/candlesticks"):
        try:
            body = fetch.get(path, params)
        except Exception as e:  # not found / settled: try the next endpoint
            last_err = e
            continue
        sha = _save(raw_root, f"t7_{row['snapshot_id']}_{ticker}.json", body)
        pts = k_src.parse_candlesticks(row["market_id"], json.loads(body))
        return pick_t7(pts, t7), sha
    raise RuntimeError(f"no candle endpoint answered for {ticker}: {last_err}")


def t7_polymarket(fetch, row: dict, raw_root) -> tuple:
    t7 = row["as_of"] + HORIZON * DAY
    body = fetch.get("prices-history", {"market": row["token_id"], "startTs": t7 - 3 * DAY, "endTs": t7 + 3600,
                                        "fidelity": 60})
    sha = _save(raw_root, f"t7_{row['snapshot_id']}_{row['market_id'].split(':', 1)[1]}.json", body)
    pts = p_src.parse_price_history(row["market_id"], json.loads(body))
    return pick_t7(pts, t7), sha


def final_kalshi(fetch, row: dict, raw_root) -> tuple:
    """(status, value, sha): status 'settled' | 'open' | 'void'."""
    ticker = row["market_id"].split(":", 1)[1]
    body = fetch.get(f"markets/{ticker}")
    sha = _save(raw_root, f"final_{ticker}_{datetime.now(timezone.utc):%Y%m%d}.json", body)
    d = json.loads(body).get("market", {})
    res = str(d.get("result") or "").lower()
    if d.get("status") in ("finalized", "settled") or res in ("yes", "no"):
        return ("settled", 1.0 if res == "yes" else 0.0, sha) if res in ("yes", "no") else ("void", None, sha)
    return "open", None, sha


def final_polymarket(fetch, row: dict, raw_root) -> tuple:
    mid = row["market_id"].split(":", 1)[1]
    body = fetch.get(f"markets/{mid}")
    sha = _save(raw_root, f"final_pm_{mid}_{datetime.now(timezone.utc):%Y%m%d}.json", body)
    d = json.loads(body)
    m = p_src.parse_market(d) if isinstance(d, dict) else None
    if m is None:
        return "open", None, sha
    if m.outcome is not None:
        return "settled", float(m.outcome), sha
    return ("void" if d.get("closed") else "open"), None, sha


def resolve_once(con, fetchers: dict, now_ts: int, raw_root, say=print) -> dict:
    """Fetch what is due; insert resolution rows. A market that fails to answer is left for the next run."""
    got = {"t7": 0, "t7_missing": 0, "final": 0, "errors": 0}
    t7_fn = {"kalshi": t7_kalshi, "polymarket": t7_polymarket}
    fin_fn = {"kalshi": final_kalshi, "polymarket": final_polymarket}
    for row in due_pairs(con, now_ts):
        try:
            value, sha = t7_fn[row["venue"]](fetchers[row["venue"]], row, raw_root)
        except Exception as e:
            got["errors"] += 1
            say(f"t7 {row['market_id']}: {e}")
            continue
        if value is None:
            got["t7_missing"] += 1  # nothing priced within 2 days of t+7: retried next run while the venue still serves it
            continue
        with con:
            con.execute("INSERT OR IGNORE INTO resolutions (snapshot_id, market_id, kind, value, observed_utc, due_utc, "
                        "source, source_sha256) VALUES (?,?,?,?,?,?,?,?)",
                        (row["snapshot_id"], row["market_id"], "t7", value, _utc(now_ts),
                         _utc(row["as_of"] + HORIZON * DAY), row["venue"], sha))
        got["t7"] += 1
    for row in pending_final(con):
        if row["as_of"] + HORIZON * DAY > now_ts:
            continue
        try:
            status, value, sha = fin_fn[row["venue"]](fetchers[row["venue"]], row, raw_root)
        except Exception as e:
            got["errors"] += 1
            say(f"final {row['market_id']}: {e}")
            continue
        if status == "open":
            continue
        with con:
            con.execute("INSERT OR IGNORE INTO resolutions (snapshot_id, market_id, kind, value, observed_utc, due_utc, "
                        "source, source_sha256) VALUES (?,?,?,?,?,?,?,?)",
                        (row["snapshot_id"], row["market_id"], "final", value, _utc(now_ts), None,
                         f"{row['venue']}:{status}", sha))
        got["final"] += 1
    return got
