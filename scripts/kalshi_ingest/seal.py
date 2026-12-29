"""December seal (D-49) and the db checks for the Kalshi ingest.

The G3 window is December 2026. Nothing with a price, candle, volume, trade or settlement
timestamp on or after 2026-12-01T00:00:00Z may be stored, in kalshi.db or in the raw cache:

* Every candle request has ``end_ts <= LAST_OK_TS`` (2026-11-30T23:59:59Z); candles with
  ``end_period_ts >= SEAL_TS`` are dropped before the response is cached.
* A market that is not final with ``settlement_ts`` and ``close_time`` before SEAL_TS is
  *sealed*: only ids, titles, rules text, category, strike terms and open/close dates are kept
  (whitelist below). Its snapshot quotes, volume, status, result and settlement are removed
  before the response is cached, because they describe the market as of the fetch (December).

:func:`sealed_violations` and :func:`price_violations` scan a finished db; the ingest runs both
at the end and tests/test_kalshi_ingest.py checks that they catch planted violations.
"""

from __future__ import annotations

import gzip
import json
import os
import sqlite3
from datetime import datetime, timezone

SEAL_TS = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())  # 1796083200, first sealed second
LAST_OK_TS = SEAL_TS - 1  # 2026-11-30T23:59:59Z
FINAL_STATUSES = {"settled", "finalized", "determined"}

# Fields a sealed market keeps: identity, wording, terms and scheduled dates. No quotes, volume,
# status, result, settlement or update times.
SEALED_KEEP = {
    "ticker", "event_ticker", "series_ticker", "market_type", "title", "subtitle", "yes_sub_title", "no_sub_title",
    "category", "tags", "rules_primary", "rules_secondary", "open_time", "close_time", "created_time",
    "expiration_time", "latest_expiration_time", "expected_expiration_time", "occurrence_datetime",
    "strike_type", "floor_strike", "cap_strike", "custom_strike", "functional_strike", "price_ranges",
    "price_level_structure", "notional_value_dollars", "can_close_early", "early_close_condition",
    "mve_collection_ticker", "response_price_units",
}
# Keys that must never appear in a sealed market's stored raw.
FORBIDDEN_SEALED = ("result", "settlement", "expiration_value", "last_price", "previous_", "yes_bid", "yes_ask",
                    "no_bid", "no_ask", "volume", "open_interest", "liquidity", "status", "updated_time")
# Fields dropped from every stored record: update stamps can be December even for old markets.
ALWAYS_DROP = {"updated_time", "last_updated_ts"}


def iso_ts(s):
    if s is None or s == "":
        return None
    if isinstance(s, (int, float)):
        return int(s)
    try:
        return int(datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def market_is_sealed(m: dict) -> bool:
    """True unless the market is final, closed and settled before 2026-12-01 00:00 UTC."""
    if m.get("_sealed"):
        return True
    if str(m.get("status") or "").lower() not in FINAL_STATUSES:
        return True
    close, settle, opened = iso_ts(m.get("close_time")), iso_ts(m.get("settlement_ts")), iso_ts(m.get("open_time"))
    if close is None or close >= SEAL_TS or settle is None or settle >= SEAL_TS:
        return True
    return opened is not None and opened >= SEAL_TS


def redact_market(m: dict) -> dict:
    if not market_is_sealed(m):
        return {k: v for k, v in m.items() if k not in ALWAYS_DROP}
    out = {k: v for k, v in m.items() if k in SEALED_KEEP}
    out["_sealed"] = True
    return out


def redact_candles(cs):
    return [c for c in cs or [] if isinstance(c, dict) and int(c.get("end_period_ts") or 0) < SEAL_TS]


def redact_payload(payload):
    """Applied to every response before it is cached or returned."""
    if not isinstance(payload, dict):
        return payload
    if isinstance(payload.get("markets"), list):
        if payload["markets"] and isinstance(payload["markets"][0], dict) and "market_ticker" in payload["markets"][0]:
            for e in payload["markets"]:  # batch candles: {"markets": [{"market_ticker", "candlesticks"}]}
                e["candlesticks"] = redact_candles(e.get("candlesticks"))
        else:
            payload["markets"] = [redact_market(m) for m in payload["markets"]]
    if isinstance(payload.get("market"), dict):
        payload["market"] = redact_market(payload["market"])
    if isinstance(payload.get("candlesticks"), list):
        payload["candlesticks"] = redact_candles(payload["candlesticks"])
    for e in payload.get("events") or []:
        if isinstance(e, dict):
            for k in ALWAYS_DROP:
                e.pop(k, None)
            if isinstance(e.get("markets"), list):
                e["markets"] = [redact_market(m) for m in e["markets"]]
    for s in payload.get("series") or []:
        if isinstance(s, dict):
            for k in ALWAYS_DROP:
                s.pop(k, None)
    return payload


def check_candle_request(params: dict) -> None:
    end = params.get("end_ts")
    if end is None or int(end) > LAST_OK_TS:
        raise ValueError(f"sealed: candle request end_ts {end} > {LAST_OK_TS} (2026-11-30T23:59:59Z)")


# ----------------------------------------------------------------------------- db checks
def _rows(conn, q, args=()):
    try:
        return conn.execute(q, args).fetchall()
    except sqlite3.OperationalError as e:  # a missing optional table is not a violation
        if "no such table" in str(e):
            return []
        raise


def sealed_violations(conn: sqlite3.Connection, limit: int = 20) -> dict:
    """Every stored row with December-or-later price/candle/volume/trade/settlement data."""
    v = {}
    v["prices_ts"] = _rows(conn, "SELECT market_id, ts FROM prices WHERE ts >= ? LIMIT ?", (SEAL_TS, limit))
    v["candles_ts"] = _rows(conn, "SELECT market_id, ts FROM kalshi_candles WHERE ts >= ? OR last_trade_ts >= ? LIMIT ?",
                            (SEAL_TS, SEAL_TS, limit))
    v["settlements"] = _rows(conn, "SELECT market_id, settlement_ts FROM kalshi_settlements "
                                   "WHERE settlement_ts IS NULL OR settlement_ts >= ? LIMIT ?", (SEAL_TS, limit))
    v["settlement_of_sealed"] = _rows(conn, "SELECT s.market_id FROM kalshi_settlements s JOIN markets m ON m.id = s.market_id "
                                            "WHERE m.sealed = 1 LIMIT ?", (limit,))
    v["outcome_late"] = _rows(conn, "SELECT id, resolve_time FROM markets WHERE outcome IS NOT NULL AND "
                                    "(resolve_time IS NULL OR resolve_time >= ? OR close_time >= ?) LIMIT ?",
                              (SEAL_TS, SEAL_TS, limit))
    v["resolve_late"] = _rows(conn, "SELECT id FROM markets WHERE resolve_time >= ? LIMIT ?", (SEAL_TS, limit))
    v["opened_in_december"] = _rows(conn, "SELECT id FROM markets WHERE open_time >= ? LIMIT ?", (SEAL_TS, limit))
    v["sealed_with_values"] = _rows(conn, "SELECT id FROM markets WHERE sealed = 1 AND (outcome IS NOT NULL OR "
                                          "resolve_time IS NOT NULL OR last_price IS NOT NULL OR bid IS NOT NULL OR "
                                          "ask IS NOT NULL OR volume IS NOT NULL) LIMIT ?", (limit,))
    bad = []
    for mid, raw in _rows(conn, "SELECT id, raw FROM markets WHERE sealed = 1"):
        keys = json.loads(raw or "{}").keys()
        if any(k.startswith(f) for k in keys for f in FORBIDDEN_SEALED):
            bad.append((mid,))
            if len(bad) >= limit:
                break
    v["sealed_raw_fields"] = bad
    return {k: [list(r) for r in rows] for k, rows in v.items() if rows}


def price_violations(conn: sqlite3.Connection, limit: int = 20) -> dict:
    v = {}
    v["price_out_of_range"] = _rows(conn, "SELECT market_id, ts, price FROM prices WHERE price IS NULL OR price < 0.01 "
                                          "OR price > 0.99 LIMIT ?", (limit,))
    v["book_inconsistent"] = _rows(conn, "SELECT market_id, ts, price, bid, ask FROM prices WHERE "
                                         "(bid IS NULL) != (ask IS NULL) OR (bid IS NOT NULL AND (ask < bid OR "
                                         "ask - bid > 0.100001 OR abs(price - (bid + ask) / 2) > 1e-6)) LIMIT ?", (limit,))
    v["candle_sides"] = _rows(conn, "SELECT market_id, ts FROM kalshi_candles WHERE yes_bid <= 0 OR yes_bid >= 1 OR "
                                    "yes_ask <= 0 OR yes_ask >= 1 LIMIT ?", (limit,))
    v["rule_mismatch"] = _rows(conn, "SELECT c.market_id, c.ts FROM kalshi_candles c LEFT JOIN prices p ON "
                                     "p.market_id = c.market_id AND p.ts = c.ts WHERE (c.rule_price IS NULL) != "
                                     "(p.price IS NULL) OR abs(c.rule_price - p.price) > 1e-9 LIMIT ?", (limit,))
    return {k: [list(r) for r in rows] for k, rows in v.items() if rows}


def scan_raw_cache(raw_dir: str) -> dict:
    """Re-read every cached response and look for December data (the cache is stored data too)."""
    n_files = n_bad = 0
    examples = []
    for root, _, files in os.walk(raw_dir):
        for fn in files:
            if not fn.endswith(".json.gz"):
                continue
            n_files += 1
            with gzip.open(os.path.join(root, fn), "rt", encoding="utf-8") as f:
                body = json.load(f).get("body")
            bad = _payload_bad(body)
            if bad:
                n_bad += 1
                if len(examples) < 10:
                    examples.append((fn, bad))
    return {"files": n_files, "files_with_violations": n_bad, "examples": examples}


def _payload_bad(body):
    if not isinstance(body, dict):
        return None
    cands = list(body.get("candlesticks") or [])
    for e in body.get("markets") or []:
        if isinstance(e, dict) and "market_ticker" in e:
            cands += e.get("candlesticks") or []
    for c in cands:
        if int(c.get("end_period_ts") or 0) >= SEAL_TS:
            return f"candle {c.get('end_period_ts')}"
    ms = [m for m in body.get("markets") or [] if isinstance(m, dict) and "ticker" in m]
    if isinstance(body.get("market"), dict):
        ms.append(body["market"])
    for m in ms:
        if m.get("_sealed"):
            if any(k.startswith(f) for k in m for f in FORBIDDEN_SEALED):
                return f"sealed market {m.get('ticker')} keeps a value field"
        elif market_is_sealed(m):
            return f"unredacted sealed market {m.get('ticker')}"
    return None
