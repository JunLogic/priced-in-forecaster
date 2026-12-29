"""Smoke checks on kalshi_smoke.db (D-49 ingest, step 3). Offline; reads the db read-only and the raw cache.

1. prices in [0.01, 0.99]; sealed-date check; price check (seal.py).
2. The db loads through the repo's MarketStore (read-only) and forecaster.world.PriceCache, and both
   return the stored rule price.
3. Hand-check: 5 seeded markets (2 historical, 2 live batch, 1 sealed). For each, the raw cached candle
   response is re-read and the D-49 rule is recomputed here with independent code (not the adapter),
   then compared with every stored row; a few days are printed side by side for reading.
Writes eval/kalshi_ingest/smoke_summary.json.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import sqlite3
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

from implied.data.store import MarketStore  # noqa: E402
from implied.forecaster.world import PriceCache  # noqa: E402
from seal import SEAL_TS, price_violations, scan_raw_cache, sealed_violations  # noqa: E402

DB = r"E:\priced-in-pc\kalshi_smoke.db"
RAW = r"E:\priced-in-pc\kalshi_smoke_raw"
DONE = r"E:\priced-in-pc\kalshi_smoke_done.json"
OUT = os.path.join(REPO, "eval", "kalshi_ingest", "smoke_summary.json")
SEED = 49


def num(x):
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def close_of(side):
    side = side or {}
    return num(side.get("close_dollars", side.get("close")))


def independent_rule(cands):
    """D-49 written out again: mid if bid > 0, ask < 1, ask >= bid, ask - bid <= 0.10;
    else last trade within 7 days; clip to [0.01, 0.99]."""
    out, last = {}, None
    for c in sorted(cands, key=lambda c: c["end_period_ts"]):
        t = int(c["end_period_ts"])
        bid, ask, trade = close_of(c.get("yes_bid")), close_of(c.get("yes_ask")), close_of(c.get("price"))
        if trade is not None:
            last = (t, trade)
        v = None
        if bid is not None and ask is not None and 0 < bid <= ask < 1 and ask - bid <= 0.10 + 1e-9:
            v = (bid + ask) / 2
        elif last is not None and t - last[0] <= 7 * 86400:
            v = last[1]
        out[t] = None if v is None else min(max(v, 0.01), 0.99)
    return out


def raw_candles(ticker):
    """Find the cached candle response holding this ticker (single or batch)."""
    for sub in ("historical_candles", "live_candles", "batch_candles"):
        root = os.path.join(RAW, sub)
        for dp, _, fs in os.walk(root):
            for fn in fs:
                with gzip.open(os.path.join(dp, fn), "rt", encoding="utf-8") as f:
                    d = json.load(f)
                body = d["body"]
                if sub == "batch_candles":
                    for e in body.get("markets") or []:
                        if e.get("market_ticker") == ticker and e.get("candlesticks"):
                            return sub, d["label"][:90], e["candlesticks"]
                elif body.get("ticker") == ticker:
                    return sub, d["label"][:90], body.get("candlesticks") or []
    return None, None, []


def day(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def main():
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    res = {"db": DB}
    pr = conn.execute("SELECT MIN(price), MAX(price), COUNT(*), SUM(price < 0.01 OR price > 0.99 OR price IS NULL) "
                      "FROM prices").fetchone()
    res["prices_range"] = {"min": pr[0], "max": pr[1], "rows": pr[2], "out_of_range": pr[3]}
    res["sealed_check"] = sealed_violations(conn) or "PASS"
    res["price_check"] = price_violations(conn) or "PASS"
    res["raw_cache_scan"] = scan_raw_cache(RAW)
    res["max_candle_ts"] = conn.execute("SELECT MAX(ts) FROM kalshi_candles").fetchone()[0]
    res["max_candle_ts_lt_seal"] = res["max_candle_ts"] < SEAL_TS

    # MarketStore + PriceCache, read-only
    store = MarketStore(DB, readonly=True)
    pc = PriceCache(store)
    n_bad = 0
    rows = conn.execute("SELECT market_id, ts, price FROM prices").fetchall()
    for mid, ts, p in rows:
        pp = store.price_at(mid, ts)
        if abs(pp.mid() - p) > 1e-9 or abs(pc.at(mid, ts) - p) > 1e-9:
            n_bad += 1
    sealed_ids = [r[0] for r in conn.execute("SELECT id FROM markets WHERE sealed = 1")]
    res["marketstore"] = {"count": store.count(), "price_rows_checked": len(rows), "mismatch": n_bad,
                          "sealed_markets": len(sealed_ids),
                          "sealed_outcome_visible_in_resolved_markets": sum(
                              1 for m in store.resolved_markets() if m.id in set(sealed_ids)),
                          "venues": sorted({m.venue for m in store.all_markets()}),
                          "series_is_event_ticker": all(m.series == m.raw.get("event_ticker")
                                                        for m in store.all_markets())}
    store.close()

    # hand-check sample
    rng = random.Random(SEED)
    pick = []
    for q, n in (("route = 'historical' AND sealed = 0", 2), ("route = 'live' AND sealed = 0", 2), ("sealed = 1", 1)):
        ids = [r[0] for r in conn.execute(f"SELECT m.id FROM markets m WHERE {q} AND EXISTS "
                                          f"(SELECT 1 FROM prices p WHERE p.market_id = m.id) ORDER BY m.id")]
        pick += rng.sample(ids, min(n, len(ids)))
    hand = []
    for mid in pick:
        ticker = mid.split(":", 1)[1]
        m = conn.execute("SELECT title, route, sealed, outcome, open_time, close_time FROM markets WHERE id = ?",
                         (mid,)).fetchone()
        sub, label, cands = raw_candles(ticker)
        indep = independent_rule(cands)
        stored = dict(conn.execute("SELECT ts, price FROM prices WHERE market_id = ?", (mid,)).fetchall())
        expect = {t: v for t, v in indep.items() if v is not None and t < SEAL_TS}
        mism = sorted(t for t in set(expect) | set(stored)
                      if t not in expect or t not in stored or abs(expect[t] - stored[t]) > 1e-9)
        show = []
        for c in sorted(cands, key=lambda c: c["end_period_ts"])[:: max(1, len(cands) // 4)][:5]:
            t = int(c["end_period_ts"])
            show.append({"day_end": day(t), "raw_bid": close_of(c.get("yes_bid")), "raw_ask": close_of(c.get("yes_ask")),
                         "raw_trade": close_of(c.get("price")), "db_price": stored.get(t), "recomputed": indep.get(t)})
        hand.append({"market": mid, "title": m[0][:80], "route": m[1], "sealed": bool(m[2]), "outcome": m[3],
                     "raw_file": sub, "raw_request": label, "raw_candles": len(cands), "db_prices": len(stored),
                     "mismatches": len(mism), "max_raw_end_ts": max((int(c["end_period_ts"]) for c in cands), default=None),
                     "days": show})
    res["hand_check"] = hand
    res["hand_check_pass"] = all(h["mismatches"] == 0 and h["raw_candles"] > 0 for h in hand)
    if os.path.exists(DONE):
        d = json.load(open(DONE))
        res["ingest"] = {k: d["counts"][k] for k in ("markets_by_split", "markets_sealed", "markets_needing_candles",
                                                    "candle_status_by_route", "price_rule_sources", "settlement_results",
                                                    "events_mutually_exclusive")}
        res["ingest"]["requests"] = d["requests"]
        res["ingest"]["sha256"] = d["sha256"]
        res["ingest"]["sample_pools"] = json.loads(conn.execute(
            "SELECT value FROM ingest_meta WHERE key = 'smoke_sample'").fetchone()[0])["pools"]
    conn.close()
    res["pass"] = bool(res["prices_range"]["out_of_range"] == 0 and res["sealed_check"] == "PASS"
                       and res["price_check"] == "PASS" and res["raw_cache_scan"]["files_with_violations"] == 0
                       and res["marketstore"]["mismatch"] == 0 and res["hand_check_pass"]
                       and res["marketstore"]["sealed_outcome_visible_in_resolved_markets"] == 0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
