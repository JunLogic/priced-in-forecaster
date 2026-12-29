"""K1/K4 candlestick sample: at most 40 non-sports markets, settled on or before 2026-11-30, seeded.

Daily (1440) and hourly (60) candles over each market's [open, close]. Markets settled before the
historical cutoff use /historical/markets/{ticker}/candlesticks, later ones the live
/series/{series}/markets/{ticker}/candlesticks. Sealed markets are never requested.
Writes CACHE_DIR/_parsed/candles.jsonl (per-request size/time) and eval/kalshi_scope/k4_candles_*.csv.
"""

from __future__ import annotations

import csv
import json
import os
import random
import statistics as st
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kclient import CACHE_DIR, SEAL_TS, Client, iso_ts, market_is_sealed  # noqa: E402
from pull_meta import group_of  # noqa: E402

SEED = 49
N = 40
RANGE = (iso_ts("2025-07-01T00:00:00Z"), iso_ts("2026-11-01T00:00:00Z"))
OUTDIR = os.path.join(HERE, "..", "..", "eval", "kalshi_scope")
PARSED = os.path.join(CACHE_DIR, "_parsed")


def f(x):
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def dv(d, k):
    """Dollar value of field k: `k_dollars` (live) or `k` (historical: dollar string; legacy int = cents)."""
    d = d or {}
    if d.get(f"{k}_dollars") not in (None, ""):
        return f(d.get(f"{k}_dollars"))
    v = d.get(k)
    if isinstance(v, int):
        return v / 100.0
    return f(v)


def fetch(c, m, series, period, cutoff):
    o, cl = iso_ts(m["open_time"]), iso_ts(m["close_time"])
    hist = (iso_ts(m.get("settlement_ts")) or cl) < cutoff
    path = (f"historical/markets/{m['ticker']}/candlesticks" if hist
            else f"series/{series}/markets/{m['ticker']}/candlesticks")
    span = 4999 * period * 60
    out, nbytes, secs, nreq = [], 0, 0.0, 0
    a = o
    while a < cl:
        b = min(cl, a + span)
        before = dict(c.stats)
        t0 = time.time()
        body = c.get(path, {"start_ts": a, "end_ts": b, "period_interval": period})
        secs += time.time() - t0
        nbytes += c.stats["bytes"] - before["bytes"]
        nreq += 1
        out.extend(body.get("candlesticks") or [])
        a = b
    return out, nbytes, secs, nreq, ("historical" if hist else "live")


def main():
    c = Client()
    cutoff = iso_ts(c.get("historical/cutoff")["market_settled_ts"])
    series = {s["ticker"]: s for s in c.get("series")["series"]}
    pool = []
    for line in open(os.path.join(PARSED, "pulled.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["mode"] != "full" or group_of(series.get(r["series"], {})) != "nonsports":
            continue
        for m in r["markets"]:
            if m.get("_sealed") or market_is_sealed(m):
                continue
            o, cl = iso_ts(m.get("open_time")), iso_ts(m.get("close_time"))
            if o is None or cl is None or cl >= SEAL_TS or min(cl, RANGE[1]) - max(o, RANGE[0]) < 86400:
                continue
            pool.append((r["series"], m))
    pool.sort(key=lambda t: t[1]["ticker"])
    rng = random.Random(SEED)
    sample = rng.sample(pool, min(N, len(pool)))
    print(f"pool {len(pool)} settled non-sports markets in range; sample {len(sample)}", flush=True)
    recs, fields = [], Counter()
    for ser, m in sample:
        rec = {"ticker": m["ticker"], "series": ser, "days_open": (iso_ts(m["close_time"]) - iso_ts(m["open_time"])) / 86400,
               "volume": f(m.get("volume_fp")), "tick_ranges": m.get("price_ranges"),
               "price_level_structure": m.get("price_level_structure")}
        for period, name in ((1440, "daily"), (60, "hourly")):
            cs, nb, secs, nreq, src = fetch(c, m, ser, period, cutoff)
            rec[f"{name}_n"], rec[f"{name}_bytes"], rec[f"{name}_secs"], rec[f"{name}_req"] = len(cs), nb, round(secs, 3), nreq
            rec["source"] = src
            if cs:
                for k, v in cs[0].items():
                    fields[f"{k}:{','.join(sorted(v)) if isinstance(v, dict) else type(v).__name__}"] += 1
            if name == "daily":
                rec["daily_candles"] = cs
        recs.append(rec)
    # semantics on daily candles
    rows, spreads, gaps, ticks, ages = [], [], [], Counter(), []
    for r in recs:
        cs = r.pop("daily_candles")
        n = len(cs)
        miss_close = stale = with_book = 0
        prev = last_i = None
        never = 0
        for i, cnd in enumerate(cs):
            p = cnd.get("price") or {}
            close = dv(p, "close")
            vol = f(cnd.get("volume_fp") if "volume_fp" in cnd else cnd.get("volume")) or 0
            yb = dv(cnd.get("yes_bid"), "close")
            ya = dv(cnd.get("yes_ask"), "close")
            if close is None:
                miss_close += 1
                if dv(p, "previous") is not None or last_i is not None:
                    stale += 1
                    if last_i is not None:
                        ages.append(i - last_i)
                else:
                    never += 1
            else:
                last_i = i
            if yb is not None and ya is not None and yb > 0 and ya < 1 and ya >= yb:
                with_book += 1
                spreads.append(round(ya - yb, 4))
                if close is not None:
                    gaps.append(abs(close - (ya + yb) / 2))
            for x in (close, yb, ya):
                if x is not None:
                    ticks["sub_cent" if abs(x * 100 - round(x * 100)) > 1e-6 else "whole_cent"] += 1
            prev = close if close is not None else prev
        rows.append({**{k: v for k, v in r.items() if k != "tick_ranges"}, "daily_candles": n,
                     "close_missing": miss_close, "close_missing_prev_trade_exists": stale, "close_missing_no_trade_yet": never, "with_two_sided_book": with_book,
                     "tick_steps": ";".join(sorted({str(x.get("step")) for x in (r.get("tick_ranges") or [])}))})
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, "k4_candles_per_market.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None
    tot = sum(r["daily_candles"] for r in rows)
    summ = {
        "n_markets": len(rows), "pool": len(pool), "fields_first_candle": dict(fields),
        "daily": {"candles": tot, "close_missing_share": round(sum(r["close_missing"] for r in rows) / max(tot, 1), 3),
                  "close_missing_but_prev_trade_share": round(sum(r["close_missing_prev_trade_exists"] for r in rows) / max(tot, 1), 3),
                  "close_missing_no_trade_yet_share": round(sum(r["close_missing_no_trade_yet"] for r in rows) / max(tot, 1), 3),
                  "stale_age_days_quantiles": {p: q(ages, p) for p in (0.5, 0.75, 0.9)},
                  "markets_never_traded_in_window": sum(1 for r in rows if r["close_missing"] == r["daily_candles"]),
                  "two_sided_book_share": round(sum(r["with_two_sided_book"] for r in rows) / max(tot, 1), 3),
                  "spread_quantiles_dollars": {p: q(spreads, p) for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
                  "spread_le_2c_share": round(sum(s <= 0.02 for s in spreads) / max(len(spreads), 1), 3),
                  "spread_gt_10c_share": round(sum(s > 0.10 for s in spreads) / max(len(spreads), 1), 3),
                  "abs_close_minus_mid_median": round(st.median(gaps), 4) if gaps else None},
        "tick_values": dict(ticks),
        "cost": {k: round(st.mean(r[k] for r in rows), 1) for k in
                 ("daily_bytes", "daily_secs", "daily_req", "hourly_bytes", "hourly_secs", "hourly_req", "days_open")},
        "cost_median": {k: round(st.median(r[k] for r in rows), 1) for k in
                        ("daily_bytes", "hourly_bytes", "hourly_req", "days_open")},
        "sources": dict(Counter(r["source"] for r in rows)),
        "markets_with_zero_volume": sum(1 for r in rows if not r["volume"]),
    }
    with open(os.path.join(OUTDIR, "k4_candles_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
