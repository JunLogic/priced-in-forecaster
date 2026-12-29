"""K2 metadata pull on a seeded, stratified sample of Kalshi series (metadata only).

Design (stated in docs/build/KALSHI_SCOPE.md):
* All series come from one GET /series call (17k series, no volume).
* group = sports (category Sports or any tag in splits.SPORTS), crypto (category Crypto or tag
  Crypto), else nonsports. freq = high if frequency in {hourly, fifteen_min, daily, weekly}.
* nonsports/low  : SAMPLE_FRAC per category (min 3), events + historical markets + live markets.
* nonsports/high : N_HIGH series, events only (min_close_ts = window start, page cap).
* sports, crypto : small samples, events only.
Markets that are open or settle after 2026-11-30 are redacted in kclient before caching.
Writes parsed tables to CACHE_DIR/_parsed/ (outside the repo).
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
from kclient import CACHE_DIR, Client, TooMany429, iso_ts  # noqa: E402

SEED = 49
SAMPLE_FRAC = 0.08
MIN_PER_STRATUM = 3
N_HIGH = 60
N_SPORTS_LOW, N_SPORTS_HIGH, N_CRYPTO_LOW, N_CRYPTO_HIGH = 40, 10, 20, 10
MARKET_PAGE_CAP = 5
EVENT_PAGE_CAP_LOW = 20
EVENT_PAGE_CAP_HIGH = 8
WINDOW_START_TS = iso_ts("2025-06-01T00:00:00Z")
HIGH = {"hourly", "fifteen_min", "daily", "weekly"}
SPORTS = {
    "sports", "esports", "games", "soccer", "nfl (all)", "nfl", "nba", "tennis", "mlb", "atp", "wta", "nhl",
    "fifa world cup", "2026 fifa world cup", "world cup", "league of legends", "counter strike 2", "dota 2",
    "wimbledon", "us open", "ufc", "mma", "cricket", "f1", "formula 1", "golf", "boxing", "ncaa", "epl",
    "premier league", "la liga", "champions league", "serie a", "bundesliga", "valorant", "college football",
    "basketball", "football", "baseball", "hockey", "olympics"}  # == implied.forecaster.splits.SPORTS
OUT = os.path.join(CACHE_DIR, "_parsed")


def group_of(s):
    tags = {str(t).lower() for t in (s.get("tags") or [])} | {str(c).lower() for c in (s.get("categories") or [])}
    tags.add(str(s.get("category") or "").lower())
    if tags & SPORTS:
        return "sports"
    if "crypto" in tags:
        return "crypto"
    return "nonsports"


def freq_of(s):
    return "high" if s.get("frequency") in HIGH else "low"


def choose(series):
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for s in sorted(series, key=lambda x: x["ticker"]):
        strata[(group_of(s), freq_of(s), s.get("category") or "")].append(s["ticker"])
    plan, weights = {}, {}
    high_ns = sorted(t for (g, f, _), v in strata.items() if g == "nonsports" and f == "high" for t in v)
    def take(pool, n, mode):
        pool = sorted(pool)
        pick = rng.sample(pool, min(n, len(pool)))
        for t in pick:
            plan[t] = mode
        return pick
    for key in sorted(strata):
        g, f, cat = key
        pool = strata[key]
        if g == "nonsports" and f == "low":
            n = max(MIN_PER_STRATUM, round(SAMPLE_FRAC * len(pool)))
            pick = take(pool, n, "full")
            weights[key] = (len(pool), len(pick))
    pick = take(high_ns, N_HIGH, "events_high")
    for key in strata:
        if key[0] == "nonsports" and key[1] == "high":
            weights[key] = (len(strata[key]), sum(1 for t in strata[key] if t in set(pick)))
    for g, f, n in (("sports", "low", N_SPORTS_LOW), ("sports", "high", N_SPORTS_HIGH),
                    ("crypto", "low", N_CRYPTO_LOW), ("crypto", "high", N_CRYPTO_HIGH)):
        pool = [t for k, v in strata.items() if k[0] == g and k[1] == f for t in v]
        pk = take(pool, n, "events_high" if f == "high" else "events_low")
        weights[(g, f, "*")] = (len(pool), len(pk))
    return plan, weights, strata


def pull_one(c, ticker, mode):
    out = {"series": ticker, "mode": mode, "events": [], "markets": [], "truncated": False}
    params = {"series_ticker": ticker, "limit": 200}
    cap = EVENT_PAGE_CAP_LOW
    if mode == "events_high":
        params["min_close_ts"] = WINDOW_START_TS
        cap = EVENT_PAGE_CAP_HIGH
    n = 0
    for pages, e in enumerate(_pages(c, "events", "events", params, cap, out)):
        out["events"].append(e)
    if mode == "full":
        for path in ("historical/markets", "markets"):
            p = {"series_ticker": ticker, "limit": 1000}
            if path == "markets":
                p["mve_filter"] = "exclude"
            for m in _pages(c, path, "markets", p, MARKET_PAGE_CAP, out):
                m["_src"] = "historical" if path.startswith("historical") else "live"
                out["markets"].append(m)
    return out


def _pages(c, path, key, params, cap, out):
    cursor, seen = None, set()
    for i in range(cap):
        body = c.get(path, {**params, "cursor": cursor})
        items = body.get(key) or []
        yield from items
        cursor = body.get("cursor")
        if not cursor or not items or cursor in seen:
            return
        seen.add(cursor)
    out["truncated"] = True


def main():
    os.makedirs(OUT, exist_ok=True)
    c = Client()
    series = c.get("series")["series"]
    plan, weights, strata = choose(series)
    with open(os.path.join(OUT, "plan.json"), "w") as f:
        json.dump({"seed": SEED, "plan": plan,
                   "weights": {"|".join(k): v for k, v in weights.items()},
                   "strata_sizes": {"|".join(k): len(v) for k, v in strata.items()}}, f)
    print(f"series {len(series)}; sampled {len(plan)}", flush=True)
    t0 = time.time()
    done = 0
    res_path = os.path.join(OUT, "pulled.jsonl")
    with open(res_path, "w", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(pull_one, c, t, m): t for t, m in sorted(plan.items())}
        for fu in as_completed(futs):
            try:
                r = fu.result()
            except TooMany429 as e:
                print("STOP: repeated 429s:", e, flush=True)
                ex.shutdown(cancel_futures=True)
                break
            except Exception as e:  # record and continue
                r = {"series": futs[fu], "mode": plan[futs[fu]], "error": str(e)[:300], "events": [], "markets": []}
            fout.write(json.dumps(r) + "\n")
            done += 1
            if done % 50 == 0:
                el = time.time() - t0
                print(f"{done}/{len(plan)} series, {c.stats['requests']} req, {el:.0f}s, "
                      f"{c.stats['requests']/max(el,1):.2f} req/s, {c.stats['bytes']/1e6:.0f} MB, "
                      f"429={c.stats['n429']} 5xx={c.stats['n5xx']}", flush=True)
    el = time.time() - t0
    stats = {**c.stats, "wall_seconds": round(el, 1), "req_per_s": round(c.stats["requests"] / max(el, 1), 3)}
    with open(os.path.join(OUT, "pull_stats.json"), "w") as f:
        json.dump(stats, f)
    print("DONE", stats, flush=True)


if __name__ == "__main__":
    main()
