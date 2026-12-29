"""D-49 Kalshi ingest: D-48 core non-sports events into a new kalshi.db (training data only).

Phases (resumable; every response cached under --raw; progress in <raw>/progress.json):
  1. GET /historical/cutoff and /series; classify every series as core / soft / sports / crypto
     (KALSHI_SCOPE classification). Only core series are pulled; the others are counted.
  2. Per core series: /events (min_close_ts = train start), /historical/markets and /markets
     (mve_filter=exclude). Keep events whose first market opened in [2025-07-01, 2026-11-30];
     drop markets that opened on or after 2026-12-01. Store markets (pm.db schema + Kalshi
     columns), events (mutually_exclusive), settlements (only for markets final before Dec).
  3. Daily candles (period 1440, end_ts <= 2026-11-30T23:59:59Z) for markets with trading volume
     (sealed markets: always tried, their volume is redacted). Historical markets one request each;
     live markets in batches (<= 100 tickers, <= 10,000 periods). Order: priority 0 (non-recurring
     events and the one-per-series-month cap pick of recurring series), then priority 1.
     prices = D-49 rule (adapter); the full book goes to kalshi_candles.
  4. Finalize: sealed-date check, price check, raw-cache scan, SHA-256, kalshi_build_done.json.

Usage (project venv; never needs pm.db):
  python -I scripts/kalshi_ingest/ingest.py                       # new full run (refuses existing db/raw)
  python -I scripts/kalshi_ingest/ingest.py --resume              # continue after a stop
  python -I scripts/kalshi_ingest/ingest.py --finalize-only       # checks + hash + done json now
  python -I scripts/kalshi_ingest/ingest.py --smoke 50 --db E:/priced-in-pc/kalshi_smoke.db \
      --raw E:/priced-in-pc/kalshi_smoke_raw --done E:/priced-in-pc/kalshi_smoke_done.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sqlite3
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

from implied.data.models import to_ts  # noqa: E402
from implied.data.sources import kalshi as K  # noqa: E402
from implied.data.store import MarketStore  # noqa: E402
from implied.forecaster.splits import SPLITS_V1, SPORTS  # noqa: E402
from rawclient import BadRequest, NotFound, RawClient, StopIngest  # noqa: E402
from seal import (LAST_OK_TS, SEAL_TS, iso_ts, market_is_sealed, price_violations, scan_raw_cache,  # noqa: E402
                  sealed_violations)

SEED = 49
DAY = 86400
TRAIN_START = to_ts("2025-07-01")
# D-48 core = KALSHI_SCOPE's CORE (scripts/kalshi_scope/analyze.py), by series category.
CORE = {"Politics", "Elections", "World", "Economics", "Financials", "Companies", "Commodities", "Business",
        "Science and Technology", "Climate and Weather", "Health", "Transportation"}
HIGH_FREQ = {"hourly", "fifteen_min", "daily", "weekly"}
RECURRING_MIN_EVENTS = 20
PAGE_CAP = 1000
WORKERS = 3
DEFAULT_DB = r"E:\priced-in-pc\kalshi.db"
DEFAULT_RAW = r"E:\priced-in-pc\kalshi_raw"
DEFAULT_DONE = r"E:\priced-in-pc\kalshi_build_done.json"
SCOPE_PARSED = r"E:\priced-in-pc\kalshi_scope_cache\_parsed\pulled.jsonl"

EXTRA_SCHEMA = """
CREATE TABLE IF NOT EXISTS kalshi_series (series_ticker TEXT PRIMARY KEY, title TEXT, category TEXT, frequency TEXT,
    tags TEXT, scope TEXT, recurring INTEGER, n_events INTEGER);
CREATE TABLE IF NOT EXISTS kalshi_events (event_ticker TEXT PRIMARY KEY, series_ticker TEXT, title TEXT, sub_title TEXT,
    category TEXT, mutually_exclusive INTEGER, strike_date INTEGER, open_time INTEGER, close_time INTEGER,
    n_markets INTEGER, recurring INTEGER, cap_pick INTEGER, priority INTEGER, d32_split TEXT);
CREATE TABLE IF NOT EXISTS kalshi_candles (market_id TEXT, ts INTEGER, yes_bid REAL, yes_ask REAL, last_trade REAL,
    volume REAL, open_interest REAL, rule_price REAL, rule_raw REAL, rule_source TEXT, last_trade_ts INTEGER,
    PRIMARY KEY (market_id, ts));
CREATE TABLE IF NOT EXISTS kalshi_settlements (market_id TEXT PRIMARY KEY, result TEXT, outcome INTEGER,
    settlement_ts INTEGER, settlement_value REAL, expiration_value TEXT);
CREATE TABLE IF NOT EXISTS ingest_series_done (series_ticker TEXT PRIMARY KEY, n_events_listed INTEGER,
    n_events_kept INTEGER, n_markets INTEGER, n_events_opened_before INTEGER, truncated INTEGER, error TEXT,
    done_ts INTEGER);
CREATE TABLE IF NOT EXISTS ingest_candle_status (market_id TEXT PRIMARY KEY, route TEXT, n_candles INTEGER,
    n_prices INTEGER, status TEXT, error TEXT, done_ts INTEGER);
CREATE TABLE IF NOT EXISTS ingest_meta (key TEXT PRIMARY KEY, value TEXT);
"""
MARKET_EXTRA = [("series_ticker", "TEXT"), ("event_ticker", "TEXT"), ("sealed", "INTEGER"), ("route", "TEXT"),
                ("priority", "INTEGER"), ("d32_split", "TEXT"), ("needs_candles", "INTEGER")]
MARKET_COLS = ["id", "venue", "title", "rules", "category", "open_time", "close_time", "resolve_time", "outcome", "url",
               "token_id", "series", "last_price", "bid", "ask", "volume", "raw"] + [c for c, _ in MARKET_EXTRA]
RAW_KEEP = ["series_ticker", "event_ticker", "market_type", "yes_sub_title", "no_sub_title", "strike_type", "floor_strike",
            "cap_strike", "custom_strike", "price_ranges", "price_level_structure", "result", "expiration_value",
            "settlement_value_dollars", "can_close_early", "expected_expiration_time", "_sealed"]


# ----------------------------------------------------------------------------- helpers
def utc(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if ts else None


def d32_split(close_ts):
    """Primary D-32 split by close date; 'gap' between windows, 'nov', or 'sealed' (closes in/after December)."""
    if close_ts is None:
        return "unknown"
    if close_ts >= SEAL_TS:
        return "sealed"
    for s in SPLITS_V1:
        if s.start_ts <= close_ts < s.end_ts + DAY:
            return s.name
    if close_ts < TRAIN_START:
        return "pre_train"
    if close_ts >= to_ts("2026-11-01"):
        return "nov"
    return "gap"


def classify(s):
    tags = {str(t).lower() for t in (s.get("tags") or [])} | {str(c).lower() for c in (s.get("categories") or [])}
    tags.add(str(s.get("category") or "").lower())
    if tags & SPORTS:
        return "sports"
    if "crypto" in tags:
        return "crypto"
    return "core" if (s.get("category") or "") in CORE else "soft"


class Log:
    def __init__(self, path):
        self.path = path

    def __call__(self, *a):
        line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} " + " ".join(str(x) for x in a)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        try:
            print(line, flush=True)
        except OSError:
            pass


def paginate(c, path, key, params, cap=PAGE_CAP):
    cursor, seen, out = None, set(), []
    for _ in range(cap):
        body = c.get(path, {**params, "cursor": cursor})
        items = body.get(key) or []
        out.extend(items)
        cursor = body.get("cursor")
        if not cursor or not items or cursor in seen:
            return out, False
        seen.add(cursor)
    return out, True


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


# ----------------------------------------------------------------------------- db
def open_db(path, create):
    if create:
        MarketStore(path).close()  # pm.db tables: markets, prices, predictions
    conn = sqlite3.connect(path, timeout=60)
    conn.executescript(EXTRA_SCHEMA)
    have = {r[1] for r in conn.execute("PRAGMA table_info(markets)")}
    for col, typ in MARKET_EXTRA:
        if col not in have:
            conn.execute(f"ALTER TABLE markets ADD COLUMN {col} {typ}")
    conn.commit()
    return conn


def meta_get(conn, key, default=None):
    r = conn.execute("SELECT value FROM ingest_meta WHERE key = ?", (key,)).fetchone()
    return json.loads(r[0]) if r else default


def meta_set(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO ingest_meta VALUES (?, ?)", (key, json.dumps(value)))


# ----------------------------------------------------------------------------- phase 2
def list_series(c, st, smoke_tickers=None):
    events, trunc_e = paginate(c, "events", "events", {"series_ticker": st, "limit": 200, "min_close_ts": TRAIN_START})
    if not events:
        return {"series": st, "events": [], "markets": [], "truncated": trunc_e}
    # /historical/markets takes one filter only ("filters are mutually exclusive": series_ticker + mve_filter
    # is a 400), so multivariate markets are dropped locally by mve_collection_ticker.
    hist, trunc_h = paginate(c, "historical/markets", "markets", {"series_ticker": st, "limit": 1000})
    hist = [m for m in hist if not m.get("mve_collection_ticker")]
    live, trunc_l = paginate(c, "markets", "markets", {"series_ticker": st, "limit": 1000, "mve_filter": "exclude",
                                                       "min_close_ts": TRAIN_START})
    for m in hist:
        m["_listing"] = "historical"
    for m in live:
        m["_listing"] = "live"
    return {"series": st, "events": events, "markets": hist + live, "truncated": trunc_e or trunc_h or trunc_l}


def write_series(conn, res, sinfo, cutoff, smoke_tickers=None):
    st = res["series"]
    events = {e["event_ticker"]: e for e in res["events"]}
    by_ticker = {}
    for m in res["markets"]:  # prefer the historical record when a ticker is in both listings
        t = m.get("ticker")
        if t and (t not in by_ticker or m["_listing"] == "historical"):
            by_ticker[t] = m
    by_event = defaultdict(list)
    for m in by_ticker.values():
        if m.get("event_ticker") in events and str(m.get("market_type") or "binary") == "binary":
            o = iso_ts(m.get("open_time"))
            if o is not None and o < SEAL_TS:  # a market listed in December is December information
                by_event[m["event_ticker"]].append(m)
    kept, opened_before = {}, 0
    for et, ms in by_event.items():
        if smoke_tickers is not None:
            ms = [m for m in ms if m["ticker"] in smoke_tickers]
            if not ms:
                continue
        opens = [iso_ts(m["open_time"]) for m in ms]
        closes = [iso_ts(m.get("close_time")) for m in ms if m.get("close_time")]
        eo = min(opens)
        if eo < TRAIN_START:
            opened_before += 1
            continue
        if eo > LAST_OK_TS:
            continue
        kept[et] = (ms, eo, max(closes) if closes else None)
    recurring = int((sinfo.get("frequency") in HIGH_FREQ) or len(kept) >= RECURRING_MIN_EVENTS)
    picks = set()
    if recurring:
        by_month = defaultdict(list)
        for et, (_, _, ec) in kept.items():
            by_month[utc(min(ec or LAST_OK_TS, LAST_OK_TS))[:7]].append(et)
        for ets in by_month.values():
            picks.add(min(ets, key=lambda e: hashlib.sha1(f"{SEED}|{e}".encode()).hexdigest()))
    cat = sinfo.get("category") or ""
    mrows, srows, erows = [], [], []
    for et, (ms, eo, ec) in kept.items():
        e = K.parse_event(events[et])
        prio = 0 if (not recurring or et in picks) else 1
        erows.append((et, st, e["title"], e["sub_title"], (e["category"] or cat).lower(), int(e["mutually_exclusive"]),
                      e["strike_date"], eo, ec, len(ms), recurring, int(et in picks), prio, d32_split(ec)))
        for d in ms:
            sealed = market_is_sealed(d)
            mk = K.parse_market(d, category=cat, series_ticker=st)
            if sealed:  # belt and braces: the cache already holds the redacted record
                mk.outcome = mk.resolve_time = mk.last_price = mk.bid = mk.ask = mk.volume = None
            raw = {k: d[k] for k in RAW_KEEP if k in d}
            raw.update({"event_title": e["title"], "event_sub_title": e["sub_title"],
                        "mutually_exclusive": e["mutually_exclusive"], "tags": sinfo.get("tags") or [],
                        "frequency": sinfo.get("frequency") or "", "kalshi_category": cat, "listing": d["_listing"]})
            if sealed:
                raw = {k: v for k, v in raw.items() if k not in ("result", "expiration_value", "settlement_value_dollars")}
                raw["_sealed"] = True
            mk.raw = raw
            route = "historical" if d["_listing"] == "historical" else K.route_of(d, cutoff)
            vol = K._num(d, "volume_fp", "volume")
            needs = int(iso_ts(d["open_time"]) < LAST_OK_TS and (sealed or (vol or 0) > 0))
            row = mk.to_row()
            row.update({"series_ticker": st, "event_ticker": et, "sealed": int(sealed), "route": route, "priority": prio,
                        "d32_split": d32_split(mk.close_time), "needs_candles": needs})
            mrows.append([row[c] for c in MARKET_COLS])
            if not sealed:
                res_ = str(d.get("result") or "").lower()
                srows.append((mk.id, res_, mk.outcome, iso_ts(d.get("settlement_ts")),
                              K.dollars(d.get("settlement_value_dollars")), str(d.get("expiration_value") or "")))
    n_m = len(mrows)
    with conn:
        conn.executemany(f"INSERT OR REPLACE INTO markets ({','.join(MARKET_COLS)}) VALUES "
                         f"({','.join('?' for _ in MARKET_COLS)})", mrows)
        conn.executemany("INSERT OR REPLACE INTO kalshi_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", erows)
        conn.executemany("INSERT OR REPLACE INTO kalshi_settlements VALUES (?,?,?,?,?,?)", srows)
        conn.execute("UPDATE kalshi_series SET recurring = ?, n_events = ? WHERE series_ticker = ?", (recurring, len(kept), st))
        conn.execute("INSERT OR REPLACE INTO ingest_series_done VALUES (?,?,?,?,?,?,?,?)",
                     (st, len(events), len(kept), n_m, opened_before, int(res.get("truncated", False)),
                      res.get("error"), int(time.time())))
    return len(kept), n_m


# ----------------------------------------------------------------------------- phase 3
def candle_window(open_ts, close_ts):
    end = min((close_ts or LAST_OK_TS) + DAY, LAST_OK_TS)
    return int(open_ts), int(end)


def periods(a, b):
    return (b - a) // DAY + 2


def plan_units(rows, cutoff):
    """rows: (id, ticker, series_ticker, open, close, route, settle_ts, sealed). Historical = one unit per market;
    live = batches of <= 100 tickers and <= 10,000 periods."""
    units, live = [], []
    for r in rows:
        mid, t, st, o, c, route, settle, sealed = r
        a, b = candle_window(o, c)
        if b <= a:
            units.append(("skip", [r], a, b))
            continue
        hist = route == "historical" or (not sealed and settle is not None and settle < cutoff)
        if hist:
            units.append(("historical", [r], a, b))
        else:
            live.append((r, a, b))
    live.sort(key=lambda x: (x[1], x[2]))
    cur, ca, cb = [], None, None
    for r, a, b in live:
        na, nb = (a, b) if not cur else (min(ca, a), max(cb, b))
        if cur and (len(cur) >= 100 or (len(cur) + 1) * periods(na, nb) > 10_000):
            units.append(("batch", cur, ca, cb))
            cur, na, nb = [], a, b
        cur.append(r)
        ca, cb = na, nb
    if cur:
        units.append(("batch", cur, ca, cb))
    return units


def fetch_unit(c, unit):
    """Returns [(market_id, route, candle_dicts or None, error)]."""
    kind, rows, a, b = unit
    out = []
    if kind == "skip":
        return [(r[0], "skip", [], None) for r in rows]
    if kind == "batch":
        try:
            body = c.get("markets/candlesticks", {"market_tickers": ",".join(r[1] for r in rows), "start_ts": a,
                                                  "end_ts": b, "period_interval": 1440})
            got = {e.get("market_ticker"): e.get("candlesticks") or [] for e in body.get("markets") or []}
        except (BadRequest, NotFound) as e:
            got, err = None, str(e)[:200]
        for r in rows:
            cs = got.get(r[1]) if got is not None else None
            settled = not r[7] and r[6] is not None
            if cs is None or (not cs and settled):  # missing, or settled and maybe moved to /historical/
                out.extend(fetch_unit(c, ("single_fallback", [r], *candle_window(r[3], r[4]))))
            else:
                out.append((r[0], "batch", cs, None))
        return out
    r = rows[0]
    mid, t, st, o, cl, route, settle, sealed = r
    order = ["historical", "live"] if kind == "historical" else ["live", "historical"]
    if kind == "single_fallback" and (sealed or settle is None):
        order = ["live"]  # never final before the cutoff: no historical candles exist
    last_err = None
    for rt in order:
        path = f"historical/markets/{t}/candlesticks" if rt == "historical" else f"series/{st}/markets/{t}/candlesticks"
        try:
            body = c.get(path, {"start_ts": a, "end_ts": b, "period_interval": 1440})
            cs = body.get("candlesticks") or []
            if cs or rt == order[-1]:
                return [(mid, rt, cs, None)]
        except (NotFound, BadRequest) as e:
            last_err = str(e)[:200]
    return [(mid, order[-1], None, last_err)]


def write_candles(conn, results):
    crow, prow, srow = [], [], []
    now = int(time.time())
    for mid, route, cs, err in results:
        if cs is None:
            srow.append((mid, route, 0, 0, "error", err, now))
            continue
        cs = [x for x in cs if int(x.get("end_period_ts") or 0) < SEAL_TS]
        candles = K.parse_candles({"candlesticks": cs})
        ruled = K.rule_prices(candles)
        for cd, r in zip(candles, ruled):
            crow.append((mid, cd.ts, cd.bid, cd.ask, cd.last, cd.volume, cd.open_interest, r.price, r.raw_price,
                         r.source, r.last_trade_ts))
        pts = K.parse_candlesticks(mid, {"candlesticks": cs})
        prow.extend((p.market_id, p.ts, p.price, p.bid, p.ask, p.volume) for p in pts)
        srow.append((mid, route, len(candles), len(pts), "ok" if candles else "empty", None, now))
    with conn:
        conn.executemany("INSERT OR REPLACE INTO kalshi_candles VALUES (?,?,?,?,?,?,?,?,?,?,?)", crow)
        conn.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?)", prow)
        conn.executemany("INSERT OR REPLACE INTO ingest_candle_status VALUES (?,?,?,?,?,?,?)", srow)
    return len(prow)


# ----------------------------------------------------------------------------- runner
class Runner:
    def __init__(self, args):
        self.a = args
        self.t0 = time.time()
        self.log = Log(os.path.join(args.raw, "ingest.log"))
        self.progress_path = os.path.join(args.raw, "progress.json")
        self.last_progress = 0.0

    def progress(self, phase, force=False, **kw):
        if not force and time.time() - self.last_progress < 60:
            return
        self.last_progress = time.time()
        el = time.time() - self.t0
        n, k = self.c.window_stats()
        st = dict(self.c.stats)
        p = {"run_id": self.run_id, "pid": os.getpid(), "phase": phase, "updated": utc(int(time.time())),
             "session_started": utc(int(self.t0)), "session_elapsed_s": round(el), "rps_limit": self.c.rps,
             "session_req_per_s": round(st["requests"] / max(el, 1), 3), "window_10min": {"attempts": n, "n429": k},
             "client": st, **kw}
        tmp = self.progress_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(p, f, indent=1)
        os.replace(tmp, self.progress_path)
        self.log(f"[{phase}] " + " ".join(f"{k}={v}" for k, v in kw.items()) +
                 f" req={st['requests']} ok={st['ok']} hits={st['cache_hits']} 429={st['n429']} 5xx={st['n5xx']} "
                 f"net={st['net_err']} 404={st['n404']} 400={st['n400']} rate={st['requests'] / max(el, 1):.2f}/s "
                 f"limit={self.c.rps:.2f}/s win429={k}/{n}")

    def preflight(self):
        a = self.a
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(a.db)) or ".").free
        if free < 10 * 2**30:
            raise SystemExit(f"STOP: only {free / 2**30:.1f} GB free on the db drive (< 10 GB)")
        if a.resume or a.finalize_only:
            if not os.path.exists(a.db):
                raise SystemExit(f"STOP: --resume/--finalize-only but {a.db} does not exist")
            return False
        if os.path.exists(a.db):
            raise SystemExit(f"STOP: {a.db} already exists (use --resume to continue a run)")
        if os.path.isdir(a.raw) and os.listdir(a.raw):
            raise SystemExit(f"STOP: {a.raw} exists and is not empty")
        return True

    def run(self):
        a = self.a
        new = self.preflight()
        os.makedirs(a.raw, exist_ok=True)
        self.c = RawClient(a.raw, rps=a.rps, log=self.log)
        self.conn = open_db(a.db, create=new)
        if new:
            self.run_id = f"kalshi-ingest-{int(time.time())}"
            meta_set(self.conn, "run_id", self.run_id)
            meta_set(self.conn, "started", utc(int(self.t0)))
            meta_set(self.conn, "args", vars(a))
            self.conn.commit()
        else:
            self.run_id = meta_get(self.conn, "run_id")
            pj = json.load(open(self.progress_path)) if os.path.exists(self.progress_path) else {}
            if pj.get("run_id") not in (None, self.run_id):
                raise SystemExit(f"STOP: {self.progress_path} belongs to run {pj.get('run_id')}, db to {self.run_id}")
        sessions = meta_get(self.conn, "sessions", [])
        sessions.append({"pid": os.getpid(), "started": utc(int(self.t0)), "mode": "finalize" if a.finalize_only else
                         ("resume" if a.resume else "new")})
        meta_set(self.conn, "sessions", sessions)
        self.conn.commit()
        self.log(f"START run={self.run_id} pid={os.getpid()} db={a.db} raw={a.raw} rps={a.rps} "
                 f"mode={sessions[-1]['mode']} smoke={a.smoke}")
        code = 0
        try:
            if not a.finalize_only:
                self.phase_series()
                self.phase_candles()
        except StopIngest as e:
            self.log(f"STOPPED CLEANLY (429s persist): {e}. Resume later with --resume.")
            code = 3
        finally:
            self.save_counters()
        if code == 0:
            self.finalize()
        return code

    def save_counters(self):
        tot = meta_get(self.conn, "client_totals", {})
        for k, v in self.c.stats.items():
            tot[k] = tot.get(k, 0) + v
        self.c.stats = {k: 0 for k in self.c.stats}
        meta_set(self.conn, "client_totals", tot)
        self.conn.commit()

    # ---------------------------------------------------------------- phase 1+2
    def phase_series(self):
        c, conn = self.c, self.conn
        cut = c.get("historical/cutoff")
        self.cutoff = iso_ts(cut.get("market_settled_ts"))
        meta_set(conn, "historical_cutoff_first_read", cut) if meta_get(conn, "historical_cutoff_first_read") is None else None
        series = c.get("series")["series"]
        groups = Counter()
        rows = []
        for s in series:
            g = classify(s)
            groups[g] += 1
            if g == "core":
                rows.append((s["ticker"], s.get("title") or "", s.get("category") or "", s.get("frequency") or "",
                             json.dumps(s.get("tags") or []), "core", None, None))
        meta_set(conn, "series_counts", dict(groups))
        with conn:
            conn.executemany("INSERT OR IGNORE INTO kalshi_series VALUES (?,?,?,?,?,?,?,?)", rows)
        sinfo = {s["ticker"]: s for s in series if classify(s) == "core"}
        smoke = None
        if self.a.smoke:
            smoke = self.smoke_sample(sinfo)
            todo_series = sorted({st for st, _ in smoke})
            self.smoke_tickers = {t for _, t in smoke}
        else:
            todo_series = sorted(sinfo)
            self.smoke_tickers = None
        done = {r[0] for r in conn.execute("SELECT series_ticker FROM ingest_series_done WHERE error IS NULL")}
        todo = [s for s in todo_series if s not in done]
        self.log(f"series: {dict(groups)}; core to list {len(todo)} of {len(todo_series)} (cutoff {utc(self.cutoff)})")
        n_ev = n_m = 0
        s0 = (time.time(), len(todo_series) - len(todo))
        with ThreadPoolExecutor(WORKERS) as ex:
            it = iter(todo)
            fut = {}
            for st in it:
                fut[ex.submit(list_series, c, st)] = st
                if len(fut) >= WORKERS * 3:
                    break
            while fut:
                ready, _ = wait(fut, return_when=FIRST_COMPLETED)
                for f in ready:
                    st = fut.pop(f)
                    try:
                        res = f.result()
                    except StopIngest:
                        ex.shutdown(cancel_futures=True)
                        raise
                    except Exception as e:  # record; a resume retries it
                        res = {"series": st, "events": [], "markets": [], "error": f"{type(e).__name__}: {str(e)[:200]}"}
                        self.log(f"series {st} failed: {res['error']}")
                    if res.get("error"):
                        with conn:
                            conn.execute("INSERT OR REPLACE INTO ingest_series_done VALUES (?,?,?,?,?,?,?,?)",
                                         (st, 0, 0, 0, 0, 0, res["error"], int(time.time())))
                    else:
                        e_, m_ = write_series(conn, res, sinfo[st], self.cutoff, self.smoke_tickers)
                        n_ev += e_
                        n_m += m_
                    nxt = next(it, None)
                    if nxt is not None:
                        fut[ex.submit(list_series, c, nxt)] = nxt
                if time.time() - self.last_progress >= 60:
                    d = conn.execute("SELECT COUNT(*) FROM ingest_series_done").fetchone()[0]
                    sps = (d - s0[1]) / max(time.time() - s0[0], 1)
                    eta = utc(int(time.time() + (len(todo_series) - d) / sps)) if sps > 0 else None
                    self.progress("series", series_done=d, series_total=len(todo_series), events_kept_session=n_ev,
                                  markets_session=n_m, series_eta_utc=eta)
        errs = conn.execute("SELECT COUNT(*) FROM ingest_series_done WHERE error IS NOT NULL").fetchone()[0]
        if errs and not getattr(self, "_series_retried", False):
            self._series_retried = True
            self.log(f"retrying {errs} failed series once")
            return self.phase_series()
        self.progress("series", force=True, series_done=len(todo_series), series_errors=errs)
        if errs:
            self.log(f"WARNING {errs} series failed to list; a --resume retries them")

    def smoke_sample(self, sinfo):
        """Seeded sample of core markets from the scoping cache (metadata already seen in K2):
        20 historical-settled, 15 live-settled before Dec, 15 open/sealed, all with event open in range."""
        pools = defaultdict(list)
        for line in open(SCOPE_PARSED, encoding="utf-8"):
            r = json.loads(line)
            if r.get("mode") != "full" or r["series"] not in sinfo:
                continue
            opens = defaultdict(list)
            for m in r["markets"]:
                if m.get("open_time"):
                    opens[m.get("event_ticker")].append(iso_ts(m["open_time"]))
            for m in r["markets"]:
                eo = min(opens.get(m.get("event_ticker")) or [0])
                if not (TRAIN_START <= eo <= LAST_OK_TS) or iso_ts(m.get("open_time")) >= SEAL_TS:
                    continue
                if m.get("_sealed"):
                    pools["sealed"].append((r["series"], m["ticker"]))
                elif m.get("_src") == "historical":
                    pools["historical"].append((r["series"], m["ticker"]))
                else:
                    pools["live_settled"].append((r["series"], m["ticker"]))
        rng = random.Random(SEED)
        n = self.a.smoke
        want = {"historical": round(n * 0.4), "live_settled": round(n * 0.3)}
        want["sealed"] = n - sum(want.values())
        out = []
        for k in ("historical", "live_settled", "sealed"):
            pool = sorted(set(pools[k]))
            out += rng.sample(pool, min(want[k], len(pool)))
        meta_set(self.conn, "smoke_sample", {"pools": {k: len(v) for k, v in pools.items()}, "sample": out})
        self.conn.commit()
        self.log(f"smoke sample: {len(out)} markets from pools {{{', '.join(f'{k}: {len(v)}' for k, v in pools.items())}}}")
        return out

    # ---------------------------------------------------------------- phase 3
    def phase_candles(self):
        c, conn = self.c, self.conn
        total = conn.execute("SELECT COUNT(*) FROM markets WHERE needs_candles = 1").fetchone()[0]
        if self.a.retry_errors:
            with conn:
                n = conn.execute("DELETE FROM ingest_candle_status WHERE status = 'error'").rowcount
            self.log(f"retrying candles for {n} markets that failed before")
        # Routing uses the cutoff read at the start of this session; a market that moved to /historical/
        # since then is caught by the fallbacks in fetch_unit.
        cutoff = self.cutoff
        self._c0 = (time.time(), conn.execute("SELECT COUNT(*) FROM ingest_candle_status").fetchone()[0])
        chunk = 3000
        while True:
            rows = conn.execute(
                "SELECT m.id, m.token_id, m.series_ticker, m.open_time, m.close_time, m.route, s.settlement_ts, m.sealed "
                "FROM markets m LEFT JOIN kalshi_settlements s ON s.market_id = m.id "
                "LEFT JOIN ingest_candle_status cs ON cs.market_id = m.id "
                "WHERE m.needs_candles = 1 AND cs.status IS NULL "
                "ORDER BY m.priority, m.close_time, m.id LIMIT ?", (chunk,)).fetchall()
            if not rows:
                break
            units = plan_units(rows, cutoff)
            with ThreadPoolExecutor(WORKERS) as ex:
                it = iter(units)
                fut = {}
                for u in it:
                    fut[ex.submit(fetch_unit, c, u)] = u
                    if len(fut) >= WORKERS * 3:
                        break
                while fut:
                    ready, _ = wait(fut, return_when=FIRST_COMPLETED)
                    for f in ready:
                        u = fut.pop(f)
                        try:
                            res = f.result()
                        except StopIngest:
                            ex.shutdown(cancel_futures=True)
                            raise
                        except Exception as e:
                            res = [(r[0], u[0], None, f"{type(e).__name__}: {str(e)[:200]}") for r in u[1]]
                        write_candles(conn, res)
                        nxt = next(it, None)
                        if nxt is not None:
                            fut[ex.submit(fetch_unit, c, nxt)] = nxt
                    self.candle_progress(total)
        self.candle_progress(total, force=True)

    def candle_progress(self, total, force=False):
        if not force and time.time() - self.last_progress < 60:
            return
        conn = self.conn
        st = dict(conn.execute("SELECT status, COUNT(*) FROM ingest_candle_status GROUP BY status").fetchall())
        done = sum(st.values())
        rem = dict(conn.execute("SELECT m.priority, COUNT(*) FROM markets m LEFT JOIN ingest_candle_status cs ON "
                                "cs.market_id = m.id WHERE m.needs_candles = 1 AND cs.status IS NULL "
                                "GROUP BY m.priority").fetchall())
        el = time.time() - self.t0
        rate = self.c.stats["ok"] / max(el, 1)
        t_c0, done0 = self._c0
        mk_per_s = (done - done0) / max(time.time() - t_c0, 1)
        remaining = sum(rem.values())
        eta = utc(int(time.time() + remaining / mk_per_s)) if mk_per_s > 0 else None
        self.progress("candles", force=force, markets_done=done, markets_total=total, status=st,
                      remaining_by_priority=rem, markets_per_s=round(mk_per_s, 3), eta_utc=eta,
                      ok_req_per_s=round(rate, 3))

    # ---------------------------------------------------------------- phase 4
    def finalize(self):
        conn, a = self.conn, self.a
        self.log("FINALIZE: sealed-date check, price check, raw-cache scan, counts, hash")
        sv = sealed_violations(conn)
        pv = price_violations(conn)
        raw_scan = scan_raw_cache(a.raw)
        q = lambda s, *p: conn.execute(s, p).fetchall()  # noqa: E731
        counts = {
            "series": meta_get(conn, "series_counts"),
            "series_listed": q("SELECT COUNT(*), SUM(error IS NOT NULL), SUM(truncated), SUM(n_events_opened_before) "
                               "FROM ingest_series_done")[0],
            "events_by_category": dict(q("SELECT category, COUNT(*) FROM kalshi_events GROUP BY category")),
            "events_by_split": dict(q("SELECT d32_split, COUNT(*) FROM kalshi_events GROUP BY d32_split")),
            "events_by_priority": dict(q("SELECT priority, COUNT(*) FROM kalshi_events GROUP BY priority")),
            "events_mutually_exclusive": q("SELECT COUNT(*) FROM kalshi_events WHERE mutually_exclusive = 1")[0][0],
            "markets_by_category": dict(q("SELECT category, COUNT(*) FROM markets GROUP BY category")),
            "markets_by_split": dict(q("SELECT d32_split, COUNT(*) FROM markets GROUP BY d32_split")),
            "markets_sealed": q("SELECT COUNT(*) FROM markets WHERE sealed = 1")[0][0],
            "markets_needing_candles": q("SELECT COUNT(*) FROM markets WHERE needs_candles = 1")[0][0],
            "candle_status": dict(q("SELECT status, COUNT(*) FROM ingest_candle_status GROUP BY status")),
            "candle_status_by_route": [list(r) for r in q("SELECT route, status, COUNT(*) FROM ingest_candle_status "
                                                          "GROUP BY route, status")],
            "candles_by_category": dict(q("SELECT m.category, COUNT(*) FROM kalshi_candles c JOIN markets m ON "
                                          "m.id = c.market_id GROUP BY m.category")),
            "candles_by_split": dict(q("SELECT m.d32_split, COUNT(*) FROM kalshi_candles c JOIN markets m ON "
                                       "m.id = c.market_id GROUP BY m.d32_split")),
            "prices_by_category": dict(q("SELECT m.category, COUNT(*) FROM prices p JOIN markets m ON m.id = p.market_id "
                                         "GROUP BY m.category")),
            "prices_by_split": dict(q("SELECT m.d32_split, COUNT(*) FROM prices p JOIN markets m ON m.id = p.market_id "
                                      "GROUP BY m.d32_split")),
            "price_rule_sources": dict(q("SELECT rule_source, COUNT(*) FROM kalshi_candles GROUP BY rule_source")),
            "settlements_by_category": dict(q("SELECT m.category, COUNT(*) FROM kalshi_settlements s JOIN markets m ON "
                                              "m.id = s.market_id GROUP BY m.category")),
            "settlements_by_split": dict(q("SELECT m.d32_split, COUNT(*) FROM kalshi_settlements s JOIN markets m ON "
                                           "m.id = s.market_id GROUP BY m.d32_split")),
            "settlement_results": dict(q("SELECT result, COUNT(*) FROM kalshi_settlements GROUP BY result")),
            "store": None,
        }
        complete = (counts["series_listed"][1] or 0) == 0 and q(
            "SELECT COUNT(*) FROM markets m LEFT JOIN ingest_candle_status cs ON cs.market_id = m.id "
            "WHERE m.needs_candles = 1 AND cs.status IS NULL")[0][0] == 0
        meta_set(conn, "finished", utc(int(time.time())))
        totals = meta_get(conn, "client_totals", {})
        conn.commit()
        conn.close()
        store = MarketStore(a.db, readonly=True)  # loads through the repo's MarketStore
        counts["store"] = store.count()
        store.close()
        digest = sha256(a.db)
        sessions = None
        c2 = sqlite3.connect(f"file:{os.path.abspath(a.db)}?mode=ro", uri=True)
        sessions = json.loads(c2.execute("SELECT value FROM ingest_meta WHERE key='sessions'").fetchone()[0])
        started = json.loads(c2.execute("SELECT value FROM ingest_meta WHERE key='started'").fetchone()[0])
        cut = json.loads(c2.execute("SELECT value FROM ingest_meta WHERE key='historical_cutoff_first_read'").fetchone()[0])
        c2.close()
        if sha256(a.db) != digest:
            raise RuntimeError("kalshi.db changed while hashing")
        out = {
            "run_id": self.run_id, "db": os.path.abspath(a.db), "sha256": digest, "bytes": os.path.getsize(a.db),
            "complete": complete, "smoke": a.smoke, "start_time": started, "end_time": utc(int(time.time())),
            "sessions": sessions, "historical_cutoff_first_read": cut,
            "checks": {"sealed_date": {"pass": not sv, "violations": sv},
                       "price_range": {"pass": not pv, "violations": pv},
                       "raw_cache_scan": {"pass": raw_scan["files_with_violations"] == 0, **raw_scan}},
            "requests": totals, "n429": totals.get("n429", 0),
            "seal": {"first_sealed_ts": SEAL_TS, "last_candle_end_ts": LAST_OK_TS},
            "counts": counts,
            "notes": "D-32 split = primary split by close date (train 2025-07-01..2026-08-31, val 09-08..09-30, "
                     "dev 10-08..10-31; gap/nov/sealed otherwise). Events kept: first market opened in "
                     "[2025-07-01, 2026-11-30]. Sealed markets: metadata + pre-December candles, no result.",
        }
        with open(a.done, "w") as f:
            json.dump(out, f, indent=1, default=str)
        self.log(f"DONE sha256={digest} complete={complete} sealed_check={'PASS' if not sv else 'FAIL'} "
                 f"price_check={'PASS' if not pv else 'FAIL'} raw_scan={'PASS' if not raw_scan['files_with_violations'] else 'FAIL'} "
                 f"-> {a.done}")
        with open(self.progress_path, "w") as f:
            json.dump({"run_id": self.run_id, "pid": os.getpid(), "phase": "done", "updated": utc(int(time.time())),
                       "done_json": a.done, "sha256": digest}, f, indent=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--raw", default=DEFAULT_RAW)
    p.add_argument("--done", default=DEFAULT_DONE)
    p.add_argument("--rps", type=float, default=K.DEFAULT_RPS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--finalize-only", action="store_true")
    p.add_argument("--retry-errors", action="store_true", help="retry markets whose candles failed (once per session)")
    p.add_argument("--smoke", type=int, default=0, help="seeded sample of N core markets instead of the full pull")
    a = p.parse_args(argv)
    r = Runner(a)
    try:
        return r.run()
    except SystemExit:
        raise
    except BaseException:
        os.makedirs(a.raw, exist_ok=True)
        Log(os.path.join(a.raw, "ingest.log"))("CRASH\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    sys.exit(main())
