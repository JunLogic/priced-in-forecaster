"""The seeded 300-question pastcast sample (Kalshi + Polymarket, 2026, as-of <= 2026-11-30, D-54 excluded).

Built from kalshi.db / pm.db opened read-only. Only these fields are read: event and series ids, titles, category,
open/close times, and (Kalshi) the settlement TIME of any market of the event, used only to require "resolved, and
resolved after as-of". Outcomes, results and prices are never selected.

Unit: one question per Kalshi event (event title) or per Polymarket event slug (title of its lowest-id market).
As-of: 00:00 UTC on a date of the plan grid (``plan.asof_grid``), at least 1 day after open and at least 7 days
before close and before settlement. Sports, weather and recurring price ladders are not asked (news cannot move them).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from . import config as C
from .plan import asof_grid

KALSHI_DB = Path(r"E:\priced-in-pc\kalshi.db")
PM_DB = Path(r"E:\priced-in-pc\pm.db")
KALSHI_DENY_CATEGORIES = {"climate and weather", "sports"}
PM_DENY = re.compile(r"sport|esport|tennis|soccer|wimbledon|us open|mls|wta|nfl|nba|mlb|nhl|mvp|\blol\b|gaming|fifa|"
                     r"football|bitcoin|ethereum|crypto|token|price milestone|fdv|airdrop|derivative|rewards|lighter|"
                     r"hyperliquid|pre-market|weather|yearly|^la$|solana|golf|ufc|f1|cricket", re.I)
KALSHI_QUOTA, PM_QUOTA = 240, 60
MAX_PER_DATE = 8
MAX_PER_SERIES = 2
MAX_CATEGORY_SHARE = 0.30


def _ts(dt: datetime) -> int:
    return int(dt.timestamp())


def _eligible_dates(open_t: int, close_t: int, settle_t: Optional[int]) -> list[datetime]:
    out = []
    for d in asof_grid():
        t = _ts(d)
        if t < open_t + 86400 or t + C.HORIZON_DAYS * 86400 > close_t:
            continue
        if settle_t is not None and t >= settle_t:
            continue
        out.append(d)
    return out


def kalshi_candidates(con: sqlite3.Connection) -> list[dict]:
    lo, hi = _ts(C.SAMPLE_MIN_DATE), _ts(C.SAMPLE_MAX_DATE)
    rows = con.execute(
        "SELECT event_ticker, series_ticker, title, sub_title, category, open_time, close_time FROM kalshi_events "
        "WHERE recurring = 0 AND close_time >= ? AND open_time <= ? AND title IS NOT NULL ORDER BY event_ticker",
        (lo, hi)).fetchall()
    out = []
    for ev, ser, title, sub, cat, ot, ct in rows:
        if cat in KALSHI_DENY_CATEGORIES or not ot or not ct:
            continue
        out.append({"venue": "kalshi", "event": ev, "series": ser, "category": cat, "title": title, "sub_title": sub,
                    "open_time": ot, "close_time": ct})
    return out


def kalshi_settle_time(con: sqlite3.Connection, event: str) -> Optional[int]:
    r = con.execute("SELECT min(settlement_ts) FROM kalshi_settlements WHERE market_id >= ? AND market_id < ?",
                    (f"kalshi:{event}-", f"kalshi:{event}.")).fetchone()
    return r[0]


def pm_candidates(con: sqlite3.Connection) -> list[dict]:
    lo, hi = _ts(C.SAMPLE_MIN_DATE), _ts(C.SAMPLE_MAX_DATE)
    rows = con.execute(
        "SELECT series, category, min(id), min(title), min(open_time), max(close_time), min(resolve_time) FROM markets "
        "WHERE outcome IS NOT NULL AND series IS NOT NULL AND close_time >= ? AND open_time <= ? "
        "GROUP BY series ORDER BY series", (lo, hi)).fetchall()
    out = []
    for ser, cat, mid, title, ot, ct, rt in rows:
        if PM_DENY.search(cat or "") or not ot or not ct:
            continue
        out.append({"venue": "polymarket", "event": ser, "series": ser, "category": cat or "", "title": title,
                    "sub_title": "", "open_time": ot, "close_time": ct, "resolve_time": rt, "market_id": mid})
    return out


def draw(cands: list[dict], quota: int, rng: random.Random, settle_fn, used_dates: Counter, excl) -> list[dict]:
    cands = list(cands)
    rng.shuffle(cands)
    cat_n, ser_n, chosen = Counter(), Counter(), []
    for c in cands:
        if len(chosen) >= quota:
            break
        if excl.has_event(c["event"]) or excl.has_event(c["series"]):
            continue
        if cat_n[c["category"]] >= max(3, int(quota * MAX_CATEGORY_SHARE)) or ser_n[c["series"]] >= MAX_PER_SERIES:
            continue
        settle = settle_fn(c)
        if settle is None and c["venue"] == "kalshi":
            continue  # not resolved
        dates = [d for d in _eligible_dates(c["open_time"], c["close_time"], settle) if used_dates[d] < MAX_PER_DATE]
        if not dates:
            continue
        d = dates[rng.randrange(len(dates))]
        used_dates[d] += 1
        cat_n[c["category"]] += 1
        ser_n[c["series"]] += 1
        q = " ".join(x for x in [c["title"], c["sub_title"]] if x and not re.fullmatch(r"In \d{4}", x.strip()))
        chosen.append({"venue": c["venue"], "event": c["event"], "category": c["category"],
                       "as_of": d.date().isoformat(), "question": q.strip(),
                       "open_date": datetime.fromtimestamp(c["open_time"], C.UTC).date().isoformat(),
                       "close_date": datetime.fromtimestamp(c["close_time"], C.UTC).date().isoformat()})
    return chosen


def build_sample(kalshi_db: Path = KALSHI_DB, pm_db: Path = PM_DB, seed: int = C.SAMPLE_SEED) -> list[dict]:
    from implied.forecaster.exclusions import check_events, load_exclusions

    excl = load_exclusions()
    rng = random.Random(seed)
    used = Counter()
    k = sqlite3.connect(f"file:{Path(kalshi_db).as_posix()}?mode=ro", uri=True)
    p = sqlite3.connect(f"file:{Path(pm_db).as_posix()}?mode=ro", uri=True)
    try:
        kc, pc = kalshi_candidates(k), pm_candidates(p)
        qk = draw(kc, KALSHI_QUOTA, rng, lambda c: kalshi_settle_time(k, c["event"]), used, excl)
        qp = draw(pc, C.N_QUESTIONS - len(qk), rng,
                  lambda c: c["resolve_time"] if c.get("resolve_time") else None, used, excl)
        if len(qk) + len(qp) < C.N_QUESTIONS:  # top up from Kalshi if Polymarket ran short
            have = {q["event"] for q in qk}
            extra = draw([c for c in kc if c["event"] not in have], C.N_QUESTIONS - len(qk) - len(qp), rng,
                         lambda c: kalshi_settle_time(k, c["event"]), used, excl)
            qk += extra
    finally:
        k.close()
        p.close()
    out = sorted(qk + qp, key=lambda q: (q["as_of"], q["venue"], q["event"]))
    for i, q in enumerate(out):
        q["qid"] = f"nq{i:03d}"
    check_events([q["event"] for q in out], "news_corpus question sample")  # D-54 guard: raises if any is excluded
    assert all(q["as_of"] <= "2026-11-30" for q in out)  # D-49
    return out


def cli_main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.news sample")
    ap.add_argument("--out", default=str(C.EVAL_DIR / "questions.json"))
    ap.add_argument("--seed", type=int, default=C.SAMPLE_SEED)
    a = ap.parse_args(argv)
    qs = build_sample(seed=a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"seed": a.seed, "n": len(qs), "questions": qs}, indent=1, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"n": len(qs), "by_venue": Counter(q["venue"] for q in qs),
                      "by_category": Counter(q["category"] for q in qs).most_common(12),
                      "distinct_as_of": len({q["as_of"] for q in qs})}, indent=1))
    return 0
