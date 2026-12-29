"""Can expected_expiration_time be a deadline source? And the seeded sample for the deadline hand check.

    python scripts/kalshi_confirm/check_deadline_sources.py [--raw E:\\priced-in-pc\\kalshi_raw]

Read-only, no network. This is a measurement script: it reads settlement-time facts (close_time, settlement_ts,
expected_expiration_time) that task and context code must not read.

"Eligible window markets": core non-sports events opened 2026-07-01 to 11-30 and kept by the D-49 cap; candles
pulled; at least 5,000 contracts before December (lifetime volume if final, else the candle sum); and at least one
as-of from 2026-09-01 to 11-23 with a price at most 4 days old and one at as-of + 7 at most 2 days old.
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import os
import random
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from implied.data.kalshi_deadlines import stated_deadline, ticker_date
from implied.data.models import to_ts
from implied.forecaster.splits import SPORTS
from implied.forecaster.world import DAY

DEFAULT_DB = r"E:\priced-in-pc\kalshi.db"
SEED, HAND_CHECK = 20261205, 40
SEAL, JULY = to_ts("2026-12-01"), to_ts("2026-07-01")
AS_OFS = range(to_ts("2026-09-01"), to_ts("2026-11-23") + 1, DAY)
VERSION_FIELDS = ("expected_expiration_time", "close_time", "title", "yes_sub_title", "rules_primary",
                  "rules_secondary")


def window_sets(db: sqlite3.Connection) -> tuple[list[str], list[str]]:
    """``(eligible, all capped window markets)``."""
    series = {r[0]: (r[1], json.loads(r[2] or "[]"), r[3])
              for r in db.execute("SELECT series_ticker, category, tags, scope FROM kalshi_series")}

    def core(st):
        category, tags, scope = series.get(st, ("", [], ""))
        return scope == "core" and not ({str(t).lower() for t in tags} | {str(category).lower()}) & SPORTS

    events = {et for et, st, recurring, pick in db.execute(
        "SELECT event_ticker, series_ticker, recurring, cap_pick FROM kalshi_events WHERE open_time >= ? AND "
        "open_time < ?", (JULY, SEAL)) if core(st) and (not recurring or pick)}
    status = dict(db.execute("SELECT market_id, status FROM ingest_candle_status"))
    capped, eligible = [], []
    rows = db.execute("SELECT id, event_ticker, open_time, close_time, volume FROM markets ORDER BY id").fetchall()
    for mid, event, opened, close, volume in rows:
        if event not in events or opened is None or opened >= SEAL:
            continue
        capped.append(mid)
        if status.get(mid) != "ok":
            continue
        if volume is None:
            volume = db.execute("SELECT total(volume) FROM kalshi_candles WHERE market_id = ? AND ts < ?",
                                (mid, SEAL)).fetchone()[0]
        if volume < 5000:
            continue
        ts = [r[0] for r in db.execute("SELECT ts FROM prices WHERE market_id = ? AND ts < ? ORDER BY ts", (mid, SEAL))]

        def priced(t, age):
            i = bisect.bisect_right(ts, t) - 1
            return i >= 0 and t - ts[i] <= age

        if any(opened <= t and not (close is not None and close <= t) and priced(t, 4 * DAY)
               and priced(t + 7 * DAY, 2 * DAY) for t in AS_OFS):
            eligible.append(mid)
    return eligible, capped


def read_markets(db: sqlite3.Connection, ids: list[str]) -> dict[str, dict]:
    settled = dict(db.execute("SELECT market_id, settlement_ts FROM kalshi_settlements WHERE settlement_ts < ?", (SEAL,)))
    out = {}
    for mid in ids:
        title, rules, event, opened, close, raw = db.execute(
            "SELECT title, rules, event_ticker, open_time, close_time, raw FROM markets WHERE id = ?", (mid,)).fetchone()
        raw = json.loads(raw)
        deadline, source = stated_deadline(title, rules or "", event, opened)
        out[mid] = dict(title=title, rules=rules or "", event=event, open=opened, close=close, deadline=deadline,
                        source=source, expected=to_ts(raw.get("expected_expiration_time")),
                        can_close_early=bool(raw.get("can_close_early")), settled=settled.get(mid))
    return out


def cached_versions(raw_dir: str, ids: list[str]) -> dict:
    """Every record of each market in the raw response cache (candle responses carry no market records)."""
    want = {i.split(":", 1)[1]: i for i in ids}
    found = defaultdict(list)
    for sub in ("events", "markets", "historical"):
        for path in Path(raw_dir, sub).rglob("*.json.gz"):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                doc = json.load(f)
            body = doc.get("body") or {}
            records = list(body.get("markets") or [])
            records += [m for e in body.get("events") or [] for m in e.get("markets") or []]
            for m in records + ([body["market"]] if isinstance(body.get("market"), dict) else []):
                if m.get("ticker") in want:
                    found[want[m["ticker"]]].append((doc.get("fetched"), tuple(m.get(k) for k in VERSION_FIELDS)))
    return found


def version_report(found: dict, ids: list[str]) -> dict:
    out, gaps = Counter(markets=len(ids)), []
    for mid in ids:
        v = found.get(mid, [])
        out[f"markets_with_{len(v)}_records"] += 1
        if len(v) > 1:
            gaps.append(max(x[0] for x in v) - min(x[0] for x in v))
            for j, name in enumerate(VERSION_FIELDS):
                out[f"differs_{name}"] += len({json.dumps(x[1][j]) for x in v}) > 1
    gaps.sort()
    return {**out, "seconds_between_records_median_max": [gaps[len(gaps) // 2], gaps[-1]] if gaps else None}


def expected_report(info: dict, ids: list[str]) -> dict:
    c = Counter(markets=len(ids))
    for mid in ids:
        x = info[mid]
        c[f"deadline_source_{x['source']}"] += 1
        expected, close = x["expected"], x["close"]
        if expected is None:
            continue
        early = bool(x["can_close_early"] and x["settled"] and close is not None and expected - close > 3 * DAY)
        if x["source"] in ("title", "rules"):
            gap = (datetime.fromtimestamp(expected, timezone.utc).date() - x["deadline"]).days
            kind = "closed_early" if early else "other"
            c["text_deadline_and_expected"] += 1
            c[f"text_deadline_{kind}"] += 1
            if abs(gap) > 3:
                c["disagree_over_3_days"] += 1
                c[f"disagree_over_3_days_{kind}"] += 1
                c["expected_later" if gap > 0 else "expected_earlier"] += 1
        if x["settled"] and close is not None:
            c["settled"] += 1
            c["settled_close_over_3_days_before_expected"] += expected - close > 3 * DAY
        # arbitrary seconds are not a time anyone schedules: schedules end in :00 or :59
        if expected % 60 not in (0, 59):
            c["expected_with_arbitrary_seconds"] += 1
            c["arbitrary_seconds_and_settled"] += bool(x["settled"])
            c["arbitrary_seconds_equal_to_close_within_60s"] += close is not None and abs(expected - close) <= 60
        if not x["settled"]:
            c["unsettled_with_expected"] += 1
    return dict(sorted(c.items()))


def override_report(info: dict, ids: list[str]) -> dict:
    """How often a stated period gave way to an earlier ticker date, and how many rules carry later amendments."""
    c = Counter()
    for mid in ids:
        x = info[mid]
        coded, precision = ticker_date(x["event"])
        if x["source"] == "ticker" and stated_deadline(x["title"], x["rules"], "X", x["open"])[1] in ("title", "rules"):
            c["text_period_replaced_by_earlier_ticker_date"] += 1
            c["of_which_ticker_day_is_1st_to_3rd"] += precision == "day" and coded.day <= 3
        cut = min((i for k in ("Clarification (", "Notice:") if (i := x["rules"].find(k)) >= 0), default=-1)
        if cut >= 0:
            c["rules_with_clarification_or_notice"] += 1
            c["of_which_deadline_depends_on_it"] += stated_deadline(
                x["title"], x["rules"][:cut], x["event"], x["open"])[0] != x["deadline"]
    return dict(c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--raw", default=r"E:\priced-in-pc\kalshi_raw", help="'' to skip the raw-cache scan")
    ap.add_argument("--sample-out", help="write the hand-check sample here as JSON")
    args = ap.parse_args()
    db = sqlite3.connect(Path(args.db).resolve().as_uri() + "?mode=ro", uri=True)
    eligible, capped = window_sets(db)
    info = read_markets(db, capped)
    out = {"eligible": expected_report(info, eligible), "capped_window": expected_report(info, capped),
           "eligible_overrides": override_report(info, eligible)}
    if args.raw and os.path.isdir(args.raw):
        found = cached_versions(args.raw, capped)
        out["raw_cache"] = {"eligible": version_report(found, eligible), "capped_window": version_report(found, capped)}
    sample = random.Random(SEED).sample(eligible, HAND_CHECK)
    table = [{"n": n, "market": m, "event": info[m]["event"], "parser": str(info[m]["deadline"]),
              "source": info[m]["source"]} for n, m in enumerate(sample, 1)]
    if args.sample_out:
        Path(args.sample_out).write_text(json.dumps(table, indent=1), encoding="utf-8")
    out["hand_check_sample"] = table
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
