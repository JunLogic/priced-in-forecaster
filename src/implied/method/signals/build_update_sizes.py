"""Build the update-size table from ``kalshi.db`` (read-only). Definitions: ``update_sizes.py`` and docs/method/UPDATE_SIZES.md.

    python -m implied.method.signals.build_update_sizes --kalshi-db E:/priced-in-pc/kalshi.db

Markets: Kalshi categories ``economics`` and ``financials`` with downloaded daily candles. Dropped from their ids alone, before any price
is read: the D-54 list and the Kalshi TUNE events. No outcome or settlement field is read at all. Prices: only candles before
2026-12-01 (D-49) that are a mid of two quotes at most 10 cents apart; a last trade can be days old and would show a move of zero.
The price before the move must lie in [0.03, 0.97] (the question bank's range). The price after it is cut to [0.01, 0.99].
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from ...forecaster.exclusions import check_events, load_exclusions
from . import base_rate as br
from . import update_sizes as us
from .build_base_rates import CUTOFF_TS, _ro, _sha, tune_events

CATEGORIES = ("economics", "financials")
LOW, HIGH, FLOOR, MAX_SPREAD = 0.03, 0.97, 0.01, 0.10
NY = ZoneInfo("America/New_York")


def midnight_ts(d: date) -> int:
    """00:00 in New York on day ``d``: the time stamp of the daily candle that ENDS there."""
    return int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp())


def move(before: float, after: float) -> float:
    logit = lambda p: math.log(p / (1 - p))  # noqa: E731
    return abs(logit(min(max(after, FLOOR), 1 - FLOOR)) - logit(before))


def collect(db, calendar: list, tune: frozenset) -> tuple[dict, dict, dict]:
    """({(release, day, series, event): [moves]}, {(series, event, month): {day: [moves]}}, funnel)."""
    conn, banned = _ro(db), load_exclusions()
    release_on = {date.fromisoformat(r["date"]): r["release"] for r in calendar}
    day_of, d = {}, date(2025, 1, 1)
    while midnight_ts(d) < CUTOFF_TS:
        day_of[midnight_ts(d)] = d
        d += timedelta(days=1)
    f = {k: 0 for k in ("markets", "test_only_D54", "kalshi_TUNE_split", "kept")}
    moves, other, kept = defaultdict(list), defaultdict(lambda: defaultdict(list)), set()
    for mid, series, event, closes in conn.execute(
            "SELECT id, series_ticker, event_ticker, close_time FROM markets WHERE category IN (?, ?) AND id IN "
            "(SELECT market_id FROM ingest_candle_status WHERE status = 'ok') ORDER BY id", CATEGORIES).fetchall():
        f["markets"] += 1
        if banned.has_event(event) or banned.has_id(mid):
            f["test_only_D54"] += 1
            continue
        if event in tune:
            f["kalshi_TUNE_split"] += 1
            continue
        f["kept"] += 1
        kept.add(event)
        px = {day_of[ts]: p for ts, p, bid, ask in conn.execute(
            "SELECT ts, price, bid, ask FROM prices WHERE market_id = ? AND ts < ? AND bid IS NOT NULL AND ask IS NOT NULL", (mid, CUTOFF_TS))
            if ts in day_of and p is not None and ask - bid <= MAX_SPREAD + 1e-9 and (closes is None or ts < closes)}
        for day, p in px.items():
            q = px.get(day + timedelta(days=1))
            if q is None or not LOW <= p <= HIGH:
                continue
            r = release_on.get(day)
            if r:
                moves[(r, day, series, event)].append(move(p, q))
            elif day.weekday() < 5:
                other[(series, event, day.replace(day=1))][day].append(move(p, q))
    check_events(kept, "update-size table")
    return moves, other, f


def build_table(moves: dict, other: dict) -> dict:
    series = sorted({k[2] for k in moves})                       # a series without any release move needs no other days
    index = {s: i for i, s in enumerate(series)}
    avg = lambda v: sum(v) / len(v)  # noqa: E731
    h = lambda e: br.event_hash("kalshi", e)  # noqa: E731
    rows = sorted([us.RELEASES.index(r), br.day_number(d), index[s], h(e), len(v), round(avg(v), 4)] for (r, d, s, e), v in moves.items())
    rest = sorted([index[s], h(e), br.day_number(max(days)), len(days), round(sum(avg(v) for v in days.values()), 4)]
                  for (s, e, _), days in other.items() if s in index)
    last = max([r[1] for r in rows] + [r[2] for r in rest], default=0)
    return {"schema": us.SCHEMA, "data_through": br.day_iso(last + 1),
            "move_row": "[release, day number, series, event hash, n markets, mean |change in log-odds|]",
            "other_row": "[series, event hash, last day number, n days, sum of the daily event means], one per event and month",
            "releases": list(us.RELEASES), "series": series, "moves": rows, "other_days": rest}


def dump(t: dict) -> str:
    c = lambda x: json.dumps(x, separators=(",", ":"))  # noqa: E731
    return "{" + ",\n".join(f"{c(k)}:[\n" + ",\n".join(map(c, v)) + "\n]" if k in ("moves", "other_days") else f"{c(k)}:{c(v)}"
                           for k, v in t.items()) + "}\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kalshi-db", required=True)
    ap.add_argument("--out", type=Path, default=us.TABLE_FILE.parent)
    a = ap.parse_args(argv)
    cal, tune = us.load_calendar(), tune_events()
    moves, other, funnel = collect(a.kalshi_db, cal, tune)
    t = build_table(moves, other)
    have = {m[3] for m in t["moves"]} | {o[1] for o in t["other_days"]}
    banned = {br.event_hash("kalshi", e) for e in [*load_exclusions().kalshi_events, *tune]}
    if have & banned:
        raise PermissionError(f"{len(have & banned)} test-only or TUNE events in the table")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "table.json").write_text(dump(t), encoding="utf-8", newline="\n")
    t = us.load_table(a.out / "table.json")
    seen = {m[1] for m in t["moves"]}
    man = {"schema": us.SCHEMA, "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "builder": "src/implied/method/signals/build_update_sizes.py",
           "code_commit": subprocess.run(["git", "-C", str(br.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "source": {"kalshi.db": _sha(a.kalshi_db), "release_calendar.json": _sha(us.CALENDAR_FILE)},
           "funnel_markets": funnel, "leak_check": {"test_only_or_TUNE_events_checked": len(banned), "in_table": 0},
           "releases_in_calendar": len(cal),
           "releases_without_a_usable_price": [r["date"] for r in cal if br.day_number(date.fromisoformat(r["date"])) not in seen],
           "table_sha256": _sha(a.out / "table.json"), "all_series": us.query(as_of="2026-12-18T00:00:00Z", table=t)["releases"]}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
