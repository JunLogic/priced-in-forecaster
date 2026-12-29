"""``update-sizes``: how far Kalshi prices moved on the days of scheduled releases (WS-4b, signal 2).

    python -m implied.method update-sizes --series KXFED [--release cpi|jobs|fomc] [--as-of <UTC time>] [--exclude-event E]
    python -m implied.method update-sizes --list

A scale for ``log_lr``, not a direction: "on a CPI day the Fed-funds markets moved 0.2 in log-odds on average". The table
(``eval/method_v1/update_sizes/table.json``) is built by ``build_update_sizes.py``; docs/method/UPDATE_SIZES.md has the numbers.

**What is measured.** |logit(after) - logit(before)| of one market, with before = the daily price at 00:00 New York time on the release
day and after = the price 24 hours later (D-49 daily candles: an hourly move is not in the data). Only markets that stay open
past the second price count, so the market that the release itself settles is NOT in here. ``other_days`` is the same
number on weekdays without any of the three releases: the part of a move that is ordinary noise.

**Units.** Markets of one event are averaged first, then the events of one release; the CI resamples releases (seeded).
**As-of rule.** A release counts only if its second price lies on a UTC day before the day of ``as_of``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys

from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from statistics import mean, median
from typing import Iterable, Optional, Sequence

from . import base_rate as br

__all__ = ["SCHEMA", "TABLE_FILE", "CALENDAR_FILE", "RELEASES", "UpdateSizeError", "load_calendar", "load_table", "query", "main"]

SCHEMA = "update-sizes-v1"
TABLE_FILE = br.ROOT / "eval" / "method_v1" / "update_sizes" / "table.json"
CALENDAR_FILE = Path(__file__).with_name("release_calendar.json")
RELEASES = ("cpi", "jobs", "fomc")
MIN_RELEASES = 3       # below this a series has no number of its own
MIN_CI_RELEASES = 5
N_BOOT = 2000
NOTE = ("A scale for |log_lr|, not a direction, and not a forecast. It is the whole move of one day (daily prices), noise and other "
        "news included: compare it with other_days. The market that the release itself settles is not counted.")


class UpdateSizeError(ValueError):
    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code, self.extra = code, extra


def load_calendar(path=CALENDAR_FILE) -> list[dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = [dict(zip(d["columns"], r)) for r in d["rows"]]
    if len({r["date"] for r in rows}) != len(rows) or any(r["release"] not in RELEASES or not r["source"] for r in rows):
        raise ValueError("release calendar: two releases on one day, an unknown release or a row without a source")
    return rows


@lru_cache(maxsize=2)
def _load(path: str, stamp: tuple) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != SCHEMA:
        raise UpdateSizeError("bad_table", f"{path}: schema {d.get('schema')!r}, expected {SCHEMA}")
    return d


def load_table(path=None) -> dict:
    p = Path(path or TABLE_FILE)
    if not p.is_file():
        raise UpdateSizeError("no_table", f"no update-size table at {p}")
    st = p.stat()
    return _load(str(p), (st.st_mtime_ns, st.st_size))


def _ci(releases: list[tuple], seed: int = 0) -> Optional[list]:
    """95% interval of the pooled mean; whole releases are redrawn. ``releases``: (n events, sum of their moves) per release."""
    if len(releases) < MIN_CI_RELEASES:
        return None
    rng = random.Random(seed)
    draw = lambda: rng.choices(releases, k=len(releases))  # noqa: E731
    b = sorted(sum(s for _, s in d) / sum(n for n, _ in d) for d in (draw() for _ in range(N_BOOT)))
    return [round(b[int(0.025 * N_BOOT)], 3), round(b[int(0.975 * N_BOOT) - 1], 3)]


def _summary(moves: list, other: list) -> Optional[dict]:
    """``moves``: (day, n markets, event mean); ``other``: (n event-days, sum of event-day means). Every event-day counts once on both
    sides, so the two means can be compared; ``median_release`` shows how much one large release matters."""
    by_day: dict = {}
    for day, n, x in moves:
        by_day.setdefault(day, []).append((n, x))
    if not by_day:
        return None
    per_release = [(len(v), sum(x for _, x in v)) for _, v in sorted(by_day.items())]
    k = sum(n for n, _ in other)
    return {"mean_abs_move": round(mean(x for _, _, x in moves), 3), "ci95": _ci(per_release),
            "median_release": round(median(s / n for n, s in per_release), 3), "median_event": round(median(x for _, _, x in moves), 3),
            "n_releases": len(by_day), "n_event_releases": len(moves), "n_markets": sum(n for _, n, _ in moves),
            "other_days": {"mean_abs_move": round(sum(s for _, s in other) / k, 3) if k else None, "n_event_days": k}}


def query(series: Optional[str] = None, release: Optional[str] = None, as_of=None, exclude_events: Iterable[str] = (),
          table: Optional[dict] = None) -> dict:
    """The sizes per release for one series, or for all series when it has none of its own (``matched`` says which)."""
    if release is not None and release not in RELEASES:
        raise UpdateSizeError("bad_release", f"release {release!r}: use one of {', '.join(RELEASES)}")
    t = table or load_table()
    when = br._parse_as_of(as_of)
    before = br.day_number(when.date())                          # usable: the second price's UTC day is before this day
    skip = {br.event_hash("kalshi", e) for e in exclude_events if e}
    name = str(series or "").strip().upper()
    idx = t["series"].index(name) if name in t["series"] else None
    out = {"as_of": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "series": name or None, "unit": "absolute change in log-odds over one day",
           "releases": {}, "data_through": min(t["data_through"], (when.date() - timedelta(days=1)).isoformat()), "note": NOTE}
    for r in [release] if release else RELEASES:
        ri = RELEASES.index(r)
        rows = [m for m in t["moves"] if m[0] == ri and m[1] + 1 < before and m[3] not in skip]
        own = [m for m in rows if idx is not None and m[2] == idx]
        enough = len({m[1] for m in own}) >= MIN_RELEASES
        use = own if enough else rows
        other = [(o[3], o[4]) for o in t["other_days"] if o[2] + 1 < before and o[1] not in skip and (not enough or o[0] == idx)]
        s = _summary([(m[1], m[4], m[5]) for m in use], other)
        out["releases"][r] = None if s is None else {"matched": "series" if enough else "all series", **s}
        if name and not enough:
            out.setdefault("warnings", []).append(
                f"{r}: {name} has {len({m[1] for m in own})} usable release days (under {MIN_RELEASES}); the number is for all series")
    if all(v is None for v in out["releases"].values()):
        raise UpdateSizeError("no_data", "no release in the table lies before this as_of")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method update-sizes", description=__doc__.split("\n")[0])
    ap.add_argument("--series", help="Kalshi series ticker, e.g. KXFED")
    ap.add_argument("--release", choices=RELEASES)
    ap.add_argument("--as-of", help="UTC time; default now")
    ap.add_argument("--exclude-event", action="append", default=[])
    ap.add_argument("--list", action="store_true", help="the series in the table with their number of release days")
    ap.add_argument("--table")
    try:
        a = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as e:
        return int(e.code or 0)
    try:
        t = load_table(a.table)
        if a.list:
            days: dict = {}
            for m in t["moves"]:
                days.setdefault(t["series"][m[2]], set()).add(m[1])
            out = {"series": {k: len(v) for k, v in sorted(days.items(), key=lambda x: (-len(x[1]), x[0]))}}
        else:
            out = query(a.series, a.release, a.as_of, a.exclude_event, t)
        code = 0
    except (UpdateSizeError, br.BaseRateError) as e:
        out, code = {"error": {"code": e.code, "message": str(e), **e.extra}}, 2
    print(json.dumps(out, indent=1))
    return code
