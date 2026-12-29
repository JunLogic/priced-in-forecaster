"""Build the base-rate table from ``kalshi.db`` and ``pm.db`` (read-only). Definitions: docs/method/BASE_RATES.md.

    python -m implied.method.signals.build_base_rates --kalshi-db E:/priced-in-pc/kalshi.db --pm-db E:/priced-in-pc/pm.db

One :class:`Obs` per resolved binary market that passes the filters below, in this order. A market on the D-54 list or
in a Kalshi TUNE event is dropped from its ids alone, BEFORE any settlement field is read. Kalshi settlements are read
through :class:`implied.data.kalshi_scorer.KalshiScorer`, which returns nothing at or after the D-49 seal.

Reference time t_ref: the first stored D-49 price at least 24 h after the market opened (Kalshi: daily candle closes,
mid if both sides are quoted with a spread <= 10c, else a last trade <= 7 days old; Polymarket: the daily price
history). Opening price = the price at t_ref. Horizon = UTC date of the STATED deadline minus UTC date of t_ref
(Kalshi: the deadline parsed from the wording, D-52; Polymarket: the scheduled end date). It is not the time to the
actual settlement, which nobody knows at t_ref and which is short exactly when a "by <date>" event happened.

A market is usable at T only if it settled and its deadline day ended before T's UTC day (``available_day``). Markets
that settled early with a deadline still ahead are therefore left out: at T they are the YES half of a cohort whose
NO half is still open. Their number and effect are in the manifest (``sensitivity``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import median
from typing import Iterable, Optional

from ...data.kalshi_deadlines import stated_deadline
from ...data.kalshi_scorer import KalshiScorer
from ...data.models import to_ts
from ...forecaster.exclusions import check_events, check_ids, load_exclusions
from ..bank.sports import sports_reason
from . import base_rate as br

__all__ = ["CUTOFF", "REF_DELAY", "Obs", "pm_category", "tune_events", "collect", "collect_kalshi",
           "collect_polymarket", "available_day", "build_table", "cells", "summary", "main"]

CUTOFF = "2026-12-01"  # D-49: first day that may not be used
CUTOFF_TS = to_ts(CUTOFF)
REF_DELAY = 24 * 3600
TUNE_TASKS = br.ROOT / "eval" / "kalshi_train" / "tasks_tune.json"
OUT = br.TABLE_FILE.parent

_KALSHI_CATEGORY = {"world": "geopolitics", "business": "companies", "health": "other", "transportation": "other"}
# Polymarket tags -> category, first rule that matches any tag wins.
_PM_TAGS = (
    ("crypto", {"crypto", "bitcoin", "ethereum", "fdv", "airdrops", "token launch", "token sales", "hyperliquid",
                "crypto prices", "solana", "xrp"}),
    ("climate and weather", {"weather", "weather & science", "natural disasters", "climate & weather", "hurricanes"}),
    ("elections", {"elections", "global elections", "us election", "world elections", "midterms", "main election",
                   "primary elections", "senate elections", "governor elections"}),
    ("economics", {"economy", "fed", "fed rates", "fomc", "inflation", "economic policy", "macro indicators"}),
    ("commodities", {"oil", "gold", "silver", "commodities"}),
    ("geopolitics", {"geopolitics", "middle east", "iran", "israel", "ukraine", "russia", "world", "foreign policy",
                     "china", "venezuela", "nato", "syria", "gaza"}),
    ("financials", {"finance", "stocks", "indices", "ipo", "ipos", "business", "earnings", "big tech"}),
    ("science and technology", {"ai", "tech", "science", "openai", "climate & science", "space"}),
    ("politics", {"politics", "trump", "trump presidency", "united states", "courts", "congress"}),
    ("culture", {"culture", "music", "movies", "awards", "celebrities", "pop culture", "gaming"}),
)


def pm_category(tags: Iterable[str]) -> str:
    t = {str(x).lower() for x in tags}
    for name, words in _PM_TAGS:
        if t & words or (name == "elections" and any("election" in x or "midterm" in x for x in t)):
            return name
    return "other"


@dataclass(frozen=True)
class Obs:
    venue: str
    event: str
    series: Optional[str]  # Kalshi series ticker
    market: str
    category: str
    qtype: str
    ref_ts: int
    ref_lag_days: float  # t_ref minus the opening
    price: float
    price_source: str  # "mid" (two-sided quote, spread <= 10c), "last" (a last trade) or "history" (Polymarket)
    deadline: date
    settled_ts: int
    outcome: int

    @property
    def horizon_days(self) -> int:
        return (self.deadline - _day(self.ref_ts)).days


def _day(ts: int) -> date:
    return datetime.fromtimestamp(ts, timezone.utc).date()


def _ro(path) -> sqlite3.Connection:
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def available_day(o: Obs) -> int:
    """Day number whose end both the settlement and the deadline precede; usable at T if it is before T's day."""
    return br.day_number(max(_day(o.settled_ts), o.deadline))


def tune_events(path=TUNE_TASKS) -> frozenset:
    """Event tickers of the Kalshi TUNE split, from the committed task file (``meta.event``; its ``truth`` is null)."""
    with open(path, encoding="utf-8") as f:
        return frozenset(t["meta"]["event"] for t in json.load(f)["tasks"])


class Funnel:
    """How many markets (and distinct events) each filter drops, in order."""

    def __init__(self, venue: str):
        self.venue, self.n, self.events, self.start = venue, Counter(), defaultdict(set), [0, set()]

    def see(self, event):
        self.start[0] += 1
        self.start[1].add(event)

    def drop(self, why: str, event) -> None:
        self.n[why] += 1
        self.events[why].add(event)

    def report(self, kept: list) -> dict:
        return {"considered": {"markets": self.start[0], "events": len(self.start[1])},
                "dropped": {k: {"markets": v, "events_touched": len(self.events[k])} for k, v in self.n.items()},
                "kept": {"markets": len(kept), "events": len({o.event for o in kept})}}


def _first_price(conn, market_id: str, opened: int):
    return conn.execute("SELECT ts, price, bid, ask FROM prices WHERE market_id = ? AND ts >= ? AND price IS NOT NULL "
                        "ORDER BY ts LIMIT 1", (market_id, opened + REF_DELAY)).fetchone()


def _kalshi_source(bid, ask) -> str:
    """The D-49 price is the mid when both sides are quoted with a spread <= 10c, else a last trade."""
    return "mid" if bid is not None and ask is not None and ask - bid <= 0.10 + 1e-9 else "last"


def _finish(funnel: Funnel, conn, event, market, opened, ended, settled, outcome, deadline) -> Optional[tuple]:
    """The filters both venues share once the settlement is known: (t_ref, price, bid, ask) or None."""
    if outcome not in (0, 1):
        return funnel.drop("void_or_scalar", event)
    if settled >= CUTOFF_TS or ended >= CUTOFF_TS:
        return funnel.drop("closed_or_settled_on_or_after_cutoff_D49", event)
    ref = _first_price(conn, market, opened)
    if ref is None or ref[0] >= min(ended, settled) or not 0 < ref[1] < 1:
        return funnel.drop("no_usable_price_24h_after_open_and_before_close", event)
    if deadline is None:
        return funnel.drop("no_stated_deadline", event)
    if deadline < _day(ref[0]):
        return funnel.drop("deadline_before_reference_time", event)
    return ref


def collect_kalshi(db, tune: frozenset) -> tuple[list, dict]:
    """Markets with downloaded candles only: the ingest fetched them for non-recurring events and for one event per
    recurring series and month (D-49). Other markets have a settlement but no price; they are counted, not used."""
    conn, scorer, banned, f, out = _ro(db), KalshiScorer(db), load_exclusions(), Funnel("kalshi"), []
    total = conn.execute("SELECT count(*) FROM markets").fetchone()[0]
    for mid, title, rules, cat, opened, series, event, raw in conn.execute(
            "SELECT id, title, rules, category, open_time, series_ticker, event_ticker, raw FROM markets "
            "WHERE id IN (SELECT market_id FROM ingest_candle_status WHERE status = 'ok') ORDER BY id"):
        f.see(event)
        meta = json.loads(raw or "{}")
        if sports_reason({**meta, "category": cat, "title": title, "series_ticker": series}):
            f.drop("sports", event)
        elif banned.has_event(event) or banned.has_id(mid):
            f.drop("test_only_D54", event)
        elif event in tune:
            f.drop("kalshi_TUNE_split", event)
        elif opened is None:
            f.drop("no_open_time", event)
        else:
            rec = scorer.record(mid)
            if rec is None or rec.sealed or rec.settlement_ts is None or rec.close_time is None:
                f.drop("not_resolved_before_cutoff_D49", event)
                continue
            deadline, _ = stated_deadline(title or "", rules or "", event, opened)
            ref = _finish(f, conn, event, mid, opened, rec.close_time, rec.settlement_ts, rec.outcome, deadline)
            if ref:
                cat = _KALSHI_CATEGORY.get(cat, cat)
                out.append(Obs("kalshi", event, series, mid, cat if cat in br.CATEGORIES else "other",
                               br.question_type(f"{title} {meta.get('event_title') or ''}"), ref[0],
                               (ref[0] - opened) / 86400, ref[1], _kalshi_source(*ref[2:]), deadline, rec.settlement_ts, rec.outcome))
    rep = f.report(out)
    rep["markets_in_db"], rep["markets_without_price_history"] = total, total - rep["considered"]["markets"]
    return out, rep


def collect_polymarket(db) -> tuple[list, dict]:
    """``series`` is the event slug; ``close_time`` the scheduled end date (it stays when a market resolves early)."""
    conn, banned, f, out = _ro(db), load_exclusions(), Funnel("polymarket"), []
    for mid, title, cat, opened, end, event, raw in conn.execute(
            "SELECT id, title, category, open_time, close_time, series, raw FROM markets ORDER BY id").fetchall():
        f.see(event)
        meta = json.loads(raw or "{}")
        if sports_reason({"category": cat, "tags": meta.get("tags"), "title": title,
                          "event_title": meta.get("event_title")}):
            f.drop("sports", event)
        elif banned.has_event(event) or banned.has_id(mid):
            f.drop("test_only_D54", event)
        elif opened is None:
            f.drop("no_open_time", event)
        else:
            settled, outcome = conn.execute("SELECT resolve_time, outcome FROM markets WHERE id = ?", (mid,)).fetchone()
            if settled is None:
                f.drop("not_resolved_before_cutoff_D49", event)
                continue
            ref = _finish(f, conn, event, mid, opened, settled, settled, outcome, None if end is None else _day(end))
            if ref:
                out.append(Obs("polymarket", event, None, mid, pm_category(meta.get("tags") or [cat or ""]),
                               br.question_type(f"{title} {meta.get('event_title') or ''}"), ref[0],
                               (ref[0] - opened) / 86400, ref[1], "history", _day(end), settled, outcome))
    return out, f.report(out)


def collect(kalshi_db=None, pm_db=None, tune: Optional[frozenset] = None) -> tuple[list, dict]:
    """(observations, funnel per venue). Raises if a listed event is left (the D-54 guard)."""
    obs, rep = [], {}
    if kalshi_db:
        got, rep["kalshi"] = collect_kalshi(kalshi_db, tune_events() if tune is None else tune)
        obs += got
    if pm_db:
        got, rep["polymarket"] = collect_polymarket(pm_db)
        obs += got
    check_events({o.event for o in obs}, "base-rate table")
    check_ids((o.market for o in obs), "base-rate table")
    return obs, rep


# --------------------------------------------------------------------------- aggregation
def in_cohort(o: Obs) -> bool:
    return available_day(o) < br.day_number(date.fromisoformat(CUTOFF))


def _bucket(o: Obs) -> int:
    """Price bucket, or -1 for Polymarket: its history has no bid or ask, and an untraded market shows a default near
    0.5 (markets "opening" at 0.4-0.6 resolved YES about 20% of the time), so its markets count in every class that
    does not condition on the price and in none that does."""
    return -1 if o.price_source == "history" else br.price_bucket(o.price)


def build_table(obs: Iterable[Obs]) -> dict:
    """The committed table: one row per event, its markets grouped by (type, horizon, price, usable day)."""
    by_event = defaultdict(list)
    for o in obs:
        if in_cohort(o):
            by_event[(o.venue, o.event)].append(o)
    series = sorted({o.series for v in by_event.values() for o in v if o.series})
    index = {s: i for i, s in enumerate(series)}
    rows, last = [], 0
    for (venue, event), v in by_event.items():
        cat = min(Counter(o.category for o in v).items(), key=lambda x: (-x[1], x[0]))[0]
        groups = defaultdict(lambda: [0, 0])
        for o in v:
            g = groups[(br.QUESTION_TYPES.index(o.qtype), br.horizon_bucket(o.horizon_days),
                        _bucket(o), available_day(o))]
            g[0] += 1
            g[1] += o.outcome
            last = max(last, available_day(o))
        rows.append([br.event_hash(venue, event), br.CATEGORIES.index(cat),
                     index[v[0].series] if v[0].series else None, [[*k, *g] for k, g in sorted(groups.items())]])
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError("event hash collision: lengthen event_hash")
    return {"schema": br.SCHEMA, "epoch": br.EPOCH.isoformat(), "data_through": br.day_iso(last),
            "row": "[event hash, category, series, [[type, horizon, price, usable day, n markets, n YES], ...]]",
            "horizons": list(br.HORIZON_LABELS), "prices": list(br.PRICE_LABELS), "categories": list(br.CATEGORIES),
            "types": list(br.QUESTION_TYPES), "series": series, "events": sorted(rows, key=lambda r: r[0])}


def dump_table(data: dict) -> str:
    """JSON with one event per line, so that a rebuild gives a readable diff."""
    c = lambda x: json.dumps(x, separators=(",", ":"))  # noqa: E731
    head = [f"{c(k)}:{c(v)}" for k, v in data.items() if k != "events"]
    return "{" + ",\n".join(head) + ',\n"events":[\n' + ",\n".join(c(e) for e in data["events"]) + "\n]}\n"


def cells(table: br.Table) -> list[dict]:
    """Every category x horizon x price cell over the whole table, margins included ("all")."""
    end, out = 10 ** 6, []
    for cat in (None, *br.CATEGORIES):
        for h in (None, *range(len(br.HORIZON_LABELS))):
            for p in (None, *range(len(br.PRICE_LABELS))):
                s = br._stats(table.count(end, category=cat, horizon=h, price=p))
                if s["n"]:
                    lo, hi = s.pop("ci95")
                    elo, ehi = s.pop("ci95_event_weighted")
                    out.append({"category": cat or "all", "horizon": "all" if h is None else br.HORIZON_LABELS[h],
                                "opening_price": "all" if p is None else br.PRICE_LABELS[p], **s, "ci_low": lo,
                                "ci_high": hi, "event_ci_low": elo, "event_ci_high": ehi})
    return out


def _rates(obs: list) -> dict:
    """Market and event-weighted frequency of a plain list of observations."""
    ev = defaultdict(list)
    for o in obs:
        ev[(o.venue, o.event)].append(o.outcome)
    return br._stats({"n": len(obs), "k": sum(o.outcome for o in obs), "n_events": len(ev),
                      "event_votes": sum(sum(v) / len(v) for v in ev.values())})


def summary(obs: list) -> dict:
    """Descriptive numbers for the manifest and the docs. No statistic here feeds the service."""
    kept = [o for o in obs if in_cohort(o)]
    early = [o for o in obs if not in_cohort(o)]
    actual = lambda o: br.horizon_bucket((_day(o.settled_ts) - _day(o.ref_ts)).days)  # noqa: E731
    sizes = Counter((o.venue, o.event) for o in kept)
    lag = sorted(o.ref_lag_days for o in kept)
    q = lambda p: round(lag[int(p * (len(lag) - 1))], 2) if lag else None  # noqa: E731
    return {
        "by_venue": {v: _rates([o for o in kept if o.venue == v]) for v in sorted({o.venue for o in kept})},
        "by_question_type": {t: _rates([o for o in kept if o.qtype == t]) for t in br.QUESTION_TYPES},
        "by_markets_per_event": {name: _rates([o for o in kept if lo <= sizes[(o.venue, o.event)] <= hi])
                                 for name, lo, hi in (("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), (">20", 21, 10 ** 9))},
        "calibration_by_price_source": {
            s: {br.PRICE_LABELS[i]: _rates(v) for i in range(len(br.PRICE_LABELS))
                if (v := [o for o in kept if o.price_source == s and br.price_bucket(o.price) == i])}
            for s in sorted({o.price_source for o in kept})},
        "mean_opening_price": {br.PRICE_LABELS[i]: round(sum(v) / len(v), 4) for i in range(len(br.PRICE_LABELS))
                               if (v := [o.price for o in kept if br.price_bucket(o.price) == i])},
        "all_without_crypto": _rates([o for o in kept if o.category != "crypto"]),
        "by_stated_horizon": {h: _rates([o for o in kept if br.horizon_bucket(o.horizon_days) == i])
                              for i, h in enumerate(br.HORIZON_LABELS)},
        "reference_lag_days": {"p10": q(.1), "p50": q(.5), "p90": q(.9), "p99": q(.99)},
        "median_markets_per_event": median(sizes.values()) if sizes else None,
        "sensitivity": {
            "settled_before_cutoff_but_deadline_on_or_after_it (left out)": _rates(early),
            "with_them_added": _rates(obs),
            "early_by_category": {c: _rates([o for o in early if o.category == c]) for c in br.CATEGORIES
                                  if any(o.category == c for o in early)},
            "same_markets_by_days_to_ACTUAL_settlement (not knowable at t_ref)": {
                h: _rates([o for o in kept if actual(o) == i]) for i, h in enumerate(br.HORIZON_LABELS)}}}


# --------------------------------------------------------------------------- main
def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest().upper()


def leak_check(data: dict, tune: frozenset) -> dict:
    """Listed and TUNE events found in the finished table, by their hashes (counts only: no test-only id is written)."""
    have, x = {e[0] for e in data["events"]}, load_exclusions()
    d54 = [br.event_hash("kalshi", e) for e in x.kalshi_events] + [br.event_hash("polymarket", e)
                                                                   for e in x.polymarket_events]
    return {"D54_events_checked": len(d54), "D54_events_in_table": len(have & set(d54)),
            "TUNE_events_checked": len(tune), "TUNE_events_in_table": len(
                have & {br.event_hash("kalshi", e) for e in tune})}


def write(obs: list, funnel: dict, tune: frozenset, out: Path, sources: dict, built: str, commit: str) -> dict:
    data = build_table(obs)
    leaks = leak_check(data, tune)
    if leaks["D54_events_in_table"] or leaks["TUNE_events_in_table"]:
        raise PermissionError(f"test-only or TUNE events in the table: {leaks}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(dump_table(data), encoding="utf-8", newline="\n")
    table = br.Table(data)
    rows = cells(table)
    with open(out / "cells.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    manifest = {
        "schema": br.SCHEMA, "built": built, "builder": "src/implied/method/signals/build_base_rates.py",
        "code_commit": commit, "sources": sources, "cutoff": f"close, settlement and deadline before {CUTOFF} (D-49)",
        "reference_time": f"first stored price >= {REF_DELAY // 3600} h after open and before close and settlement",
        "horizon": "UTC date of the stated deadline minus UTC date of the reference time",
        "usable": "at T: settlement day and deadline day both before T's UTC day",
        "filters_in_order": funnel,
        "then_left_out_deadline_on_or_after_cutoff": {v: sum(1 for o in obs if o.venue == v and not in_cohort(o))
                                                      for v in funnel},
        "leak_check": leaks,
        "table": {"events": len(data["events"]), "markets": sum(g[4] for e in data["events"] for g in e[3]),
                  "series": len(data["series"]), "data_through": data["data_through"],
                  "sha256": hashlib.sha256((out / "table.json").read_bytes()).hexdigest().upper()},
        "descriptive": summary(obs)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kalshi-db", required=True)
    ap.add_argument("--pm-db", required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    commit = subprocess.run(["git", "-C", str(br.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    tune = tune_events()
    obs, funnel = collect(a.kalshi_db, a.pm_db, tune)
    print(json.dumps(funnel, indent=1), file=sys.stderr)
    sources = {"kalshi.db": {"sha256": _sha(a.kalshi_db)}, "pm.db": {"sha256": _sha(a.pm_db)},
               "exclusions": {"path": "eval/signal_confirm/excluded_from_training.json"},
               "tune_split": {"path": "eval/kalshi_train/tasks_tune.json", "field": "meta.event", "events": len(tune)}}
    m = write(obs, funnel, tune, a.out, sources, datetime.now(timezone.utc).strftime("%Y-%m-%d"), commit)
    print(json.dumps({"table": m["table"], "leak_check": m["leak_check"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
