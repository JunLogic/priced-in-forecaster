"""Formula B2 on a question that is open today: the same feature code as the stored rows (``outcomes.facts``), over the frozen history plus today.

``today.db`` holds what the history (``kalshi.db``, to 30 November 2026) cannot know: every in-scope event of one Kalshi snapshot with its price, and
the results since then in the series that might be asked. ``source.ro("kalshi.db|today.db")`` reads both as one, so nothing below is a second version
of the formula's rules. A result or price after the snapshot's time is never used (``facts.check_known``).
"""

from __future__ import annotations

import contextlib
import gzip
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional

from ..data.models import to_ts
from ..outcomes import rules as R
from ..outcomes.facts import Builder, check_known
from ..outcomes.related import Related
from ..outcomes.select import Pick
from ..outcomes.source import Banned, World, load_outcomes, load_wording, pilot_events, ro
from . import formula

HIGH_FREQ = {"hourly", "fifteen_min", "daily", "weekly"}       # as the ingest of kalshi.db marks a recurring series
KEEP = ("yes_sub_title", "strike_type", "floor_strike", "cap_strike")
SCHEMA = """
CREATE TABLE markets (id TEXT PRIMARY KEY, title TEXT, rules TEXT, raw TEXT, open_time INTEGER, close_time INTEGER, event_ticker TEXT);
CREATE TABLE kalshi_events (event_ticker TEXT PRIMARY KEY, series_ticker TEXT, title TEXT, category TEXT, mutually_exclusive INTEGER, recurring INTEGER);
CREATE TABLE kalshi_series (series_ticker TEXT PRIMARY KEY, tags TEXT, recurring INTEGER);
CREATE TABLE kalshi_settlements (market_id TEXT PRIMARY KEY, outcome INTEGER, settlement_ts INTEGER, expiration_value TEXT);
CREATE TABLE kalshi_candles (market_id TEXT, ts INTEGER, rule_price REAL, PRIMARY KEY (market_id, ts));
"""


def _pages(raw: Path) -> Iterable[dict]:
    for p in sorted(Path(raw).glob("kalshi_events_*.json.gz")):
        yield json.loads(gzip.decompress(p.read_bytes()))


def write_today(out: Path, snap, raw: Path, settled: Iterable[dict], history) -> dict:
    """``snap``: harness Snapshot. ``raw``: its raw pages (all markets of an event, with their opening times). ``settled``: event pages with results."""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} is there already: move it first")
    con = sqlite3.connect(out)
    con.executescript(SCHEMA)
    old = ro(history)
    known = dict(old.execute("SELECT series_ticker, recurring FROM kalshi_series"))
    old.close()
    info = {s.get("ticker"): s for s in json.loads(gzip.decompress((Path(raw) / "kalshi_series.json.gz").read_bytes())).get("series") or []}
    price = {r["ticker"]: float(r["price"]) for r in snap.rows}
    wanted = {r["event_ticker"] for r in snap.rows}
    category = {r["event_ticker"]: r["category"] for r in snap.rows}
    n = {"open events": 0, "settled events": 0, "results": 0}

    def put(e: dict, cat: str, with_results: bool) -> None:
        s, i = e["series_ticker"], info.get(e["series_ticker"]) or {}
        recurring = int(known.get(s) or i.get("frequency") in HIGH_FREQ)
        tags = i.get("tags") or []
        con.execute("INSERT OR REPLACE INTO kalshi_series VALUES (?,?,?)", (s, json.dumps(tags), recurring))
        con.execute("INSERT OR REPLACE INTO kalshi_events VALUES (?,?,?,?,?,?)",
                    (e["event_ticker"], s, e.get("title") or "", cat, int(bool(e.get("mutually_exclusive"))), recurring))
        for m in e.get("markets") or []:
            if m.get("market_type") != "binary" or not m.get("open_time"):
                continue
            mid = "kalshi:" + m["ticker"]
            rules = "\n\n".join(x for x in ((m.get("rules_primary") or "").strip(), (m.get("rules_secondary") or "").strip()) if x)
            raw_ = {**{k: m[k] for k in KEEP if m.get(k) is not None}, "event_title": e.get("title") or "", "event_sub_title": e.get("sub_title") or "", "tags": tags}
            con.execute("INSERT OR REPLACE INTO markets VALUES (?,?,?,?,?,?,?)",
                        (mid, m.get("title") or "", rules, json.dumps(raw_), to_ts(m["open_time"]), to_ts(m.get("close_time")), e["event_ticker"]))
            if with_results and m.get("result") and to_ts(m.get("settlement_ts")) is not None:
                y = {"yes": 1, "no": 0}.get(str(m["result"]).lower())
                con.execute("INSERT OR REPLACE INTO kalshi_settlements VALUES (?,?,?,?)", (mid, y, to_ts(m["settlement_ts"]), str(m.get("expiration_value") or "")))
                n["results"] += 1
            elif not with_results and m["ticker"] in price:
                con.execute("INSERT OR REPLACE INTO kalshi_candles VALUES (?,?,?)", (mid, snap.as_of, price[m["ticker"]]))

    for page in settled:
        for e in page.get("events") or []:
            put(e, (e.get("category") or "").lower(), True)
            n["settled events"] += 1
    for page in _pages(raw):
        for e in page.get("events") or []:
            if e.get("event_ticker") in wanted:
                put(e, category[e["event_ticker"]], False)
                n["open events"] += 1
    con.commit()
    con.close()
    return n


def fetch_settled(series: Iterable[str], since: int, fetch, say: Callable = print) -> list[dict]:
    """Results since ``since`` in these series, from Kalshi's public list (read-only, no key). Never the live experiment's or an excluded series:
    the caller passes only series that may be asked."""
    out = []
    series = sorted(set(series))
    for k, s in enumerate(series):
        cursor = None
        while True:
            page = json.loads(fetch.get("events", {"series_ticker": s, "status": "settled", "with_nested_markets": "true", "limit": 200,
                                                   "min_close_ts": since, "cursor": cursor}))
            if page.get("events"):
                out.append({"events": page["events"]})
            cursor = page.get("cursor")
            if not cursor or not page.get("events"):
                break
        if k % 50 == 49:
            say(f"results: {k + 1} of {len(series)} series")
    return out


@contextlib.contextmanager
def known_until(t: int):
    """The dataset's code stops reading results at its own cut-off (1 December 2026, D-49, a rule about training data). A live forecast may count
    results up to its own moment, and nothing later."""
    old, R.CUTOFF = R.CUTOFF, int(t)
    try:
        yield
    finally:
        R.CUTOFF = old


def banned_with(events: Iterable[str]) -> Banned:
    """The dataset's own lists plus everything the live experiment has committed since: never counted, never shown."""
    from ..forecaster.exclusions import load_exclusions
    from ..method.signals.build_base_rates import tune_events
    return Banned(load_exclusions(), tune_events(), frozenset(pilot_events()) | frozenset(events))


def load_world(history, today, pm_db, banned: Banned, dates=None, log: Callable = print) -> tuple:
    """(world, twin links). Needs ``known_until``. Takes five to seven minutes on the real files."""
    from ..outcomes.election_dates import ElectionDates
    from ..outcomes.links import exclude_twins
    w = load_wording(f"{history}|{today}", pm_db, banned, dates or ElectionDates(), log)
    links = exclude_twins(w, log)
    load_outcomes(w, log)
    return w, links


WORDS = Path(__file__).with_name("words.json.gz")


def frozen_words():
    """The word weights behind "related market" as they were when the formula was fitted (``scripts/local30b/freeze_words.py``)."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    d = json.loads(gzip.decompress(WORDS.read_bytes()))
    v = TfidfVectorizer(stop_words="english", sublinear_tf=True, token_pattern=r"(?u)\b[A-Za-z][\w&'-]+\b", vocabulary={w: i for i, w in enumerate(d["words"])})
    v.idf_ = np.array(d["idf"])
    return v


class OpenRelated(Related):
    """The formula's rule for related markets, and beside it the method's list of twins: a price barred by either is not used anywhere."""
    denied: dict = {}                                                      # {market position of the question: market ids}

    def barred(self, w: World, p: Pick, j: int, cluster: dict) -> bool:
        return w.ids[j] in self.denied.get(p.market, ()) or super().barred(w, p, j, cluster)


class LiveBuilder(Builder):
    """``row_at``: facts and features of one question at one second, by the code that made the stored rows."""

    def row_at(self, p: Pick, t: int) -> dict:
        facts = {"plain_words": self.plain_words(p, t), "starting_rate": self.starting_rate(p, t),
                 "related": self.related.find(self.w, p, t, self.cluster), "news": []}
        e = self.w.events[p.event]
        out = {"row_id": self.w.ids[p.market], "event_id": e.id, "topic": e.topic, "facts": facts, "features": self.features(p, facts, (p.deadline - p.as_of).days)}
        check_known(out, t)
        if e.id in {x["event"] for x in facts["plain_words"]["results"]} | {x["event_id"] for x in facts["related"]}:
            raise R.LeakError(f"{out['row_id']}: its own event is among its facts")
        out["formula"] = formula.predict(out["features"], e.topic)
        return out


def pick(w: World, market_id: str, t: int) -> Optional[Pick]:
    """The question as the formula sees it, or None if it cannot be asked: unknown, no stated deadline, or a deadline that is over."""
    i = w.at.get(market_id)
    if i is None or not w.deadline[i]:
        return None
    from datetime import date
    day, end = datetime.fromtimestamp(t, timezone.utc).date(), date.fromordinal(int(w.deadline[i]))
    left = (end - day).days
    if left < 1:
        return None
    b = R.bucket_of(left)
    return Pick(i, int(w.ev[i]), "live", day, end, len(R.BUCKETS) - 1 if b is None else b)   # over 60 days: the group "31 to 60 days" (see BUILD.md)
