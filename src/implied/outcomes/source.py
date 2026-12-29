"""Reads ``kalshi.db`` and ``pm.db`` (both ``mode=ro``) into a :class:`World`.

Order matters and is fixed: (1) wording of all markets, with the excluded events marked from their ids; (2) their twins are found from
wording and dates (``links``); (3) settlements and prices are read, through a join on the ids that are left. An excluded event therefore
never has a settlement or a price in memory.

``close_time`` is kept under a private name and answers one question only: was this market open at a given moment (D-52)?
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..data.kalshi_deadlines import stated_deadline, stated_period, ticker_date
from ..forecaster.exclusions import load_exclusions
from ..method.bank.sports import sports_reason
from ..method.signals.build_base_rates import pm_category, tune_events
from . import rules as R
from .election_dates import ElectionDates

ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "eval" / "method_v1" / "pilot"
_DATE_BITS = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\d*|\b20\d\d\b|\b\d{1,2}/\d{1,2}\b", re.I)
_NAMES_A_DAY = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b|\b20\d\d\b|\b\d{1,2}/\d{1,2}\b")
_NUMBER = re.compile(r"(?<![A-Za-z0-9])[-+]?\$?\d[\d,.:]*(?![A-Za-z0-9])")
PM_TOPICS = ("geopolitics", "politics", "economics")
NUMERIC = ("greater", "greater_or_equal", "less", "less_or_equal", "between")


def ro(path) -> sqlite3.Connection:
    """Read-only. ``"history.db|today.db"`` (``local30b.live``) opens both as one: a market or event of today's file replaces the older one."""
    first, _, today = str(path).partition("|")
    con = sqlite3.connect(Path(first).resolve().as_uri() + "?mode=ro", uri=True)
    if today:
        con.execute("ATTACH DATABASE ? AS today", (Path(today).resolve().as_uri() + "?mode=ro",))
        for table, key, cols in (("markets", "id", "id, title, rules, raw, open_time, close_time, event_ticker"),
                                 ("kalshi_events", "event_ticker", "event_ticker, series_ticker, title, category, mutually_exclusive, recurring"),
                                 ("kalshi_series", "series_ticker", "series_ticker, tags, recurring"),
                                 ("kalshi_settlements", "market_id", "market_id, outcome, settlement_ts, expiration_value")):
            con.execute(f"CREATE TEMP VIEW {table} AS SELECT {cols} FROM today.{table} UNION ALL SELECT {cols} FROM main.{table} "
                        f"WHERE {key} NOT IN (SELECT {key} FROM today.{table})")
        con.execute("CREATE TEMP VIEW kalshi_candles AS SELECT market_id, ts, rule_price FROM today.kalshi_candles")  # older prices are over a week old
    return con


def pilot_events(folder: Path = PILOT) -> frozenset:
    """Events of every committed pilot candidate file (the rule of ``method/synthetic.py`` on branch method-v1-synthetic)."""
    out = frozenset(c["event_ticker"] for p in sorted(Path(folder).rglob("pilot_pull_*.json"))
                    for c in json.loads(p.read_text(encoding="utf-8")).get("candidates") or ())
    if not out:
        raise ValueError(f"no pilot candidates under {folder}: the pilot's events could not be kept out")
    return out


@dataclass(frozen=True)
class Banned:
    """Events kept for evaluation. ``why`` works from ids alone."""
    d54: object
    tune: frozenset
    pilot: frozenset

    @classmethod
    def load(cls) -> "Banned":
        return cls(load_exclusions(), tune_events(), pilot_events())

    def why(self, event: str, market_id: str = "") -> Optional[str]:
        if self.d54.has_event(event) or (market_id and self.d54.has_id(market_id)):
            return "D-54"
        if event in self.tune:
            return "older TUNE events"
        return "pilot candidates" if event in self.pilot else None


@dataclass
class Event:
    id: str
    venue: str
    series: str
    title: str
    category: str
    topic: str
    exclusive: bool                     # only one outcome can win
    recurring: bool
    markets: list = field(default_factory=list)      # positions in the market columns
    banned: Optional[str] = None        # D-54, older TUNE, pilot, or "twin of ..."
    dropped: Optional[str] = None       # sports, wording
    known_from: Optional[date] = None   # the election day was fixed only then


@dataclass
class World:
    """Market columns (one position per market) and events. ``settled``: epoch seconds or NEVER; ``outcome``: 0, 1, or -1 (none, void)."""
    ids: list
    ev: np.ndarray
    opened: np.ndarray
    _close: np.ndarray
    deadline: np.ndarray                # ordinal of the stated deadline, 0 = none
    floor: np.ndarray
    cap: np.ndarray
    strike: np.ndarray                  # index into STRIKES
    sub: list                           # name of the YES outcome
    unit: np.ndarray                    # index into units: wording without dates and numbers
    units: list
    events: list
    paths: dict
    settled: np.ndarray = None
    outcome: np.ndarray = None
    value: list = None                  # the settled value as Kalshi wrote it
    price_at: np.ndarray = None         # start of each market's prices; length n + 1
    price_ts: np.ndarray = None
    price: np.ndarray = None
    funnel: dict = field(default_factory=dict)

    def __post_init__(self):
        self.at = {m: i for i, m in enumerate(self.ids)}
        self.event_at = {(e.venue, e.id): k for k, e in enumerate(self.events)}
        self._con = {}
        self._words = {}

    # -- the only use of close_time
    def open_at(self, i, t: int):
        return (self.opened[i] <= t) & (self._close[i] > t)

    def last_price(self, i: int, t: int, max_age: int = 7 * R.DAY) -> Optional[tuple]:
        """(price, its time): the newest stored price with time <= t and at most ``max_age`` old."""
        a, b = int(self.price_at[i]), int(self.price_at[i + 1])
        k = a + int(np.searchsorted(self.price_ts[a:b], t, side="right")) - 1
        if k < a or self.price_ts[k] < t - max_age:
            return None
        return float(self.price[k]), int(self.price_ts[k])

    def words(self, i: int) -> dict:
        """Title, rules and outcome name of one market, read from the database when needed."""
        if i not in self._words:
            mid = self.ids[i]
            venue = mid.split(":", 1)[0]
            if venue not in self._con:
                self._con[venue] = ro(self.paths[venue])
            title, rules = self._con[venue].execute("SELECT title, rules FROM markets WHERE id = ?", (mid,)).fetchone()
            self._words[i] = {"title": R.clean(title), "rules": R.clean(rules), "sub": self.sub[i],
                              "primary": R.clean((rules or "").split("\n\n")[0])}
        return self._words[i]

    def question(self, i: int) -> str:
        w = self.words(i)
        t, s = w["title"], w["sub"]
        return t if not s or s.lower() in ("yes", "no") or s.lower() in t.lower() else f"{t} - {s}"

    def truncated(self, as_of: int) -> "World":
        """A copy of the world as it was at as_of: later settlements, prices and markets are deleted, and closing times that lie ahead
        are unknown. For the rebuild check R1."""
        keep = self.price_ts <= as_of
        per = np.add.reduceat(np.append(keep, 0).astype(np.int64), self.price_at[:-1].clip(max=len(keep))) if len(self.ids) else []
        per = np.where(np.diff(self.price_at) > 0, per, 0)
        late = self.settled >= as_of
        value = [None if x else v for x, v in zip(late, self.value)]
        out = replace(self, settled=np.where(late, R.NEVER, self.settled), outcome=np.where(late, -1, self.outcome), value=value,
                      _close=np.where(self._close > as_of, R.NEVER, self._close),
                      opened=np.where(self.opened > as_of, R.NEVER, self.opened),
                      price_at=np.concatenate([[0], np.cumsum(per)]).astype(np.int64), price_ts=self.price_ts[keep], price=self.price[keep])
        out._words = self._words
        return out


STRIKES = ("",) + NUMERIC + ("custom", "structured", "functional")


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


class _Columns:
    def __init__(self):
        self.c = defaultdict(list)
        self.keys: dict = {}
        self.units: list = []

    def unit(self, title, sub, event_title, rules, row) -> int:
        from ..method.bank.twins import _DATE
        key = tuple(_NUMBER.sub("#", _DATE.sub("@", x)) for x in (title, sub, event_title, rules)) + (row["strike_type"],)
        if key not in self.keys:
            self.keys[key] = len(self.units)
            self.units.append({"ticker": f"u{len(self.units)}", "event_ticker": f"u{len(self.units)}", "market_title": title,
                               "yes_sub_title": sub, "event_title": event_title, "rules_primary": rules, **row})
        return self.keys[key]

    def add(self, **kw):
        for k, v in kw.items():
            self.c[k].append(v)

    def world(self, events, paths) -> World:
        c = self.c
        for i, k in enumerate(c["ev"]):
            events[k].markets.append(i)
        i64 = lambda k: np.array(c[k], dtype=np.int64)
        return World(ids=c["ids"], ev=i64("ev"), opened=i64("opened"), _close=i64("close"), deadline=i64("deadline"),
                     floor=np.array(c["floor"], dtype=float), cap=np.array(c["cap"], dtype=float), strike=np.array(c["strike"], dtype=np.int8),
                     sub=c["sub"], unit=i64("unit"), units=self.units, events=events, paths=paths)


def release_day(topic: str, stated: Optional[date], title: str, rules: str, event: str, opened: int) -> Optional[date]:
    """"US GDP growth in Q3 2026" with event ticker ``KXGDP-26OCT30``: the number comes out on 30 October, so the question is open until then.
    Kalshi's ticker gives the day when it lists the event. Used only where the wording names just a period that ends up to 75 days before
    a ticker *day*, for numbers that somebody publishes (amendment 2)."""
    if stated is None or topic not in ("economics", "companies"):
        return stated
    coded, precision = ticker_date(event)
    end = stated_period(title, rules, event, opened)
    return coded if precision == "day" and end == stated and 0 < (coded - end).days <= 75 else stated


_RULE_DAY = re.compile(r"\b(before|by|on)\s+((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)\.?\s+(\d{1,2}),?\s+(20\d\d)\b", re.I)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def day_in_rules(rules: str) -> tuple:
    """``(before|by|on, y, m, d)`` for every full date in the first sentence of the rules."""
    head = rules.split("\n\n")[0].split(" then the market resolves")[0]
    return tuple((w.lower(), int(y), _MONTHS.index(m[:3].lower()) + 1, int(d)) for w, m, d, y in _RULE_DAY.findall(head))


def exact_day(stated: Optional[date], title: str, rules: str, event: str, opened: int) -> Optional[date]:
    """The wording names only a month, but the rules say "before May 17, 2026": the day in the rules is the deadline, not the end of the month."""
    end = stated_period(title, rules, event, opened) if stated else None
    if end is None or end != stated:
        return stated
    try:
        days = {date(y, m, d) - timedelta(days=w == "before") for w, y, m, d in day_in_rules(rules)}
    except ValueError:
        return stated
    day = days.pop() if len(days) == 1 else None
    return day if day and day < end and (end - day).days <= 31 and R.ts(day) > opened else stated


def _long_enough(event: str, deadline: Optional[date], opened: Optional[int]) -> bool:
    return bool(deadline and opened and R.planned_dates(event, deadline, opened))


def load_wording(kalshi_db, pm_db, banned: Banned, dates: ElectionDates, log=print) -> World:
    """Step 1. No settlement, result or price is selected here."""
    col, events, n = _Columns(), [], Counter()
    paths = {"kalshi": str(kalshi_db), "polymarket": str(pm_db) if pm_db else None}
    con = ro(kalshi_db)
    meta = {r[0]: r for r in con.execute("SELECT event_ticker, series_ticker, title, category, mutually_exclusive, recurring FROM kalshi_events")}
    n["events in kalshi.db"] = len(meta)
    tags = {s: json.loads(t or "[]") for s, t in con.execute("SELECT series_ticker, tags FROM kalshi_series")}
    first: dict = {}
    for mid, e, op in con.execute("SELECT id, event_ticker, open_time FROM markets"):
        old = first.get(e)
        if op is not None and (old is None or op < old[1]):
            first[e] = (old[0] if old and old[0] < mid else mid, op)
        elif old and mid < old[0]:
            first[e] = (mid, old[1])
    # A series none of whose events can ever be asked a day ahead (15-minute and daily price ladders) is not read any further.
    alive = set()
    for e, (mid, op) in first.items():
        if e not in meta:
            continue
        s = meta[e][1]
        if s in alive:
            continue
        title, rules = con.execute("SELECT title, rules FROM markets WHERE id = ?", (mid,)).fetchone()
        d = stated_deadline(title or "", rules or "", e, op)[0]
        if d is None or _long_enough(e, d, op) or meta[e][3] == "elections" or banned.why(e, mid):
            alive.add(s)
    where = {}
    for e in sorted(first):
        if e not in meta:
            continue
        _, s, title, cat, mx, rec = meta[e]
        if s not in alive:
            n["events in series that never open a day ahead"] += 1
            continue
        where[e] = len(events)
        events.append(Event(e, "kalshi", s, R.clean(title), cat or "", R.topic_of(cat, tags.get(s)), bool(mx), bool(rec), banned=banned.why(e)))
    log(f"kalshi: {len(meta)} events, {len(events)} in series that can be asked a day ahead")
    seen, shapes = {}, {}
    for mid, title, rules, raw, op, cl, e in con.execute("SELECT id, title, rules, raw, open_time, close_time, event_ticker FROM markets"):
        k = where.get(e)
        if k is None or op is None:
            continue
        ev, m = events[k], json.loads(raw or "{}")
        if ev.banned is None and banned.d54.has_id(mid):
            ev.banned = "D-54"
        title, sub = R.clean(title), R.clean(m.get("yes_sub_title"))
        st = m.get("strike_type") or ""
        # The deadline is read once per event and set of dates. The dates may be in the rules only: "through 10:00 AM ET October 16".
        key = (k, tuple(_DATE_BITS.findall(title)), tuple(_DATE_BITS.findall((rules or "").split("\n\n")[0])))
        if key not in seen:
            d, src = stated_deadline(title, rules or "", e, op)
            if ev.topic == "elections":        # no day in the wording: the table of election days
                d, known = dates.resolve(ev, title, d, src)
                ev.known_from = ev.known_from or known
            d = release_day(ev.topic, d, title, rules or "", e, op)
            d = exact_day(d, title, rules or "", e, op)
            seen[key] = d.toordinal() if d else 0
        shape = (k, st, _NUMBER.sub("#", title)) if st in NUMERIC else None      # rungs of one ladder share their wording but for the numbers
        unit = shapes.get(shape)
        if unit is None:
            row = {"strike_type": st, "category": ev.category, "series_ticker": ev.series, "tags": m.get("tags"),
                   "event_sub_title": R.clean(m.get("event_sub_title"))}
            unit = col.unit(title, sub, ev.title, R.clean((rules or "").split("\n\n")[0]), row)
            if shape:
                shapes[shape] = unit
        col.add(ids=mid, ev=k, opened=op, close=R.NEVER if cl is None else cl, deadline=seen[key], floor=_num(m.get("floor_strike")),
                cap=_num(m.get("cap_strike")), strike=STRIKES.index(st) if st in STRIKES else 0, sub=sub,
                unit=unit)
    if pm_db:
        _load_polymarket(ro(pm_db), col, events, banned, n)
    w = col.world(events, paths)
    w.funnel["loaded"] = dict(n)
    _drop_wordings(w)
    log(f"{len(w.ids)} markets, {len(w.units)} distinct wordings")
    return w


def _load_polymarket(con, col, events, banned, n) -> None:
    where: dict = {}
    for mid, title, rules, op, end, e, raw in con.execute("SELECT id, title, rules, open_time, close_time, series, raw FROM markets ORDER BY id"):
        n["markets in pm.db"] += 1
        m = json.loads(raw or "{}")
        cat = pm_category(m.get("tags") or [])
        why = banned.why(e, mid)
        if op is None or not e or (cat not in PM_TOPICS and not why):
            continue
        if e not in where:
            where[e] = len(events)
            events.append(Event(e, "polymarket", e, R.clean(m.get("event_title")) or R.clean(title), cat, R.topic_of(cat),
                                bool(m.get("negRisk")), False))
        ev = events[where[e]]
        ev.banned = ev.banned or why
        title, sub = R.clean(title), R.clean(m.get("groupItemTitle"))
        d = stated_deadline(title, "", "", op)[0]                  # what the title says; the scheduled end is sometimes another day
        if d is None and end:
            d = R.day_of(end)
        row = {"strike_type": "", "category": cat, "series_ticker": e, "tags": m.get("tags"), "event_sub_title": ""}
        col.add(ids=mid, ev=where[e], opened=op, close=R.NEVER, deadline=d.toordinal() if d else 0, floor=float("nan"), cap=float("nan"),
                strike=0, sub=sub, unit=col.unit(title, sub, ev.title, R.clean((rules or "").split("\n\n")[0]), row))


def _drop_wordings(w: World) -> None:
    """Sports, a relative date without a date, wordings that speak of a settlement. From the wording alone."""
    bad = []
    for u in w.units:
        probe = {**u, "title": u["market_title"]}
        why = "sports" if sports_reason(probe) else None
        if why is None and R.SETTLED_TALK.search(f"{u['market_title']} {u['rules_primary']}"):
            why = "wording speaks of a settlement"
        if why is None and R.RELATIVE_DATE.search(u["market_title"] + " " + u["event_title"]) and not (
                _NAMES_A_DAY.search(u["event_title"]) or _NAMES_A_DAY.search(u["market_title"])):
            why = "relative date without a date"
        bad.append(why)
    for e in w.events:
        e.dropped = next((bad[w.unit[i]] for i in e.markets if bad[w.unit[i]]), None)


def load_outcomes(w: World, log=print) -> None:
    """Step 3: settlements and prices, for the events that are left. The join list holds no excluded id."""
    n = len(w.ids)
    w.settled, w.outcome, w.value = np.full(n, R.NEVER), np.full(n, -1, dtype=np.int8), [None] * n
    ok = [i for e in w.events if not e.banned and not e.dropped for i in e.markets]
    kal = [(w.ids[i],) for i in ok if w.ids[i].startswith("kalshi:")]
    con = ro(w.paths["kalshi"])
    con.execute("CREATE TEMP TABLE allowed (id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO allowed VALUES (?)", kal)
    for mid, y, t, v in con.execute("SELECT s.market_id, s.outcome, s.settlement_ts, s.expiration_value FROM temp.allowed a "
                                    "CROSS JOIN kalshi_settlements s ON s.market_id = a.id"):
        i = w.at[mid]
        if t is not None and t < R.CUTOFF:
            w.settled[i], w.outcome[i], w.value[i] = t, y if y in (0, 1) else -1, v
    rows = con.execute("SELECT c.market_id, c.ts, c.rule_price FROM temp.allowed a CROSS JOIN kalshi_candles c ON c.market_id = a.id "
                       "WHERE c.rule_price IS NOT NULL AND c.ts < ?", (R.CUTOFF,))
    got = [np.array([(w.at[m], t) for m, t, _ in ()], dtype=np.int64).reshape(-1, 2)]
    prices = [np.zeros(0)]
    while chunk := rows.fetchmany(200_000):
        got.append(np.array([(w.at[m], t) for m, t, _ in chunk], dtype=np.int64))
        prices.append(np.array([p for _, _, p in chunk], dtype=float))
    if w.paths.get("polymarket"):
        pm = ro(w.paths["polymarket"])
        for i in ok:
            if not w.ids[i].startswith("polymarket:"):
                continue
            t, y = pm.execute("SELECT resolve_time, outcome FROM markets WHERE id = ?", (w.ids[i],)).fetchone()
            if t is not None and t < R.CUTOFF:
                w.settled[i], w.outcome[i], w._close[i] = t, y if y in (0, 1) else -1, t
            r = pm.execute("SELECT ts, price FROM prices WHERE market_id = ? AND price IS NOT NULL AND ts < ?", (w.ids[i], R.CUTOFF)).fetchall()
            if r:
                got.append(np.array([(i, t) for t, _ in r], dtype=np.int64))
                prices.append(np.array([p for _, p in r], dtype=float))
    key, price = np.concatenate(got), np.concatenate(prices)
    fine = (price > 0) & (price < 1)
    key, price = key[fine], price[fine]
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, w.price = key[order], price[order]
    w.price_ts = key[:, 1].copy()
    w.price_at = np.searchsorted(key[:, 0], np.arange(n + 1)).astype(np.int64)
    log(f"settlements of {int((w.settled < R.NEVER).sum())} markets and {len(w.price)} prices read, for allowed ids only")
