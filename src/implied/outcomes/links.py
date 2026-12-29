"""Which events are the same question, or hang on the same fact. The rules are those of ``method.bank.twins``; this module only runs them
over many markets at once.

Markets that differ only in dates and numbers share one *unit* of wording. The wording rules are checked once per pair of units, and the
rules on deadlines (45 days) and strikes on the markets themselves. ``close_time`` is never passed on, so the deadline is the stated one.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable, Optional

import numpy as np

from ..method.bank import twins as T
from . import rules as R

_CUTOFF = re.compile(r"\b(?:before|by|when will|until|no later than)\b", re.I)


class UnitIndex(T.TwinIndex):
    """``TwinIndex`` over units. Only its wording rules are used. ``MARGIN``: the similarity depends on which markets are in the collection
    (rare words weigh more), so a pair counts from a little below the module's limit. That can only exclude more."""
    MARGIN = 0.05

    def _number_links(self, i: int) -> set:
        return set()

    def _conflict_ok(self, i, j, sim, proper) -> bool:
        return super()._conflict_ok(i, j, sim + self.MARGIN, proper)

    def pairs(self, left: np.ndarray, right: np.ndarray, block: int = 400) -> Iterable[tuple[int, int, bool, bool]]:
        """(unit, unit, twin wording?, same situation?) for every pair that passes the wording rules."""
        full, title, event, both = (m[right].T.tocsr() for m in (self._full, self._title, self._event, self._both))
        for a in range(0, len(left), block):
            rows = left[a:a + block]
            sims = [(self._full[rows] @ full), (self._title[rows] @ title), (self._both[rows] @ both), (self._event[rows] @ title),
                    (self._title[rows] @ event), (self._event[rows] @ event)]
            best, same = {}, {}
            for k, s in enumerate(sims):
                s = s.tocoo()
                ok = s.data >= T.TWIN_SIM - self.MARGIN
                into = same if k == 5 else best
                for i, j, v in zip(s.row[ok], s.col[ok], s.data[ok]):
                    key = (int(rows[i]), int(right[j]))
                    if v > into.get(key, 0.0):
                        into[key] = float(v)
            for i, j in sorted(best.keys() | same.keys()):
                v = best.get((i, j), 0.0)
                twin = bool(v) and self._conditions(i) == self._conditions(j) and self._entity_ok(i, j) and self._conflict_ok(i, j, v, self.proper)
                v = same.get((i, j), 0.0)
                near = bool(v) and self._conflict_ok(i, j, v, self.event_proper)
                if twin or near:
                    yield i, j, twin, near


def _strike(floor: np.ndarray, cap: np.ndarray) -> np.ndarray:
    n = (~np.isnan(floor)).astype(int) + (~np.isnan(cap)).astype(int)
    return np.where(n > 0, (np.nan_to_num(floor) + np.nan_to_num(cap)) / np.maximum(n, 1), np.nan)


def _strikes_ok(a: float, b: np.ndarray) -> np.ndarray:
    if np.isnan(a):
        return np.ones(len(b), dtype=bool)
    top = np.maximum(abs(a), np.abs(b))
    whole = (a == np.floor(a)) & (b == np.floor(b)) & (top >= 10)
    with np.errstate(invalid="ignore"):
        return np.isnan(b) | (np.abs(a - b) <= np.maximum(T.STRIKE_TOL * top, np.where(whole, 2.0, 0.0)))


class Links:
    def __init__(self, w):
        self.w = w
        self.index = UnitIndex(w.units)
        self.strike = _strike(w.floor, w.cap)
        order = np.argsort(w.unit, kind="stable")
        self.order, self.start = order, np.searchsorted(w.unit[order], np.arange(len(w.units) + 1))
        self._cells: dict = {}

    def markets(self, unit: int) -> np.ndarray:
        return self.order[self.start[unit]:self.start[unit + 1]]

    def _cell(self, unit: int) -> tuple:
        """Distinct (event, deadline, strike) of a unit, as arrays: ladders repeat them thousands of times."""
        if unit not in self._cells:
            m = self.markets(unit)
            m = m[self.w.deadline[m] > 0]
            x = np.unique(np.column_stack([self.w.ev[m], self.w.deadline[m], self.strike[m]]), axis=0) if len(m) else np.zeros((0, 3))
            self._cells[unit] = (x[:, 0].astype(np.int64), x[:, 1], x[:, 2])
        return self._cells[unit]

    def linked_events(self, events: Iterable[int]) -> dict:
        """{event: (kind, one of ``events``)} for every other event that is a twin of, or about the same situation as, one of ``events``."""
        w, source = self.w, set(events)
        mine = defaultdict(set)
        for k in source:
            for i in w.events[k].markets:
                mine[int(w.unit[i])].add(k)
        left = np.array(sorted(mine), dtype=np.int64)
        everything = np.arange(len(w.units))
        out: dict = {}
        for u, v, twin, near in self.index.pairs(left, everything):
            ev, dl, st = self._cell(v)
            if not len(ev):
                continue
            fresh = np.array([e not in source and e not in out for e in ev])
            if not fresh.any():
                continue
            ev, dl, st = ev[fresh], dl[fresh], st[fresh]
            eu, du, su = self._cell(u)
            own = np.array([e in source for e in eu], dtype=bool)
            keys = np.unique(np.column_stack([du[own], su[own]]), axis=0) if twin else np.unique(np.column_stack([du[own], np.full(own.sum(), np.nan)]), axis=0)
            hit = np.zeros(len(ev), dtype=bool)
            for d, s in keys:
                hit |= (np.abs(dl - d) <= T.TWIN_DAYS) & (_strikes_ok(s, st) if twin and not near else True)
                if hit.all():
                    break
            for e in np.unique(ev[hit]):
                out[int(e)] = ("twin" if twin else "same situation", w.events[int(eu[own][0])].id)
        return out


def row_for(w, i: int, words: Optional[dict] = None) -> dict:
    """One market as the rows ``TwinIndex`` expects, with its own wording (not that of its unit's first market). No close_time."""
    x, u, e = words or w.words(i), w.units[w.unit[i]], w.events[w.ev[i]]
    num = lambda v: None if np.isnan(v) else float(v)
    return {"ticker": w.ids[i], "event_ticker": e.id, "series_ticker": e.series, "market_title": x["title"], "yes_sub_title": w.sub[i],
            "event_title": e.title, "rules_primary": x["primary"], "strike_type": u["strike_type"], "category": e.category,
            "floor_strike": num(w.floor[i]), "cap_strike": num(w.cap[i]), "open_time": int(w.opened[i])}


def named_links(w, index: Optional[UnitIndex] = None) -> list[set]:
    """Per event: the persons, companies and US presidential races its markets hang on (the ``who:`` and ``race:`` links of the twin module)."""
    index = index or UnitIndex(w.units)
    of = []
    for i, u in enumerate(w.units):
        s = {"who:" + "-".join(sorted(index.name[i]))} if index.name[i] else set()
        year = T._us_president_race(u)
        of.append(s | ({f"race:us-president-{year}"} if year else set()))
    return [set().union(*(of[w.unit[i]] for i in e.markets)) for e in w.events]


def exclude_twins(w, log=print) -> Links:
    """Step 2: mark every event that is linked to an excluded one, on either venue. Wording and stated deadlines only."""
    links = Links(w)
    links.named = named_links(w, links.index)
    banned = [k for k, e in enumerate(w.events) if e.banned]
    hit = links.linked_events(banned)
    names = {x: w.events[k].id for k in reversed(banned) for x in links.named[k]}
    n = defaultdict(int)
    for k, e in enumerate(w.events):
        if e.banned:
            continue
        shared = sorted(links.named[k] & names.keys())
        if k in hit:
            kind, other = hit[k]
        elif shared:
            kind, other = "same person or race", names[shared[0]]
        else:
            continue
        e.banned = f"twin ({kind}) of {other}"
        n[kind] += 1
    w.funnel["linked to an excluded event"] = dict(n)
    log(f"linked to an excluded event: {dict(n)}")
    return links


def clusters(w, chosen: dict, day: dict, topic: dict, rule: str = "plan") -> dict:
    """{event: cluster id} for ``chosen`` = {event position: [its chosen markets]}. ``day``: {event: deadline}, ``topic``: {event: topic}.

    Links: the twin index run over the chosen markets themselves (real wording, deadlines and strikes), the same deadline day for economics,
    markets and weather, and the same election day in one country. ``rule="literal"`` keeps every link. ``rule="plan"`` (amendment 2) leaves out
    the wording and name links between two *periodic* events with different deadline days: next month's CPI is another fact, and is not the
    same question asked twice. Periodic: a recurring series, a series with at least three deadline days, or one of the same-day topics.
    A "before <date>" question outside those topics is never treated so, because "before July" and "before August" hang on one fact.
    """
    events = sorted(chosen)
    rows = [row_for(w, i) for k in events for i in chosen[k]]
    owner = [k for k in events for _ in chosen[k]]
    index = T.TwinIndex(rows)
    parent = {k: k for k in events}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    days = defaultdict(set)
    for e in w.events:
        for i in e.markets:
            if w.deadline[i]:
                days[(e.venue, e.series)].add(int(w.deadline[i]))

    def periodic(k):
        e = w.events[k]
        if topic[k] in R.SAME_DAY_TOPICS:
            return True
        words = " ".join([e.title, *(w.words(i)["title"] for i in chosen[k])])
        return not _CUTOFF.search(words) and (e.recurring or len(days[(e.venue, e.series)]) >= 3)

    periodic = {k: periodic(k) for k in events}

    def apart(a, b):
        return rule == "plan" and day[a] != day[b] and periodic[a] and periodic[b]

    at = {(w.events[k].id): k for k in events}
    by_key = defaultdict(list)
    for r, k in zip(rows, owner):
        for link in index.cluster_links(r):
            if link.startswith("event:"):
                other = at[link[6:]]
                if other != k and not apart(k, other):
                    join(k, other)
            else:
                by_key[link].append(k)
    for ks in by_key.values():
        for a in ks:
            for b in ks:
                if a < b and not apart(a, b):
                    join(a, b)
    same = defaultdict(list)
    for k in events:
        if topic[k] in R.SAME_DAY_TOPICS:
            same[(topic[k], day[k])].append(k)
        elif topic[k] == "elections":
            same[("elections", country(w, k), day[k])].append(k)
    for ks in same.values():
        for b in ks[1:]:
            join(ks[0], b)
    names = defaultdict(list)
    for k in events:
        names[find(k)].append(w.events[k].id)
    return {k: "cluster:" + min(names[find(k)]) for k in events}


_ABROAD = None


def country(w, k: int) -> str:
    """'US' unless the event names another country (election clusters: one election day per country)."""
    global _ABROAD
    if _ABROAD is None:
        _ABROAD = re.compile(
            r"\b(australia|brazil|canad|quebec|alberta|british columbia|ontario|japan|german|bavaria|saxony|berlin|rhineland|baden|mecklenburg|france|french|paris|"
            r"ital|spain|spanish|andalus|portug|dutch|netherlands|belg|denmark|danish|faroe|sweden|swedish|norw|finland|iceland|ireland|irish|scot|wales|welsh|"
            r"united kingdom|british|uk|london|manchester|makerfield|clacton|poland|polish|czech|slovak|sloven|hungar|roman|bulgar|serbia|kosovo|"
            r"moldov|ukrain|russia|armenia|georgian|turk|cypr|israel|iraq|iran|egypt|leban|syria|india|bihar|bengal|kerala|tamil|nepal|bangladesh|"
            r"pakistan|sri lanka|thai|vietnam|malaysia|philippin|indonesia|korea|taiwan|taipei|china|hong kong|mongol|kazakh|new zealand|zambia|tanzania|"
            r"uganda|kenya|cameroon|ivory|ghana|nigeria|malawi|gambia|benin|guinea|ethiopia|south africa|seychelles|cape verde|colombia|peru|chile|"
            r"argentin|bolivia|ecuador|paraguay|uruguay|venezuel|costa rica|hondura|guatemal|haiti|jamaica|trinidad|barbados|bahamas|st\.? vincent|"
            r"guyana|estonia|latvia|lithuania|croatia|bosnia|malta|greek|greece|austria|switz|swiss|farrer|victoria|nauru|greenland)", re.I)
    m = _ABROAD.search(w.events[k].title)
    return m[1].lower() if m else "US"
