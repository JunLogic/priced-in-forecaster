"""Twins (the same question in another Kalshi event) and question clusters. Deterministic: wording and dates only, no
model, no price.

**Twins.** Kalshi lists the same question under several events (``KXTRUMPADMINLEAVE-26JUN-SCHE`` and
``KXCHEUNGOUT-26DEC-27JAN01``: "Steven Cheung out as White House Communications Director before 2027"). In the denied
modes a twin's price gives the target away, so twins join ``denied_tickers`` and their prices ``Target.twin_snapshot``.
Market B in another event is a twin of market A when all six hold:

1. *wording*: an IDF-weighted cosine of the normalised wording >= ``TWIN_SIM`` (the best of: title + outcome + rules;
   title + outcome; event title + title + outcome; one's event title against the other's title). Normalised: accents and
   zero-width characters removed, dates and bare numbers dropped, both US parties read as "party" (the complement of a
   price is the price), leave/out/depart/resign as one word, light stemming;
2. *entity*: a named outcome ("Steven Cheung") of either side appears in the other's wording;
3. *no conflict*: not both sides name something the other does not (Michigan against California); if only one side
   does, the cosine must reach ``TWIN_SIM_NARROWER`` (a narrower question);
4. *condition*: both or neither mention each of ``_CONDITIONS`` (vice, nominee, primary, run, removed, nominal, ...):
   "wins the nomination" is not "runs for the nomination";
5. *deadline*: the two deadlines (``question.deadline_of``) lie within ``TWIN_DAYS`` days (K3's 45);
6. *strike*: two numeric strikes differ by at most ``STRIKE_TOL`` (25%), or 2 units of a count; of one twin event only
   the ``TWINS_PER_EVENT`` nearest are kept, and ``MAX_TWINS`` per question.

The rule is for flagging, not for safety: it finds the near-identical question so that the leak scanner knows its
price and the clusters hold together. It is a word rule and will miss pairs, so the runner's market tool refuses EVERY
open market's price in the denied modes (BANK.md).

**Clusters.** ``cluster_links(row)`` names what a question hangs on: ``event:<ticker>`` for its own event, its twins'
events and events on the same subject (event-title cosine >= ``SITUATION_SIM`` with rule 3 and 4); ``who:<name>`` for
a named outcome (a person, a company; parties do not count); ``race:us-president-<year>``; ``number:<n>@<month>/<category>``
for an unusual number shared by few events ("1550" on an AI leaderboard). Two questions are linked (``linked``) when one's
own event is among the other's links or they share any other link; a cluster is a connected set of SAMPLED questions
(``assign_clusters``), so nothing chains through questions outside the bank. The sampler caps clusters as it caps
events, and scorers resample clusters. Links are stored on the Target, so ``assign_clusters`` also pools banks of
different days.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from typing import Iterable, Optional, Sequence

import numpy as np

from ...data.kalshi_twins import TWIN_DAYS
from .families import date_cap
from .question import deadline_of

__all__ = ["TWIN_SIM", "TWIN_SIM_NARROWER", "SITUATION_SIM", "TWIN_DAYS", "MAX_TWINS", "TwinIndex", "tokens", "linked",
           "assign_clusters"]

TWIN_SIM = 0.60
TWIN_SIM_NARROWER = 0.75
SITUATION_SIM = 0.60
MAX_TWINS, TWINS_PER_EVENT = 12, 4
STRIKE_TOL = 0.25
RARE_NUMBER_EVENTS = 3  # a number of 4+ digits in 2 to 3 events of one category and deadline month is a shared subject
DAY = 86400

_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
          r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE = re.compile(rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+20\d\d\b|\b{_MONTH}\.?\s+20\d\d\b|"
                   rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b|\b20\d\d\b", re.I)
_PHRASES = [(re.compile(p), r) for p, r in (
    (r"\bu\.\s?s\.(?:\s?a\.)?|\bus\b|\busa\b|\bunited states(?: of america)?\b", " usa "),
    (r"\bu\.\s?k\.|\bunited kingdom\b", " uk "),
    (r"\b(?:democratic|republican)(?: party)?\b|\bdemocrats?\b|\brepublicans?\b|\bgop\b", " party "),
    (r"\b(?:president )?donald (?:j\.? )?trump\b|\bpresident trump\b", " trump "),
    (r"\bmayoral\b", " mayor "), (r"\bpresidency\b|\bpresidential\b", " president "),
    (r"\b(?:leaves?|departs?|left|out|ousted|resigns?|resigned|departure)\b", " leave "))]
_STOP = frozenset("the a an of in on at to for by will be is are was were what who which when how many much than that "
                  "this these those does do did if then market markets resolve resolves resolved yes no and or from with "
                  "as it its has have had any after before issuance et est edt during end ending year between above below "
                  "over under more less least exactly not whether would their his her there".split())
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
_CAPITAL = re.compile(r"(?<!^)(?<![.?!:] )(?<![\w'’-])[A-Z][\w.'’-]+")
_NOT_A_NAME = re.compile(r"^(?:yes|no|other|none|tie|before|by|after|on|in|above|below|at least|at most|exactly|between|"
                         r"more|less|fewer|over|under|up|down|increase|decrease)\b|^[\W\d]", re.I)
_MONTHS = frozenset("jan january feb february mar march apr april may jun june jul july aug august sep sept september oct "
                    "october nov november dec december".split())
_PRESIDENT = re.compile(r"\bpresident(?:ial|s|cy)?\b|\bvice presiden", re.I)
_RACE_WORD = re.compile(r"\bnomin|\bprimar|\bcaucus|\belection\b|\bticket\b|\bpopular vote\b|\bwin\b|\brun for\b|\bmatchup\b",
                        re.I)
_DEMONYM = re.compile(r"\b(?!american\b|european\b|puerto rican\b)[a-z]+(?:ian|ean|ese|ish|nch|xican|razilian|iwanese)\b", re.I)
_US_RACE = re.compile(r"\b(?:democrat(?:ic|s)?|republicans?|u\.s\.|us|united states)\b", re.I)
_CONDITIONS = [re.compile(p, re.I) for p in (
    r"\bvice\b", r"\bnomin(?!al)", r"\bprimar(?:y|ies)\b|\bcaucus", r"\brun\b", r"\bremoved?\b", r"\bamend",
    r"\bnominal\b|\bcurrent-dollar\b", r"\bpopular vote\b", r"\bper capita\b", r"\bunemployment\b", r"\bcore\b")]
_NUMBER = re.compile(r"(?<![\w.$-])\d{1,3}(?:,\d{3})+(?![\d%])|(?<![\w.$-])\d{4,}(?![\d%])")


def _clean(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").translate(_INVISIBLE))
    return "".join(c for c in s if not unicodedata.combining(c))


def _stem(t: str) -> str:
    for suf in ("ment", "ings", "ing", "edly", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def tokens(text: str) -> list[str]:
    """Normalised content words: no dates, no bare numbers, no single letters (see the module docstring)."""
    s = _DATE.sub(" ", _clean(text).lower())
    for pat, rep in _PHRASES:
        s = pat.sub(rep, s)
    s = re.sub(r"(?<=\w)['’]s\b", "", s)
    out = [_stem(t) for t in re.findall(r"[a-z0-9]+", s) if t not in _STOP and len(t) > 1]
    return [t for t in out if not re.fullmatch(r"\d+(?:st|nd|rd|th)?", t)]


def _named_outcome(row: dict) -> str:
    """The YES outcome when it is a name ("Steven Cheung", "Gemini"); "" for strikes, dates, yes/no."""
    sub = (row.get("yes_sub_title") or "").strip()
    if not sub or _NOT_A_NAME.match(sub) or date_cap(sub) or row.get("strike_type") not in (None, "", "custom", "structured"):
        return ""
    return sub


def _deadline_ts(row: dict) -> Optional[int]:
    d = deadline_of(row)[0]
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp()) if d else None


def _strike(row: dict) -> Optional[float]:
    """The numeric strike (a range's midpoint), or None."""
    v = []
    for k in ("floor_strike", "cap_strike"):
        try:
            v.append(float(row[k]))
        except (KeyError, TypeError, ValueError):
            pass
    return sum(v) / len(v) if v else None


def _strikes_ok(a: Optional[float], b: Optional[float]) -> bool:
    """Comparable strikes: within 25%, or within 2 for whole numbers; a question without a strike compares with any."""
    if a is None or b is None:
        return True
    whole = float(a).is_integer() and float(b).is_integer() and max(abs(a), abs(b)) >= 10
    return abs(a - b) <= max(STRIKE_TOL * max(abs(a), abs(b)), 2.0 if whole else 0.0)


class TwinIndex:
    """The twin and cluster rules over one pull. ``rows``: every priced in-scope market (also those the filters drop:
    a D-54 or out-of-band twin gives the price away just the same)."""

    def __init__(self, rows: Sequence[dict]):
        self.rows = list(rows)
        self.at = {r["ticker"]: i for i, r in enumerate(self.rows)}
        self.price = {r["ticker"]: r.get("price") for r in self.rows}
        title, event, rules, self.name = [], [], [], []
        for r in self.rows:
            sub = (r.get("yes_sub_title") or "").strip()
            t = r.get("market_title") or r.get("title") or ""
            title.append(frozenset(tokens(t + " " + ("" if sub.lower() in ("yes", "no") else sub))))
            event.append(frozenset(tokens(r.get("event_title") or "")))
            rules.append(frozenset(tokens(r.get("rules_primary") or "")))
            self.name.append(frozenset(tokens(_named_outcome(r))) - {"party"})
        self.words = [a | b | c for a, b, c in zip(title, event, rules)]
        self.proper = [frozenset(tokens(" ".join(_CAPITAL.findall(_clean(r.get("market_title") or r.get("title") or "")))
                                        + " " + _named_outcome(r))) - _MONTHS for r in self.rows]
        self.event_proper = [frozenset(tokens(" ".join(_CAPITAL.findall(_clean(r.get("event_title") or ""))))) - _MONTHS
                             for r in self.rows]
        df = Counter(t for d in self.words for t in d)
        n = len(self.rows)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1e-9 for t, c in df.items()}
        self._col = {t: k for k, t in enumerate(sorted(df))}
        self._title, self._event = self._matrix(title), self._matrix(event)
        self._full = self._matrix([a | c for a, c in zip(title, rules)])
        self._both = self._matrix([a | b for a, b in zip(title, event)])
        self._when: dict = {}
        self._cond: dict = {}
        self._twins: dict = {}
        self._links: dict = {}
        numbers: dict = {}
        for i, r in enumerate(self.rows):
            for link in self._number_links(i):
                numbers.setdefault(link, set()).add(r["event_ticker"])
        self._rare_numbers = {v for v, ev in numbers.items() if 2 <= len(ev) <= RARE_NUMBER_EVENTS}

    def _matrix(self, docs):
        from scipy.sparse import csr_matrix
        data, cols, ptr = [], [], [0]
        for d in docs:
            norm = math.sqrt(sum(self.idf[t] ** 2 for t in d)) or 1.0
            for t in sorted(d):
                cols.append(self._col[t])
                data.append(self.idf[t] / norm)
            ptr.append(len(cols))
        return csr_matrix((np.array(data, dtype=float), np.array(cols, dtype=np.int64), np.array(ptr, dtype=np.int64)),
                          shape=(len(docs), max(len(self._col), 1)))

    @staticmethod
    def _numbers(row: dict) -> set:
        text = _DATE.sub(" ", " ".join(_clean(row.get(k) or "") for k in ("market_title", "yes_sub_title", "event_title")))
        out = {int(m.replace(",", "")) for m in _NUMBER.findall(text)}
        return {v for v in out if v >= 1000 and v % 1000 and v % 500 and not 1900 <= v <= 2100}

    def _number_links(self, i: int) -> set:
        r = self.rows[i]
        values = self._numbers(r)
        when = self._deadline(i) if values else None
        if when is None:
            return set()
        month = datetime.fromtimestamp(when, timezone.utc).strftime("%Y-%m")
        return {f"number:{v}@{month}/{(r.get('category') or '').lower()}" for v in values}

    def _deadline(self, i: int) -> Optional[int]:
        if i not in self._when:
            self._when[i] = _deadline_ts(self.rows[i])
        return self._when[i]

    def _near(self, i: int, j: int) -> bool:
        a, b = self._deadline(i), self._deadline(j)
        return a is not None and b is not None and abs(a - b) <= TWIN_DAYS * DAY

    def _conditions(self, i: int) -> tuple:
        if i not in self._cond:
            r = self.rows[i]
            text = " ".join(_clean(r.get(k) or "") for k in ("market_title", "title", "yes_sub_title", "event_title"))
            self._cond[i] = tuple(bool(p.search(text)) for p in _CONDITIONS)
        return self._cond[i]

    @staticmethod
    def _cos(left, right, i: int) -> np.ndarray:
        return np.asarray((left[i] @ right.T).todense()).ravel()

    def _conflict_ok(self, i: int, j: int, sim: float, proper: Sequence[frozenset]) -> bool:
        a, b = proper[i] - self.words[j], proper[j] - self.words[i]
        return not (a and b) and (not (a or b) or sim >= TWIN_SIM_NARROWER)

    def _entity_ok(self, i: int, j: int) -> bool:
        for a, b in ((i, j), (j, i)):
            if self.name[a]:
                if max(self.name[a], key=lambda t: (self.idf[t], t)) not in self.words[b]:
                    return False
        return True

    def twins(self, ticker: str) -> dict:
        """{ticker: similarity} of the twins in other events, most similar first."""
        if ticker in self._twins:
            return self._twins[ticker]
        i = self.at[ticker]
        sim = np.maximum.reduce([self._cos(self._full, self._full, i), self._cos(self._title, self._title, i),
                                 self._cos(self._both, self._both, i), self._cos(self._event, self._title, i),
                                 self._cos(self._title, self._event, i)])
        out = []
        for j in np.flatnonzero(sim >= TWIN_SIM - 1e-9):
            j = int(j)
            if self.rows[j]["event_ticker"] == self.rows[i]["event_ticker"]:
                continue
            a, b = _strike(self.rows[i]), _strike(self.rows[j])
            if _strikes_ok(a, b) and self._conditions(i) == self._conditions(j) and self._entity_ok(i, j) and \
                    self._conflict_ok(i, j, float(sim[j]), self.proper) and self._near(i, j):
                gap = abs(a - b) if a is not None and b is not None else 0.0
                out.append((-round(float(sim[j]), 3), gap, self.rows[j]["ticker"], self.rows[j]["event_ticker"]))
        kept, per_event = {}, Counter()
        for s, _, t, e in sorted(out):
            if len(kept) < MAX_TWINS and per_event[e] < TWINS_PER_EVENT:
                kept[t] = -s
                per_event[e] += 1
        self._twins[ticker] = kept
        return kept

    def twin_prices(self, ticker: str) -> dict:
        """{twin's ticker: its price at as_of}."""
        return {t: self.price.get(t) for t in sorted(self.twins(ticker))}

    def cluster_links(self, row: dict) -> list[str]:
        """What the question hangs on (see the module docstring), sorted."""
        t = row["ticker"]
        if t in self._links:
            return self._links[t]
        i = self.at[t]
        events = {row["event_ticker"]} | {self.rows[self.at[x]]["event_ticker"] for x in self.twins(t)}
        sim = self._cos(self._event, self._event, i)
        for j in np.flatnonzero(sim >= SITUATION_SIM - 1e-9):
            j = int(j)
            if self.rows[j]["event_ticker"] not in events and self._near(i, j) and \
                    self._conflict_ok(i, j, float(sim[j]), self.event_proper):
                events.add(self.rows[j]["event_ticker"])
        links = {f"event:{e}" for e in events}
        if self.name[i]:
            links.add("who:" + "-".join(sorted(self.name[i])))
        year = _us_president_race(row)
        if year:
            links.add(f"race:us-president-{year}")
        links |= self._number_links(i) & self._rare_numbers
        self._links[t] = sorted(links)
        return self._links[t]


_PARTY_PRES_SERIES = re.compile(r"^KX[RD]V?PRES")  # Kalshi's party presidential series (KXRPRESPRIMARY, KXDPRESDELCOUNT)
_PRES_WORD = re.compile(r"\bpresiden(?:tial|cy)\b", re.I)
_PARTY_RACE = re.compile(r"\b(?:democratic|republican|gop|green|libertarian)\b.{0,40}\b(?:nomin|primar|caucus)", re.I)
_OTHER_OFFICE = re.compile(r"\b(?:governor|gubernatorial|senat|house|mayor|congress|district|assembly|legislat|attorney|"
                           r"secretary|council|judge|court)|\b[A-Z]{2}-\d\d\b", re.I)
_FOREIGN = re.compile(r"\bpresident of\b|\b(?:philippin|ukrain|venezuel|peru|taiwan|korea|mexic|brazil|colombia|chile|"
                      r"argentin|franc|turk|ghana|moldov|israel|dominican|europe|ecb|russia|poland|portug|romania|kenya|"
                      r"nigeria|egypt|iran|gambia|ecuador|bolivia|costa rica|guatemala|honduras|senegal|ivory|benin)", re.I)
_DEADLINE_YEAR = re.compile(r"\b(?:before|by|until|through|end of)\s+(?:\w+\.?\s+(?:\d{1,2},?\s+)?)?(20\d\d)\b", re.I)


def _race_fallback(row: dict) -> Optional[str]:
    """D-87.3 (the whole 2028 race is one cluster): questions the wording rule misses. (a) a leap year used as the
    race's year (not a deadline: "before 2028" does not count) in the event or market TITLE, together with
    "presidential"/"presidency" or a party nomination/primary/caucus that names no other office, and no foreign
    marker ("Will a woman win the 2028 presidential election?", "2028 U.S. Presidential Election winner?", "2028: Who
    will win the Presidency, House, and Senate?", "Will a dark horse win the 2028 Republican nomination?"); (b) a
    party presidential series (``KX[RD]V?PRES...``) with the year in its event ticker ("How many pledged delegates
    will J.D. Vance win?", KXRPRESDELCOUNT-28VANCE). Foreign races and "out as President of ..." do not match."""
    title = " ".join(row.get(k) or "" for k in ("event_title", "market_title"))
    deadline = set(_DEADLINE_YEAR.findall(title))
    years = [y for y in re.findall(r"\b20\d\d\b", title) if int(y) % 4 == 0 and y not in deadline]
    foreign = _FOREIGN.search(title) or (_DEMONYM.search(title) and not _US_RACE.search(title))
    if years and not foreign and (_PRES_WORD.search(title)
                                  or (_PARTY_RACE.search(title) and not _OTHER_OFFICE.search(title))):
        return min(years)
    m = re.search(r"-(\d\d)", row.get("event_ticker") or "")
    if _PARTY_PRES_SERIES.match(row.get("series_ticker") or row.get("event_ticker") or "") and m \
            and int(m.group(1)) % 4 == 0:
        return f"20{m.group(1)}"
    return None


def _us_president_race(row: dict) -> Optional[str]:
    """The year of the US presidential race a question is about (nominations, primaries, tickets, the election), or
    None. Foreign races carry a demonym or country and no US party. ``_race_fallback`` catches what the wording rule
    misses (D-87.3)."""
    text = _clean(" ".join(row.get(k) or "" for k in ("event_title", "market_title", "rules_primary")))
    if not (_PRESIDENT.search(text) and _RACE_WORD.search(text)):
        return _race_fallback(row)
    if _DEMONYM.search(text) and not _US_RACE.search(text):
        return _race_fallback(row)
    if not _US_RACE.search(text):
        return _race_fallback(row)
    years = [y for y in re.findall(r"\b20\d\d\b", text) if int(y) % 4 == 0]
    return min(years) if years else _race_fallback(row)


def linked(a: Iterable[str], b: Iterable[str], own_a: str, own_b: str) -> bool:
    """Whether two questions belong together: one's own event is among the other's links, or they share any link that
    is not an event."""
    a, b = set(a), set(b)
    return (f"event:{own_a}" in b or f"event:{own_b}" in a
            or any(not x.startswith("event:") for x in a & b))


def assign_clusters(items: Sequence[dict]) -> list[str]:
    """A cluster id per item (dicts with ``event_ticker`` and ``cluster_links``, e.g. Targets, also of several banks):
    the connected components of ``linked``, each named after its first event ticker. Items without links hang on their
    event alone."""
    items = list(items)
    links = [set(x.get("cluster_links") or ()) | {f"event:{x['event_ticker']}"} for x in items]
    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(items)):
        for j in range(i):
            if linked(links[i], links[j], items[i]["event_ticker"], items[j]["event_ticker"]):
                parent[find(i)] = find(j)
    names: dict = {}
    for i, x in enumerate(items):
        r = find(i)
        names[r] = min(names.get(r, x["event_ticker"]), x["event_ticker"])
    return [f"cluster:{names[find(i)]}" for i in range(len(items))]
