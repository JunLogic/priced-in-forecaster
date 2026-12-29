"""Kalshi market structure: threshold ladders, date ladders, bucket and candidate partitions.

Kalshi states structure in fields that exist from listing: ``strike_type``, ``floor_strike``, ``cap_strike`` and the
event's ``mutually_exclusive`` flag. Titles alone miss most of it. This module reads those fields, the wording
(title, rules, yes sub-title) and the event and series tickers. It reads no settlement fact, no ``close_time``,
no price and nothing else learned after listing.

Two markets of one series are **the same question** when their wording agrees once numbers and dates are masked.
Inside one event the title, the first rules sentence or the yes sub-title (the part that is not a level or a date)
may agree; across events only the title or the rules sentence counts.

Same event:

* ``mutually_exclusive``: every pair is an answer key. All numeric strikes: a bucket partition, else a candidate
  partition. Two buckets that cover the range are complements (EQUIVALENT); every other pair is BOUND.
* otherwise, same question and
  - different level, same period: a threshold ladder (BOUND);
  - same level, different cut-off ("before ...", "by ..."): a date ladder (BOUND);
  - both differ: BOUND only where one implies the other.

Different events of one series: the same ladder rules, with a stricter test of "same period" (all dates and times
written must agree) and, for date ladders, observation windows that overlap.

Mutually exclusive and implication pairs count as BOUND (D-50).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from statistics import median
from typing import Optional, Sequence

from ..data.kalshi_deadlines import stated_deadline
from ..data.models import Market

__all__ = ["THRESHOLD_LADDER", "BUCKET_PARTITION", "CANDIDATE_PARTITION", "DATE_LADDER", "NONE", "CLASSES",
           "Rung", "EventStructure", "rung", "same_question", "differences", "ladder_pair", "pair_label",
           "classify_event", "listed_members", "ladder_siblings", "partition_cover", "complement_set"]

THRESHOLD_LADDER = "THRESHOLD_LADDER"
BUCKET_PARTITION = "BUCKET_PARTITION"
CANDIDATE_PARTITION = "CANDIDATE_PARTITION"
DATE_LADDER = "DATE_LADDER"
NONE = "NONE"
CLASSES = (THRESHOLD_LADDER, BUCKET_PARTITION, CANDIDATE_PARTITION, DATE_LADDER, NONE)

_ABOVE = ("greater", "greater_or_equal")
_BELOW = ("less", "less_or_equal")

# ------------------------------------------------------------------ wording
_MONTH = (r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
          r"jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)")
_TIME = r"\b\d{1,2}(?::\d\d)?\s*(?:am|pm|a\.m\.|p\.m\.)(?![a-z])(?:\s*(?:et|est|edt|ct|pt|utc)\b)?"
_DATE = (rf"\b{_MONTH}\b\.?(?:\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?![\d,.]*\d))?(?:,?\s*20\d\d\b)?"
         r"|\b20\d\d-\d\d-\d\d\b|\b\d{1,2}/\d{1,2}/20\d\d\b|\bq[1-4]\b(?:\s*20\d\d)?")
_WHEN = re.compile(rf"{_TIME}|{_DATE}|\b20[2-9]\d\b(?![,.]\d|\s*(?:or (?:more|above|below)|%))", re.I)
_CUTOFF = re.compile(
    rf"\b(?:before|by|on or before|no later than|prior to|until)\s+(?:the\s+)?(?:(?:end|start|beginning)\s+of\s+)?"
    rf"(?P<cut>(?:(?:at\s+)?{_TIME}\s*(?:on\s+)?)?(?:{_DATE}|20[2-9]\d\b|{_TIME}))", re.I)
# Conditions that hold if they happen at any time inside a window.
_ANY_TIME = re.compile(
    r"\bat any (?:time|point)\b|\bon any (?:business |trading |calendar )?day\b|\bbetween (?:market )?issuance and\b|"
    r"\bfrom (?:market )?issuance (?:through|to|until)\b", re.I)
_WINDOW_START = re.compile(
    rf"\b(?:from|between|within|during)\s+(?P<mon>{_MONTH})\b\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
    rf"(?:,?\s*(?P<year>20\d\d))?\s*(?:,\s*)?(?:through|to|and|until|[-–])", re.I)
_CONDITION_END = re.compile(r",?\s*(?:then\s+)?the\s+market\s+(?:will\s+)?resolves?\s+to\b", re.I)
# A number that names a thing rather than measures it is part of the question.
_NAMED_NUMBER = re.compile(
    r"\b(proposition|measure|question|district|weekend|week|phase|round|grade|category|level|number|no\.)"
    r"(\s+)(\d+)\b|(?<=[a-z])(-)(\d+)\b", re.I)
_NUMBER = re.compile(r"[+\-−]?\s*[$€£]?\s*[+\-−]?\s*(?:\d[\d,]*(?:\.\d+)?|\.\d+)\s*"
                     r"(?:%|(?:trillion|billion|million|thousand|bn|k|m|b)\b)?", re.I)
_OPERATOR = re.compile(
    r"\b(?:strictly\s+)?(?:greater than or equal to|less than or equal to|greater than|more than|less than|"
    r"fewer than|at least|at most|above|below|over|under|exactly|between)\b|"
    r"\bor\s+(?:more|higher|above|greater|fewer|less|lower|below)\b|[<>≤≥]=?", re.I)
_NOISE = re.compile(r"\(et\)|\bafter issuance and\b|\bfiscal(?: year)?\b|\|\|[^|]*\|\|", re.I)
_FILLER = frozenset("a an the to of or and than before by on in at".split())
_FIRST_SENTENCE = re.compile(r"(?<=[.!?])(?<!\bU\.S\.)(?<!\bSt\.)(?<!\bvs\.)(?<!\bInc\.)(?<!\bJr\.)\s+(?=[A-Z\"“])")

_UNIT_DAYS = {"day": 1, "week": 7, "month": 30.44, "year": 365.25}
_MAGNITUDE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9,
              "trillion": 1e12}
_VALUE = (r"[$€£]?\s*(?P<num>[+\-]?\d[\d,]*(?:\.\d+)?)\s*(?:%|(?P<mag>trillion|billion|million|thousand|bn|k|m|b)\b)?"
          r"(?:\s*(?P<unit>day|week|month|year)s?\b)?")
_TEXT_LEVEL = (
    (re.compile(rf"^(?:above|more than|over|greater than)\s+{_VALUE}", re.I), "above", True),
    (re.compile(rf"^at least\s+{_VALUE}", re.I), "above", False),
    (re.compile(rf"^(?:below|less than|under|fewer than)\s+{_VALUE}", re.I), "below", True),
    (re.compile(rf"^at most\s+{_VALUE}", re.I), "below", False),
    (re.compile(rf"^{_VALUE}[^\d]{{0,20}}?\bor (?:more|above|higher|greater)\b", re.I), "above", False),
    (re.compile(rf"^{_VALUE}[^\d]{{0,20}}?\bor (?:less|below|fewer|lower)\b", re.I), "below", False),
)


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("es") and word[:-2].endswith(("ch", "sh", "x", "ss")):
        return word[:-2]
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _mask(text: str) -> str:
    """The wording with every level, date and time replaced, so that rungs of one question read alike."""
    text = _NOISE.sub(" ", text.lower().replace("’", "'"))
    text = _NAMED_NUMBER.sub(lambda m: f"{m[1]}{m[2]}n{m[3]}x" if m[1] else f" n{m[5]}x", text)
    text = _WHEN.sub(" # ", text)
    text = re.sub(r"(?<!n)(?<![a-z])" + _NUMBER.pattern, " # ", text, flags=re.I)
    text = _OPERATOR.sub(" ", text)
    words = [_singular(w) for w in re.sub(r"[^\w#']+", " ", text).split()]
    return " ".join(w for i, w in enumerate(words) if not (w == "#" and i and words[i - 1] == "#"))


def _label_key(yes_sub: str) -> Optional[str]:
    """What the yes sub-title names besides a level or a date: empty for "Above 5", "Boston" for a city."""
    if not yes_sub.strip():
        return None
    timed = any(pattern.search(yes_sub.strip()) for pattern, _, _ in _TEXT_LEVEL)  # "at least 30 days", "... 2 years"
    return " ".join(w for w in _mask(yes_sub).split()
                    if w != "#" and w not in _FILLER and not (timed and w in _UNIT_DAYS))


def _first_sentence(rules: str) -> str:
    return _FIRST_SENTENCE.split(rules.strip().split("\n")[0], maxsplit=1)[0]


def _condition(rules: str) -> str:
    """The "If ..." condition that settles the market: the rules up to "then the market resolves to", else the
    first sentence."""
    paragraph = rules.strip().split("\n")[0]
    if m := _CONDITION_END.search(paragraph):
        return paragraph[:m.start()]
    return _first_sentence(rules)


def _written(text: str) -> str:
    return " ".join(text.lower().replace(",", " ").replace(".", " ").split())


def _plain(condition: str) -> str:
    """The condition without the phrases Kalshi adds or drops between listings; every number stays."""
    return " ".join(_NOISE.sub(" ", condition).split())


def _signature(*texts: str) -> frozenset:
    """Every date and time written in the texts."""
    return frozenset(_written(m[0]) for m in _WHEN.finditer(" | ".join(texts)))


def _window_start(condition: str, deadline: Optional[date]) -> Optional[date]:
    """The first day of an observation window the condition states ("from October 1, 2026 through ...")."""
    m = _WINDOW_START.search(condition)
    if m is None or deadline is None:
        return None
    month = ("jan feb mar apr may jun jul aug sep oct nov dec".split()).index(m["mon"].lower()[:3]) + 1
    try:
        start = date(int(m["year"] or deadline.year), month, int(m["day"]))
        return start.replace(year=start.year - 1) if not m["year"] and start > deadline else start
    except ValueError:
        return None


@dataclass(frozen=True)
class Rung:
    """One market's place in a structure, read from wording and strike terms only."""

    market_id: str
    event: str
    series_ticker: str
    exclusive: bool  # the event's mutually_exclusive flag
    strike_type: str  # as listed ("" when absent)
    direction: Optional[str]  # "above" | "below" | "between"
    level: Optional[float]  # the threshold of an "above" or "below" rung
    low: Optional[float]  # the range of a "between" rung
    high: Optional[float]
    strict: bool
    deadline: Optional[date]  # kalshi_deadlines, the last day covered
    cumulative: bool  # the condition has a cut-off or "at any time", so a longer window contains a shorter one
    cutoffs: frozenset  # the dates and times written as cut-offs
    start: Optional[date]  # first day of a stated observation window
    when: frozenset  # dates and times written in the title and the condition
    title_when: frozenset  # those in the title
    open_time: int
    title: str
    condition: str
    title_key: str
    rules_key: str
    label_key: Optional[str]

    @property
    def terms(self) -> Optional[tuple]:
        """The level as comparable terms, or None for a market without one."""
        if self.direction is None:
            return None
        return (self.direction, self.level, self.low, self.high, self.strict)

    @property
    def value(self):
        """The rung's value on a ladder: its level, else its deadline."""
        if self.direction == "between":
            return (self.low, self.high)
        return self.level if self.direction else self.deadline


def _number(x) -> Optional[float]:
    return None if x is None or x == "" else float(x)


def _strikes(strike_type: str, floor: Optional[float], cap: Optional[float], yes_sub: str, exclusive: bool):
    """``(direction, level, low, high, strict)``. An untyped market gets a level only from a sub-title that is
    one ("More than $1.4 trillion", "At least 2 years")."""
    if strike_type in _ABOVE + _BELOW:
        if exclusive and floor is not None and floor == cap:  # "exactly 3" inside an exclusive event
            return "between", None, floor, cap, False
        above = strike_type in _ABOVE
        level = (floor if floor is not None else cap) if above else (cap if cap is not None else floor)
        if level is not None:
            return "above" if above else "below", level, None, None, strike_type in ("greater", "less")
    elif strike_type == "between" and floor is not None and cap is not None:
        return "between", None, floor, cap, False
    elif not exclusive:
        for pattern, direction, strict in _TEXT_LEVEL:
            if m := pattern.search(yes_sub.strip()):
                unit = (m["unit"] or "").lower()
                value = float(m["num"].replace(",", "")) * _MAGNITUDE.get((m["mag"] or "").lower(), 1.0)
                return direction, value * _UNIT_DAYS.get(unit, 1), None, None, strict
    return None, None, None, None, False


@lru_cache(maxsize=200_000)
def _rung(market_id: str, title: str, rules: str, event: str, series_ticker: str, open_time: int, exclusive: bool,
          strike_type: str, floor: Optional[float], cap: Optional[float], yes_sub: str) -> Rung:
    direction, level, low, high, strict = _strikes(strike_type, floor, cap, yes_sub, exclusive)
    stem = title.split(" — ")[0] if yes_sub and title.endswith(yes_sub) else title
    condition = _condition(rules)
    deadline, _ = stated_deadline(title, rules, event, open_time)
    worded = condition or title
    start = _window_start(condition, deadline)
    return Rung(market_id, event, series_ticker, exclusive, strike_type, direction, level, low, high, strict,
                deadline, bool(_CUTOFF.search(worded) or _ANY_TIME.search(worded)),
                frozenset(_written(m["cut"]) for m in _CUTOFF.finditer(f"{title} | {condition}")), start,
                _signature(title, condition), _signature(title), open_time, " ".join(title.lower().split()),
                _written(condition), _mask(stem), _mask(condition), _label_key(yes_sub))


def rung(market: Market) -> Rung:
    raw = market.raw or {}
    return _rung(market.id, market.title, market.rules, raw.get("event_ticker") or market.series or "",
                 raw.get("series_ticker") or "", int(market.open_time or 0), bool(raw.get("mutually_exclusive")),
                 str(raw.get("strike_type") or ""), _number(raw.get("floor_strike")), _number(raw.get("cap_strike")),
                 str(raw.get("yes_sub_title") or ""))


# ------------------------------------------------------------------ pairs
def same_question(a: Rung, b: Rung) -> bool:
    """The same question up to level and date. Markets of different series never are."""
    if a.series_ticker != b.series_ticker:
        return False
    if (a.title_key and a.title_key == b.title_key) or (a.rules_key and a.rules_key == b.rules_key):
        return True
    return a.event == b.event and a.label_key is not None and a.label_key == b.label_key


def differences(a: Rung, b: Rung) -> tuple[bool, bool]:
    """``(level differs, date differs)``.

    Across events any written date or time, or the deadline, that differs counts. Inside one event, two levels
    differ in date only if the titles say so and the deadlines differ: rungs of one ladder sometimes name another
    day in the rules alone. At one level, a different deadline or a different cut-off (an hour ladder) counts.
    """
    level = a.terms is not None and b.terms is not None and a.terms != b.terms
    if a.event != b.event:
        return level, a.deadline != b.deadline or a.when != b.when
    if level:
        return level, a.deadline != b.deadline and a.title_when != b.title_when
    dated = a.deadline != b.deadline and a.when != b.when
    return level, dated or (a.cumulative and b.cumulative and a.cutoffs != b.cutoffs)


def _one_implies_other(a: Rung, b: Rung) -> bool:
    """Different level and different cut-off: nested only when the easier level has the later date."""
    if a.direction != b.direction or a.direction == "between" or a.deadline is None or b.deadline is None:
        return False
    easier, harder = (a, b) if (a.level < b.level) == (a.direction == "above") else (b, a)
    return easier.deadline >= harder.deadline


def _windows_overlap(a: Rung, b: Rung) -> bool:
    """Do the observation windows of two cut-offs overlap? The later one must have begun by the earlier deadline:
    on its stated first day, else, for another event, on the day its market opened."""
    first, later = sorted((a, b), key=lambda r: r.deadline)
    begins = later.start
    if begins is None:
        if a.event == b.event:
            return True
        begins = datetime.fromtimestamp(later.open_time, timezone.utc).date()
    return begins <= first.deadline


def ladder_pair(a: Rung, b: Rung) -> Optional[str]:
    """``"threshold"``, ``"date"`` or ``"grid"`` when the two are rungs of one ladder, else None. Pairs inside a
    mutually exclusive event are partition members, not ladder rungs."""
    if (a.event == b.event and a.exclusive) or not same_question(a, b):
        return None
    if a.event != b.event and (a.deadline is None or b.deadline is None):
        return None
    level, dated = differences(a, b)
    if level and not dated:
        return "threshold"
    nested = a.cumulative and b.cumulative and a.deadline is not None and b.deadline is not None
    if not (dated and nested and _windows_overlap(a, b)):
        return None
    if not level:
        # one level at two cut-offs; two different named outcomes under different rules are not rungs of one ladder
        named = a.label_key and b.label_key and a.label_key != b.label_key and a.rules_key != b.rules_key
        return "date" if a.terms == b.terms and not named else None
    return "grid" if _one_implies_other(a, b) else None


def pair_label(target: Rung, cand: Rung, *, covering_pair: bool = False) -> tuple[Optional[str], str]:
    """``(label, why)``: EQUIVALENT, BOUND or None. ``covering_pair`` says the two are the only listed members of an
    exclusive event and their strikes cover the range."""
    identical = (target.title == cand.title and target.terms == cand.terms and target.when == cand.when
                 and target.deadline == cand.deadline and target.series_ticker == cand.series_ticker)
    if target.event == cand.event:
        if identical and target.condition == cand.condition:
            return "EQUIVALENT", "same-title"
        if target.exclusive:
            if covering_pair:
                return "EQUIVALENT", "complement"
            buckets = target.direction is not None and cand.direction is not None
            return "BOUND", "bucket-partition" if buckets else "candidate-partition"
    elif identical and target.condition and _plain(target.condition) == _plain(cand.condition):
        return "EQUIVALENT", "same-question"
    if kind := ladder_pair(target, cand):
        return "BOUND", f"{kind}-ladder" + ("" if target.event == cand.event else ":cross-event")
    if target.title == cand.title and (target.event == cand.event or identical):
        return "BOUND", "same-title-other-condition"
    return None, "no-structure"


# ------------------------------------------------------------------ events
def partition_cover(rungs: Sequence[Rung]) -> bool:
    """Do the strikes of these exclusive buckets cover the whole range without a missing bucket?"""
    if len(rungs) < 2 or not all(r.exclusive and r.direction for r in rungs):
        return False
    inf = float("inf")
    spans = sorted(((-inf, r.level) if r.direction == "below" else
                    (r.level, inf) if r.direction == "above" else (r.low, r.high)) for r in rungs)
    if spans[0][0] != -inf or max(hi for _, hi in spans) != inf:
        return False
    widths = [hi - lo for lo, hi in spans if lo != -inf and hi != inf]
    step = median(widths) if widths else 0.0
    if widths and step == 0 and all(float(lo).is_integer() for lo, _ in spans[1:]):
        step = 1.0  # "exactly 2", "exactly 3"
    reach = spans[0][1]
    for lo, hi in spans[1:]:
        if lo - reach > step * 1.000001 + 1e-9:
            return False
        reach = max(reach, hi)
    return True


@dataclass(frozen=True)
class EventStructure:
    """The structure of the markets of one event that were given."""

    kind: str  # one of CLASSES
    rungs: dict  # market id -> Rung (rung value and direction)
    covered: bool  # a bucket partition whose strikes cover the range
    ladder_pairs: dict  # (id, id) -> "threshold" | "date" | "grid"


def classify_event(markets: Sequence[Market]) -> EventStructure:
    """Classify the markets of one event. Give only markets listed by the date in question."""
    rungs = {m.id: rung(m) for m in sorted(markets, key=lambda m: m.id)}
    values = list(rungs.values())
    if len({r.event for r in values}) > 1:
        raise ValueError("classify_event takes the markets of one event")
    pairs = {(a.market_id, b.market_id): kind for i, a in enumerate(values) for b in values[i + 1:]
             if (kind := ladder_pair(a, b))}
    covered = False
    if len(values) < 2:
        kind = NONE
    elif values[0].exclusive:
        buckets = all(r.strike_type and r.direction for r in values)
        kind = BUCKET_PARTITION if buckets else CANDIDATE_PARTITION
        covered = buckets and partition_cover(values)
    elif any(k in ("threshold", "grid") for k in pairs.values()):
        dates = sum(k == "date" for k in pairs.values())
        kind = DATE_LADDER if dates > sum(k == "threshold" for k in pairs.values()) else THRESHOLD_LADDER
    elif pairs:
        kind = DATE_LADDER
    else:
        kind = NONE
    return EventStructure(kind, rungs, covered, pairs)


def listed_members(world, event: str, t: int) -> list[str]:
    """Loaded markets of an event with a first price at or before ``t``."""
    return [m for m in world.index.by_series.get(event, []) if world.cache.first_ts(m) <= t]


def complement_set(world, target_id: str, as_of: int) -> frozenset:
    """The other buckets of the target's partition when, together, they fix its probability: they are listed by
    ``as_of`` and the strikes of all of them cover the range. EQUIVALENT as a set."""
    members = listed_members(world, world.markets[target_id].series, as_of)
    if target_id not in members or not partition_cover([rung(world.markets[m]) for m in members]):
        return frozenset()
    return frozenset(m for m in members if m != target_id)


def ladder_siblings(world, target_id: str, sibs: Sequence[str]) -> tuple[list[str], Optional[str]]:
    """Siblings on a ladder with the target, and the ladder's dimension (``"threshold"`` or ``"date"``)."""
    target = rung(world.markets[target_id])
    kinds = {s: k for s in sibs if (k := ladder_pair(target, rung(world.markets[s])))}
    if not kinds:
        return [], None
    return list(kinds), "date" if all(k == "date" for k in kinds.values()) else "threshold"


def label(world, target_id: str, cand_id: str, as_of: int) -> tuple[Optional[str], str]:
    """The structural answer-key label of a candidate for a target, as of ``as_of``."""
    target, cand = world.markets[target_id], world.markets[cand_id]
    a, b = rung(target), rung(cand)
    covering_pair = False
    if a.exclusive and a.event == b.event:
        members = listed_members(world, target.series, as_of)
        covering_pair = len(members) == 2 and complement_set(world, target_id, as_of) == frozenset({cand_id})
    return pair_label(a, b, covering_pair=covering_pair)
