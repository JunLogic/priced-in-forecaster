"""Stated deadline of a Kalshi market, from text that does not depend on how the market ended (D-52).

Sources, first hit wins:

1. ``title``: a calendar date or period in the market title;
2. ``rules``: the same in the rules (``rules_primary`` and ``rules_secondary``, stored joined);
3. ``ticker``: the date code of the event ticker (``-26DEC31``, ``-26DEC``, ``-26``);
4. ``election_year``: the year of a named election ("the 2026 ... election"), the end of that year.

**Data releases.** A figure "for <month, quarter or year>", and what someone "reports ... in <period>", is
published after the period ends. Where the title or the opening rules sentence words it so and the event ticker
carries a later day or month, that ticker date is the deadline (source ``ticker_release``). The stated period is
kept apart (:attr:`KalshiDeadline.period`). A bare "in <period>" (no "report" or "reports" before it in the same
sentence) is not read as a release.

``close_time`` is never read: Kalshi rewrites it when a market closes early. ``expected_expiration_time`` is not
read either: revisions of it could not be ruled out (``docs/build/KALSHI_ASOF_METADATA.md``).

The deadline is the last calendar day the wording covers: "before Jan 1, 2027" is 2026-12-31, "in November 2026"
is 2026-11-30, and "before the 2026 midterms" is 2026-11-02, the day before the US general election. The words in
front of a date match in any case.

Where the text names only a quarter or a year as a period ("in Q1 2027", "for 2027") and the event ticker carries
an earlier month or day, the ticker date is used: company quarters are often fiscal ones, and the earlier date is
the safe one for eligibility. The same holds for a month ("at the December 2026 meeting") when the ticker names a
day inside it.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from typing import Optional

__all__ = ["KalshiDeadline", "kalshi_deadline", "stated_deadline", "stated_period", "ticker_date"]

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if i}
_MONTHS.update({name[:3]: i for name, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MON = r"(?:January|February|March|April|May|June|July|August|September|October|November|December|" \
       r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
_MON_ANY = rf"(?:{_MON}|{_MON.upper()})"
_DAY = r"(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?"
_YEAR = r"20[2-9]\d"

# Words in front of a date that fix how it bounds the window. "before X" excludes X. They match in any case
# ("Before Jan 1, 2027", "Week of Sep 28"); month names do not ("may" is a verb).
_CONNECT = (r"on or before|no later than|prior to|before|by the end of|by end of|at the end of|the end of|end of|"
            r"by|on|through|throughout|until|between|and|to|from|after|since|during|in|for|of|as of|week of|"
            r"calendar year|year")
_LEAD = rf"(?:(?<![\w-])(?P<conn>(?i:{_CONNECT}))\s+(?:(?i:the)\s+)?)?"
# "before the 2026 midterms" names the US general election day, not the year 2026.
_MIDTERM_DAY = {"2026": (11, 3)}
_MIDTERMS = (rf"(?i:(?<![\w-])(?P<conn>prior to|before)\s+(?:the\s+)?"
             rf"(?P<year>2026)\s+(?:(?:U\.S\.|US|United States)\s+)?mid-?terms?(?:\s+elections?)?"
             rf"(?![\w-]|\s+primar))")
_PATTERNS = (
    ("midterms", re.compile(_MIDTERMS)),
    ("day", re.compile(rf"{_LEAD}(?<![\w/-])(?P<mon>{_MON_ANY})\.?\s+(?P<day>{_DAY})(?![\w/]|,\d{{3}})"
                       rf"(?:,?\s+(?P<year>{_YEAR})\b)?")),
    ("day", re.compile(rf"{_LEAD}(?<![\w/-])(?P<day>{_DAY})\s+(?P<mon>{_MON_ANY})\.?,?\s+(?P<year>{_YEAR})\b")),
    ("day", re.compile(rf"{_LEAD}(?<![\w/-])(?P<year>{_YEAR})-(?P<monn>\d\d)-(?P<day>\d\d)(?![\w-])")),
    ("day", re.compile(rf"{_LEAD}(?<![\w/-])(?P<monn>\d{{1,2}})/(?P<day>\d{{1,2}})/(?P<year>{_YEAR})(?![\w/])")),
    ("month", re.compile(rf"{_LEAD}(?<![\w/-])(?P<mon>{_MON_ANY})\.?,?\s+(?:of\s+)?(?P<year>{_YEAR})\b")),
    ("month", re.compile(rf"(?<![\w-])(?P<conn>(?i:on or before|before|by the end of|by end of|the end of|end of|by|"
                         rf"through|until|during|in|for))\s+(?:(?i:the)\s+)?(?P<mon>{_MON})(?![\w/])\.?"
                         rf"(?!\s*\d)(?!,\s*{_YEAR})")),
    ("quarter", re.compile(rf"{_LEAD}(?<![\w-])(?:Q(?P<q>[1-4])|(?P<qw>first|second|third|fourth)\s+quarter)"
                           rf"(?:\s+of)?(?:\s+(?:FY|fiscal(?:\s+year)?|calendar(?:\s+year)?))?[\s']*(?P<year>{_YEAR})\b",
                           re.I)),
    ("year", re.compile(rf"(?<![\w-])(?P<conn>on or before|no later than|prior to|before|by the end of|by end of|"
                        rf"at the end of|the end of|end of|by|through|throughout|until|during|in|for|calendar year|"
                        rf"year)\s+(?:the\s+)?(?P<year>{_YEAR})(?![\w/]|-\d|,\d{{3}}|\.\d)", re.I)),
)
_QUARTERS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_EXCLUSIVE = {"before", "prior to"}
_CUTOFF = {"on or before", "no later than", "prior to", "before", "by", "by the end of", "by end of", "through",
           "throughout", "until", "at the end of", "the end of", "end of"}
_START = {"after", "since"}
_STARTING = re.compile(r"\b(?:beginning|starting|commencing)\s*$", re.I)  # "the term beginning in 2027"
_EXAMPLE = re.compile(r"\bfor example\b|\bfor instance\b|\be\.g\.|\bexample:", re.I)
_SENTENCE = re.compile(r"\n+|(?<=[.!?])(?<!\bU\.S\.)(?<!\bvs\.)(?<!\bSt\.)\s+(?=[A-Z\"“(])")
_THE_PERIOD_OF = re.compile(r"\b(for|in)\s+the\s+(?:month|quarter|calendar\s+year|year|period)\s+of\s+", re.I)
_REPORTS = re.compile(r"\breports?\b", re.I)  # the verb; "as reported by" is not it
_ABBREVIATED_MONTH = re.compile(rf"\b({_MON})\.\s+(?=\d)")
_ELECTION = re.compile(rf"(?<![\w-])(?P<year>{_YEAR})(?![\w-])[^.?;]{{0,90}}?\b(?:elections?|primary|primaries|"
                       rf"referendum|caucus(?:es)?)\b", re.I)
_TICKER_DATE = re.compile(r"^(?P<yy>[2-4]\d)(?P<mon>JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(?P<day>\d\d)?")
_TICKER_YEAR = re.compile(r"^(?:20)?(?P<yy>2[5-9]|3\d|4\d)$")


@dataclass(frozen=True)
class KalshiDeadline:
    date: Optional[str]  # ISO date, the last day covered
    source: Optional[str]  # "title" | "rules" | "ticker" | "ticker_release" | "election_year"
    days: Optional[int]  # deadline date minus as-of date
    period: Optional[str] = None  # ISO end of the month, quarter or year the wording names, when it names one


@dataclass(frozen=True)
class _Mention:
    end: date  # last day covered, after "before" is applied
    precision: str  # "day" | "month" | "quarter" | "year"
    connector: str
    after_report: bool = False  # "report" or "reports" comes before it in the same sentence


def _month_end(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def ticker_date(event_ticker: str) -> tuple[Optional[date], Optional[str]]:
    """``(last day, precision)`` of the date code in an event ticker, or ``(None, None)``."""
    segments = (event_ticker or "").upper().split("-")[1:]
    for segment in segments:
        if m := _TICKER_DATE.match(segment):
            year, month = 2000 + int(m["yy"]), _MONTHS[m["mon"].lower()]
            if m["day"]:
                try:
                    return date(year, month, int(m["day"])), "day"
                except ValueError:
                    pass
            return _month_end(year, month), "month"
    if segments and (m := _TICKER_YEAR.match(segments[0])):
        return date(2000 + int(m["yy"]), 12, 31), "year"
    return None, None


def _resolve_year(month: int, day: Optional[int], opened: date, text: str, hint: Optional[date]) -> int:
    """Year of a year-less date: the same date written with a year in ``text``, else the one nearest the event
    ticker's date, else the first on or after the day the market opened."""
    names = "|".join(n for n, i in _MONTHS.items() if i == month)
    day_part = rf"\.?\s+0?{day}(?:st|nd|rd|th)?,?" if day else r"\.?,?"
    if found := re.search(rf"\b(?:{names}){day_part}\s+({_YEAR})\b", text, re.I):
        return int(found[1])

    def at(year: int) -> date:
        return date(year, month, min(day or 28, 28))

    if hint is not None:
        return min((hint.year - 1, hint.year, hint.year + 1), key=lambda y: abs((at(y) - hint).days))
    return opened.year if at(opened.year) >= opened - timedelta(days=31 if day is None else 1) else opened.year + 1


def _mentions(text: str, opened: date, year_text: str, hint: Optional[date]) -> list[_Mention]:
    """Dates and periods written in one sentence, longest pattern first so that no character is read twice."""
    taken: list[tuple[int, int]] = []
    out: list[_Mention] = []
    for precision, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            g = m.groupdict()
            lo = min(m.start(k) for k in ("mon", "monn", "day", "q", "qw", "year") if g.get(k) is not None)
            if any(lo < b and a < m.end() for a, b in taken):
                continue
            conn = " ".join((g.get("conn") or "").lower().split())
            try:
                if precision == "midterms":
                    precision, (month, day) = "day", _MIDTERM_DAY[g["year"]]
                elif precision == "quarter":
                    month, day = 3 * (int(g["q"]) if g.get("q") else _QUARTERS[g["qw"].lower()]), None
                elif precision == "year":
                    month, day = 12, None
                else:
                    month = int(g["monn"]) if g.get("monn") else _MONTHS[g["mon"].lower()]
                    day = int(re.match(r"\d+", g["day"])[0]) if g.get("day") else None
                year = int(g["year"]) if g.get("year") else _resolve_year(month, day, opened, year_text, hint)
                if conn in _EXCLUSIVE:
                    first = date(year, 1, 1) if precision == "year" else date(
                        year, month - 2 if precision == "quarter" else month, day or 1)
                    end = first - timedelta(days=1)
                elif day is None:
                    end = _month_end(year, month)
                else:
                    end = date(year, month, day)
                    if conn == "week of":
                        end += timedelta(days=6)
            except ValueError:
                continue
            taken.append((lo, m.end()))
            if conn not in _START and not _STARTING.search(text[:m.start()]):
                out.append(_Mention(end, precision, conn, bool(_REPORTS.search(text, 0, m.start()))))
    return out


def _choose(mentions: list[_Mention]) -> Optional[_Mention]:
    """An explicit cut-off day or month beats a plain date, which beats a quarter, which beats a year; within a
    tier the latest end wins (the end of "between A and B", the later side of a comparison)."""
    tiers = (lambda x: x.precision in ("day", "month") and x.connector in _CUTOFF,
             lambda x: x.precision in ("day", "month"),
             lambda x: x.precision == "quarter",
             lambda x: x.precision == "year")
    for keep in tiers:
        if found := [x for x in mentions if keep(x)]:
            return max(found, key=lambda x: x.end)
    return None


def _sentences(text: str) -> list[str]:
    text = _ABBREVIATED_MONTH.sub(r"\1 ", text)
    return [" ".join(s.split()) for s in _SENTENCE.split(text) if s.strip()]


def _from_title(title: str, rules: str, opened: date, hint: Optional[date]) -> Optional[_Mention]:
    return _choose(_mentions(_ABBREVIATED_MONTH.sub(r"\1 ", title), opened, rules, hint))


def _from_rules(rules: str, opened: date, hint: Optional[date]) -> Optional[_Mention]:
    """The opening condition ("If ..., then the market resolves to Yes") may state the date any way. Later
    sentences count only where they state a cut-off or an interval."""
    for i, sentence in enumerate(_sentences(rules)):
        if _EXAMPLE.search(sentence):
            continue
        mentions = _mentions(sentence, opened, rules, hint)
        if i:
            interval = re.search(r"\b(?:between|covers the period)\b", sentence, re.I)
            mentions = [x for x in mentions
                        if x.connector in _CUTOFF or (interval and x.precision in ("day", "month"))]
        if best := _choose(mentions):
            return best
    return None


def _released_after(found: _Mention, title: str, rules: str, opened: date, hint: Optional[date]) -> bool:
    """Is the period worded as a data release ("X for <period>", "<company> reports X in <period>") with a ticker
    date after the period's end?"""
    if found.precision not in ("month", "quarter", "year") or hint is None or hint <= found.end:
        return False
    opening = (_sentences(rules) or [""])[0]
    return any((x.connector == "for" or (x.connector == "in" and x.after_report))
               and x.precision == found.precision and x.end == found.end
               for text in (_ABBREVIATED_MONTH.sub(r"\1 ", title), opening)
               for x in _mentions(_THE_PERIOD_OF.sub(r"\1 ", text), opened, rules, hint))


@lru_cache(maxsize=200_000)
def _read(title: str, rules: str, event_ticker: str, open_time: Optional[int]) -> tuple[
        Optional[date], Optional[str], Optional[date]]:
    """``(deadline, source, stated period end)``."""
    coded, coded_precision = ticker_date(event_ticker)
    opened = datetime.fromtimestamp(open_time or 0, timezone.utc).date()
    hint = coded if coded_precision in ("day", "month") else None
    for source, mention in (("title", lambda: _from_title(title, rules, opened, hint)),
                            ("rules", lambda: _from_rules(rules, opened, hint))):
        if found := mention():
            period = found.end if found.precision in ("month", "quarter", "year") else None
            yields = found.precision in ("quarter", "year") or (
                found.precision == "month" and coded_precision == "day" and hint is not None
                and (hint.year, hint.month) == (found.end.year, found.end.month))
            if yields and found.connector not in _CUTOFF and hint is not None and hint < found.end:
                return hint, "ticker", period
            if _released_after(found, title, rules, opened, hint):
                return hint, "ticker_release", period
            return found.end, source, period
    if coded is not None:
        return coded, "ticker", None
    if years := [int(m["year"]) for m in _ELECTION.finditer(f"{title}. {rules}")]:
        return date(years[0], 12, 31), "election_year", None
    return None, None, None


def stated_deadline(title: str, rules: str, event_ticker: str, open_time: Optional[int]) -> tuple[
        Optional[date], Optional[str]]:
    """``(date, source)``. Nothing about how or when the market ended goes in."""
    return _read(title, rules, event_ticker, open_time)[:2]


def stated_period(title: str, rules: str, event_ticker: str, open_time: Optional[int]) -> Optional[date]:
    """Last day of the month, quarter or year the wording names, if the deadline came from such wording."""
    return _read(title, rules, event_ticker, open_time)[2]


def kalshi_deadline(title: str, rules: str, event_ticker: str, open_time: Optional[int], as_of: int) -> KalshiDeadline:
    stated, source, period = _read(title, rules, event_ticker, open_time)
    if stated is None:
        return KalshiDeadline(None, None, None)
    today = datetime.fromtimestamp(as_of, timezone.utc).date()
    return KalshiDeadline(stated.isoformat(), source, (stated - today).days, period and period.isoformat())
