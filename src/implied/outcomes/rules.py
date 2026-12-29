"""Fixed rules of the outcome dataset: splits, buckets, caps, topics, hashing. From docs/model/TRAINING_PLAN.md (sections 4 and 5)."""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Optional

VERSION = "outcome-v1"
DAY = 86400
NEVER = 2 ** 62                      # "not known": a time that no as_of reaches


class LeakError(RuntimeError):
    """A fact was not known at as_of. Never catch it and go on."""


def ts(day: str | date) -> int:
    d = date.fromisoformat(day) if isinstance(day, str) else day
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def day_of(t: int) -> date:
    return datetime.fromtimestamp(t, timezone.utc).date()


@dataclass(frozen=True)
class Split:
    name: str
    first: date                      # first as_of
    last: date                       # last deadline
    settled_before: int              # epoch seconds, exclusive

    @property
    def markets_per_event(self) -> int:
        return 2 if self.name == "train" else 1


SPLITS = (Split("train", date(2025, 9, 1), date(2026, 6, 30), ts("2026-07-08")),
          Split("tune", date(2026, 7, 8), date(2026, 8, 31), ts("2026-09-08")),
          Split("test", date(2026, 9, 8), date(2026, 11, 30), ts("2026-12-01")))
SPLIT = {s.name: s for s in SPLITS}
CUTOFF = ts("2026-12-01")            # D-49: nothing on or after this day is used

BUCKETS = ((1, 7), (8, 30), (31, 60))
BUCKET_NAMES = ("1-7", "8-30", "31-60")
BUCKET_WORDS = ("less than 8 days left", "8 to 30 days left", "31 to 60 days left")

TOPICS = ("politics", "elections", "economics", "world", "science", "companies", "markets", "weather", "other")
TOPIC_CAP = {"elections": 0.20, "markets": 0.15, "science": 0.15, "companies": 0.10, "weather": 0.05}
CLUSTER_CAP, CLUSTER_FREE = 0.02, 3
SAME_DAY_TOPICS = ("economics", "markets", "weather")   # same topic and same deadline day = one cluster
_TOPIC = {"politics": "politics", "elections": "elections", "economics": "economics", "world": "world", "geopolitics": "world",
          "science and technology": "science", "ai": "science", "companies": "companies", "business": "companies", "financials": "markets",
          "commodities": "markets", "crypto": "markets", "climate and weather": "weather"}


# Kalshi filed company numbers (bookings, deliveries, IPOs) under "Companies" until about June 2026 and under "Financials" later. The tags did not
# change, so they decide (amendment 2). Net worth moves with share prices and stays with the markets.
_COMPANY_TAGS = {"kpis", "ipos", "m&a", "headcount", "companies", "biotech", "ceos", "product launches"}


def topic_of(category: Optional[str], tags=()) -> str:
    t = _TOPIC.get((category or "").strip().lower(), "other")
    low = {str(x).lower() for x in tags or ()}
    if t in ("markets", "economics") and low & _COMPANY_TAGS and "net worth" not in low:
        return "companies"
    return t


# Kalshi files world affairs under "Politics": only two of its "World" events opened after 2025. This word list marks them for description only.
_ABROAD = re.compile(
    r"\b(?:iran|israel|gaza|hamas|hezbollah|leban|syria|iraq|yemen|houthi|hormuz|ukrain|russia|putin|zelensk|nato\b|chin(?:a|ese)\b|xi jinping|taiwan|korea|kim jong|japan|"
    r"india(?!na)|pakistan|venezuel|maduro|cuba|greenland|denmark|canad|carney|mexic|brazil|lula|france|french|macron|german|merz\b|uk\b|u\.k\.|britain|british|starmer|"
    r"european union|eu\b|ceasefire|embassy|un security|secretary-general|united nations|khamenei|netanyahu|erdo[gğ]an|turk(?:ey|ish)|saudi|qatar|egypt|sudan|afghan|"
    r"colombia|argentin|milei|poland|polish|hungar|orb[aá]n|ital(?:y|ian)|spain|spanish|netherlands|dutch|australia|albanese|philippin|thai|vietnam|nigeria|south africa|"
    r"serbia|romania|moldov|armenia|azerbaijan|panama|haiti|chile|peru|bolivia|pope\b|vatican)", re.I)


def about_world(topic: str, title: str) -> bool:
    """World affairs in a wide sense: the topic itself, or a politics question that names another country, its leader or a world body."""
    return topic == "world" or topic == "politics" and bool(_ABROAD.search(title))


def h(purpose: str, key: str) -> int:
    """The one source of "randomness": SHA-256, first 12 hex digits."""
    return int(hashlib.sha256(f"{VERSION}|{purpose}|{key}".encode("utf-8")).hexdigest()[:12], 16)


def bucket_of(days: int) -> Optional[int]:
    for i, (a, b) in enumerate(BUCKETS):
        if a <= days <= b:
            return i
    return None


def split_of(deadline: Optional[date]) -> Optional[Split]:
    if deadline is None:
        return None
    for s in SPLITS:
        if s.first < deadline <= s.last:
            return s
    return None


def planned_dates(event: str, deadline: date, opened: int, first: Optional[date] = None) -> dict[int, date]:
    """{bucket: date}: one planned forecast date per horizon bucket, by hash. Uses the opening and the stated deadline only, so it is
    fixed before anyone looks at when the market closed. ``opened``: epoch seconds; the first possible date is a full day later."""
    lo = day_of(opened + DAY + DAY - 1)          # first UTC midnight at least a day after opening
    if first is not None and first > lo:
        lo = first
    out = {}
    for i, (a, b) in enumerate(BUCKETS):
        start, end = max(lo, deadline - timedelta(days=b)), deadline - timedelta(days=a)
        n = (end - start).days + 1
        if n > 0:
            out[i] = start + timedelta(days=h(f"date{i}", event) % n)
    return out


def middle_half(n: int) -> range:
    """Positions of the middle half (rounded up) of n rungs in strike order."""
    k = (n + 1) // 2
    a = (n - k) // 2
    return range(a, a + k)


# The next two patterns are the ones of method/synthetic.py on branch method-v1-synthetic.
SETTLED_TALK = re.compile(r"\b(?:was|were|has been|have been|is now|already)\s+(?:resolved|settled|determined)\b|"
                          r"\bfinal (?:result|value) (?:was|is)\b", re.I)
RELATIVE_DATE = re.compile(r"\b(?:this|next|last) (?:week|month|quarter|year|season)\b|\b(?:today|tomorrow|tonight)\b", re.I)
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u200b-\u200f\u202a-\u202e\u2060\ufeff]+")


def clean(s: Optional[str]) -> str:
    """One line of text: no line breaks, control or invisible characters; Kalshi's broken dash becomes '-'."""
    return " ".join(_CONTROL.sub(" ", html.unescape(s or "").replace("\ufffd", "-")).split())
