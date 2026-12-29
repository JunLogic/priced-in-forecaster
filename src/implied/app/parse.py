"""Question -> :class:`ParsedQuestion`.

* :func:`parse_rules` is the no-LLM parser: dates ("by 15 Jan 2027", "before 2027", "by end of
  March", "through November 20"), thresholds ("above $150k", "dip to $27,500", "at least 4%"),
  negation ("not", "no", "won't"), "both A and B", "either A or B", "someone other than X and Y".
* :func:`parse_llm` asks the LLM for the same structure (JSON schema) and falls back to the rules
  on any error. Rule-derived dates and thresholds win over the LLM's when both exist: they are
  exact string reads, the LLM's are not.

Year-less dates resolve to the first such date on or after ``as_of``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from pydantic import BaseModel, Field

from .schemas import ParsedQuestion, Threshold

__all__ = ["parse_rules", "parse_llm", "parse_date_phrase", "content_tokens", "STOP"]

_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                        "september", "october", "november", "december"], start=1)}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_PREP = r"(by the end of|by end of|by|before|on or before|until|through|thru|on|at the end of|end of|in)"

STOP = set("""a an the will would be is are was were do does did there their it its of in on at to for by before
after with and or not no yes than that this these those any anyone someone somebody other others who what when
which how happen happens occur occurs get gets have has had become becomes between from as end q market""".split())

_DMY = re.compile(rf"\b{_PREP}\s+(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}\.?(?:,?\s+(\d{{4}}))?\b", re.I)
_MDY = re.compile(rf"\b{_PREP}\s+{_MON}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", re.I)
_MY = re.compile(rf"\b{_PREP}\s+(?:the\s+end\s+of\s+)?{_MON}(?:,?\s+(\d{{4}}))?\b(?!\s*\d)", re.I)
_Y = re.compile(rf"\b{_PREP}\s+(?:the\s+end\s+of\s+)?(\d{{4}})\b", re.I)
_ISO = re.compile(rf"\b{_PREP}\s+(\d{{4}})-(\d{{2}})-(\d{{2}})\b", re.I)

_NUMTXT = r"([$€£]?)\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(%|k\b|K\b|bn\b|b\b|B\b|m\b|M\b|t\b|T\b|trillion|billion|million|thousand|bps\b)?"
_THRESH = re.compile(
    r"\b(above|over|more than|greater than|at least|exceed(?:s)?|higher than|reach(?:es)?|hit(?:s)?(?:\s*\(high\))?|"
    r"top(?:s)?|below|under|less than|lower than|at most|dip(?:s)? to(?:\s*\(low\))?|fall(?:s)? (?:to|below)|"
    r"drop(?:s)? (?:to|below)|or more|or higher|or lower|or less)\s+" + _NUMTXT, re.I)
_TRAIL = re.compile(_NUMTXT + r"\s+(or more|or higher|or above|or lower|or less|or below)", re.I)
_BUCKET_BETWEEN = re.compile(r"\bbetween\s+" + _NUMTXT + r"\s+and\s+" + _NUMTXT, re.I)
_BUCKET_DASH = re.compile(r"(?<![\w.-])" + _NUMTXT + r"\s*[-–—]\s*" + _NUMTXT + r"(?![\w.-])", re.I)
_BUCKET_TAIL = re.compile(r"(?<![\w.(])" + _NUMTXT + r"\s*(\+(?![\w)])|or more\b|or fewer\b)", re.I)
_UP = {"above", "over", "more than", "greater than", "at least", "exceed", "exceeds", "higher than", "reach",
       "reaches", "hit", "hits", "top", "tops", "or more", "or higher", "or above", "+"}
_STRICT = {"above", "over", "more than", "greater than", "exceed", "exceeds", "higher than", "below", "under",
           "less than", "lower than"}
_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9, "t": 1e12,
         "trillion": 1e12}

_NEG = re.compile(r"^\s*(?:will\s+)?(?:there\s+)?(?:be\s+)?(?:no|not|never)\b|\b(?:won't|will not|wont|fail(?:s)? to|"
                  r"not be|not happen|does not|doesn't|NOT)\b", re.I)
_BOTH = re.compile(r"\bboth\s+(.+?)\s+and\s+(.+)$", re.I)
_EITHER = re.compile(r"\beither\s+(.+?)\s+or\s+(.+)$", re.I)
_OTHER = re.compile(r"\b(?:someone|anyone|somebody|anybody|a candidate|a person|any(?:one)? (?:else|other))\s+"
                    r"(?:other than|besides|except|apart from|but)\s+(.+?)\s+(win|be|become|take|finish|get)\b(.*)$", re.I)
_NEITHER = re.compile(r"\bneither\s+(.+?)\s+nor\s+(.+?)\s+(win|wins|be|becomes|become)\b(.*)$", re.I)


def _month(tok: str) -> int:
    return _MONTHS[tok.lower().rstrip(".")[:4] if tok.lower().startswith("sept") else tok.lower()[:3]]


def _eom(y: int, m: int) -> date:
    return (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))


def _next_year_for(m: int, d: int, ref: date) -> int:
    y = ref.year
    try:
        if date(y, m, min(d, 28)) < ref:
            y += 1
    except ValueError:
        pass
    return y


def parse_date_phrase(text: str, as_of: date) -> tuple[Optional[date], Optional[str], Optional[tuple[int, int]]]:
    """Find a deadline. Returns (date, preposition, (start, end) span)."""
    for rx, kind in ((_ISO, "iso"), (_DMY, "dmy"), (_MDY, "mdy"), (_MY, "my"), (_Y, "y")):
        for m in rx.finditer(text):
            prep = m.group(1).lower()
            try:
                if kind == "iso":
                    d = date(int(m.group(2)), int(m.group(3)), int(m.group(4)))
                elif kind == "dmy":
                    day, mon = int(m.group(2)), _month(m.group(3))
                    y = int(m.group(4)) if m.group(4) else _next_year_for(mon, day, as_of)
                    d = date(y, mon, day)
                elif kind == "mdy":
                    mon, day = _month(m.group(2)), int(m.group(3))
                    if day > 31:
                        continue
                    y = int(m.group(4)) if m.group(4) else _next_year_for(mon, day, as_of)
                    d = date(y, mon, day)
                elif kind == "my":
                    mon = _month(m.group(2))
                    y = int(m.group(3)) if m.group(3) else as_of.year + (
                        (_eom(as_of.year, mon) < as_of) if prep == "in" else (_next_year_for(mon, 28, as_of) > as_of.year)
                    )
                    d = date(y, mon, 1) - timedelta(days=1) if prep == "before" else _eom(y, mon)
                else:
                    y = int(m.group(2))
                    if not 1990 < y < 2100:
                        continue
                    d = date(y - 1, 12, 31) if prep == "before" else date(y, 12, 31)
            except (ValueError, KeyError):
                continue
            if prep == "before" and kind in ("iso", "dmy", "mdy"):
                d = d - timedelta(days=1)
            return d, prep, m.span()
    return None, None, None


def _num(cur: str, raw: str, suf: Optional[str]) -> tuple[float, str]:
    v = float(raw.replace(",", ""))
    s = (suf or "").lower()
    v *= _MULT.get(s, 1.0)
    unit = "%" if s == "%" else "bps" if s == "bps" else (cur or "")
    return v, unit


@dataclass(frozen=True)
class Bucket:
    low: float
    high: float
    unit: str
    scope: str


def parse_bucket(text: str) -> tuple[Optional[Bucket], Optional[tuple[int, int]]]:
    """Read disjoint outcome buckets, retaining the subject and its entire time period."""
    match = _BUCKET_BETWEEN.search(text) or _BUCKET_DASH.search(text)
    if match:
        cur1, val1, suf1, cur2, val2, suf2 = match.groups()
        low, unit1 = _num(cur1 or cur2, val1, suf1 or suf2)
        high, unit2 = _num(cur2 or cur1, val2, suf2 or suf1)
        if unit1 != unit2 or low > high:
            return None, None
        unit = unit1
    else:
        match = _BUCKET_TAIL.search(text)
        if not match or _THRESH.search(text):
            return None, None
        value, unit = _num(*match.groups()[:3])
        low, high = (float("-inf"), value) if match[4].lower() == "or fewer" else (value, float("inf"))
    subject = _clean_event(text, [match.span()])
    scope = " ".join(re.findall(r"\w+", subject.casefold().replace("’", "'")))
    return Bucket(low, high, unit, scope), match.span()


def numeric_literals(text: str) -> tuple:
    """Quantities that must agree before the lexical exact-match path may copy."""
    return tuple(_num(*m.groups()) for m in re.finditer(_NUMTXT, text, re.I))


_RELATIVE_TIME = re.compile(r"\b(\d+|one|two|three|four|five|six|seven)\s+(minute|hour|day|week|month)s?"
                            r"\s+(after|before|following)\s+([^?]+)", re.I)
_TIME_NUMBERS = dict(zip("one two three four five six seven".split(), "1234567"))


def threshold_period(text: str, as_of: date) -> tuple:
    end, prep, span = parse_date_phrase(text, as_of)
    if prep == "in" and _MY.fullmatch(text[slice(*span)]):
        return "month", end
    relative = _RELATIVE_TIME.search(text)
    if relative:
        n, unit, direction, anchor = relative[1].lower(), relative[2].lower(), relative[3].lower(), relative[4]
        return "relative", _TIME_NUMBERS.get(n, n), unit, "after" if direction == "following" else direction, tuple(
            content_tokens(anchor)
        )
    return "date", end


def _threshold(text: str) -> tuple[Optional[Threshold], Optional[tuple[int, int]]]:
    m = _THRESH.search(text)
    if m:
        word = re.sub(r"\s*\((high|low)\)", "", m.group(1).lower()).strip()
        v, unit = _num(m.group(2), m.group(3), m.group(4))
        up = word in _UP
        comp = (">" if up else "<") + ("" if word in _STRICT else "=")
        return Threshold(value=v, unit=unit, comparator=comp), m.span()
    m = _TRAIL.search(text)
    if m:
        v, unit = _num(m.group(1), m.group(2), m.group(3))
        up = m.group(4).lower() in ("or more", "or higher", "or above", "+")
        return Threshold(value=v, unit=unit, comparator=">=" if up else "<="), m.span()
    return None, None


_TOKEN = re.compile(r"[a-z0-9][a-z0-9'’\-\.]*", re.I)


def content_tokens(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
        t = t.strip(".'’-").replace("’", "'")
        if t.endswith("'s"):
            t = t[:-2]
        if len(t) > 1 and t not in STOP and t not in _MONTHS and not re.fullmatch(r"\d{4}", t):
            out.append(t)
    return out


def _entities(text: str) -> list[str]:
    ents = re.findall(r"\b([A-Z][\w\-'’\.]*(?:\s+(?:x\s+)?[A-Z][\w\-'’\.]*)*)", text)
    bad = {"Will", "Is", "Does", "Do", "Can", "Who", "What", "When", "Which", "Both", "Either", "No", "Not", "NOT",
           "There", "The", "A", "An"}
    out = []
    for e in ents:
        words = [w for w in e.split() if w not in bad and w.lower() not in _MONTHS]
        if words:
            s = " ".join(words)
            if s not in out:
                out.append(s)
    return out


def _clean_event(text: str, spans: list) -> str:
    s = text
    for a, b in sorted([sp for sp in spans if sp], reverse=True):
        s = s[:a] + " " + s[b:]
    s = re.sub(r"\?+", "", s)
    s = re.sub(r"^\s*(will|is|does|do|can|would|has|have)\s+", "", s, flags=re.I)
    s = re.sub(r"^\s*there\s+be\s+(an?\s+)?", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip(" ,.")
    return s


def _split_names(s: str) -> list[str]:
    parts = re.split(r"\s*(?:,|\band\b|\bor\b|&|/)\s*", s.strip())
    return [p.strip(" .") for p in parts if p.strip(" .")]


def parse_rules(question: str, as_of: date) -> ParsedQuestion:
    q = " ".join(question.strip().split())
    amb: list[str] = []
    # ---- compound: both A and B / either A or B (a trailing deadline applies to both parts)
    for rx, kind in ((_BOTH, "and"), (_EITHER, "or")):
        m = rx.search(q)
        if m:
            a, b = m.group(1), m.group(2)
            d_b, _, span_b = parse_date_phrase(b, as_of)
            pa = parse_rules(a if parse_date_phrase(a, as_of)[0] or not d_b else f"{a} {b[span_b[0]:span_b[1]]}", as_of)
            pb = parse_rules(b, as_of)
            if pa.deadline is None and d_b is not None:
                pa.deadline = d_b
                if pa.kind in ("exact", "unknown"):
                    pa.kind = "by_deadline"
            return ParsedQuestion(raw=question, kind=kind, event_text=f"{pa.event_text} {kind} {pb.event_text}",
                                  entities=pa.entities + [e for e in pb.entities if e not in pa.entities],
                                  deadline=d_b or pa.deadline, parts=[pa, pb], parser="rules")
    # ---- one-of: someone other than X and Y win ...
    m = _OTHER.search(q) or _NEITHER.search(q)
    if m:
        if m.re is _NEITHER:
            excl, verb, rest = [m.group(1).strip(), m.group(2).strip()], m.group(3), m.group(4)
        else:
            excl, verb, rest = _split_names(m.group(1)), m.group(2), m.group(3)
        d, _, span = parse_date_phrase(rest, as_of)
        ev = _clean_event(f"{verb} {rest}", [span] if span else [])
        return ParsedQuestion(raw=question, kind="one_of", event_text=ev, entities=excl + _entities(rest),
                              excluded=excl, deadline=d, parser="rules")
    # ---- negation -> complement of the positive question
    neg = _NEG.search(q)
    if neg:
        pos = q[:neg.start()] + " " + q[neg.end():]
        pos = re.sub(r"\s+", " ", pos).strip()
        pos = re.sub(r"^(there\s+)?(be\s+)?", "", pos, flags=re.I) if neg.start() == 0 else pos
        if not re.match(r"^(will|is|does|do|can)\b", pos, re.I):
            pos = "Will " + pos
        inner = parse_rules(pos, as_of)
        if inner.kind not in ("complement",):
            return ParsedQuestion(raw=question, kind="complement", event_text=inner.event_text, entities=inner.entities,
                                  deadline=inner.deadline, threshold=inner.threshold, parts=[inner], negated=True,
                                  ambiguities=inner.ambiguities, parser="rules")
    # ---- simple: threshold and/or deadline
    d, prep, dspan = parse_date_phrase(q, as_of)
    bucket, bspan = parse_bucket(q)
    th, tspan = _threshold(q) if bucket is None else (None, None)
    if bucket:
        kind = "bucket"
    elif th is not None:
        kind = "threshold"
        if d is None:
            amb.append("no date given for the threshold; using the nearest priced date")
    elif d is not None:
        kind = "at_date" if prep in ("on",) else "by_deadline"
        if prep == "in":
            amb.append(f"'in ...' read as 'by {d.isoformat()}' (end of the period)")
    else:
        kind = "exact"
    date_phrase = q[slice(*dspan)] if dspan else ""
    if prep == "by" and _MY.fullmatch(date_phrase):
        amb.append(f"Interpreted '{date_phrase}' as a deadline of {d.isoformat()}. "
                   "Give a day and year to specify a different deadline.")
    if d is not None and d < as_of:
        amb.append(f"deadline {d.isoformat()} is before the as-of date")
    ev = _clean_event(q, [dspan, tspan, bspan])
    return ParsedQuestion(raw=question, kind=kind, event_text=ev, entities=_entities(q), deadline=d, threshold=th,
                          ambiguities=amb, parser="rules")


# ------------------------------------------------------------------ LLM parse
class _LLMThreshold(BaseModel):
    value: float
    unit: str = ""
    comparator: str = ">="


class _LLMPart(BaseModel):
    text: str = Field(description="the sub-question in plain words")
    deadline: Optional[str] = Field(None, description="YYYY-MM-DD or null")


class LLMParse(BaseModel):
    kind: str = Field(description="by_deadline|at_date|threshold|exact|complement|one_of|and|or|unknown")
    event_text: str = Field(description="the event with dates and numbers removed")
    entities: list[str] = Field(default_factory=list)
    deadline: Optional[str] = Field(None, description="YYYY-MM-DD or null")
    threshold: Optional[_LLMThreshold] = None
    excluded: list[str] = Field(default_factory=list, description="for one_of: the named candidates excluded")
    parts: list[_LLMPart] = Field(default_factory=list, description="for and/or: the two sub-questions")


PARSE_SYSTEM = """You parse forecasting questions for a prediction-market calculator. Return JSON only.
kind: by_deadline ("by/before a date"), at_date ("on a date"), threshold (a number like price above/below X),
exact (a yes/no event with no date or number), complement (the question asks for something NOT to happen),
one_of ("someone other than X and Y wins"), and ("both A and B"), or ("either A or B"), unknown.
event_text: the event in a few words, without dates or numbers. Dates as YYYY-MM-DD; a date without a year is
the next such date after TODAY. Keep every field short."""


def _iso(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def parse_llm(question: str, as_of: date, llm) -> ParsedQuestion:
    """LLM parse merged with the rule parse; any LLM failure returns the rule parse."""
    rules = parse_rules(question, as_of)
    try:
        out = llm.chat_json("parse", PARSE_SYSTEM, f"TODAY: {as_of.isoformat()}\nQUESTION: {question}", LLMParse)
    except Exception:
        return rules
    kinds = {"by_deadline", "at_date", "threshold", "exact", "complement", "one_of", "and", "or", "unknown"}
    kind = out.kind if out.kind in kinds else rules.kind
    if rules.kind in ("threshold", "by_deadline", "at_date", "bucket"):
        kind = rules.kind  # exact string reads beat the model's reading
    # structure the rules found exactly (compound / one-of / negation) is kept; the LLM fills gaps
    if rules.kind in ("and", "or", "one_of", "complement"):
        kind = rules.kind
    elif kind in ("and", "or", "one_of", "complement") and not out.parts and not out.excluded and kind != "complement":
        kind = rules.kind
    p = rules.model_copy(deep=True)
    p.kind = kind
    p.parser = "llm"
    if out.event_text and not rules.event_text:
        p.event_text = out.event_text  # rules' event text is kept when present: it feeds the lexical checks
    p.entities = list(dict.fromkeys(rules.entities + [e for e in out.entities if isinstance(e, str)]))[:12]
    if p.deadline is None:
        p.deadline = _iso(out.deadline)
    if kind != "bucket" and p.threshold is None and out.threshold is not None and out.threshold.comparator in (">=", ">", "<=", "<"):
        p.threshold = Threshold(value=out.threshold.value, unit=out.threshold.unit, comparator=out.threshold.comparator)
    if kind == "threshold" and p.threshold is None:
        p.kind = rules.kind
    if kind == "one_of" and not p.excluded:
        p.excluded = [e for e in out.excluded if isinstance(e, str)]
    if kind == "complement" and not p.parts:
        p.parts = [rules.model_copy(update={"kind": rules.kind if rules.kind != "complement" else "exact"})]
        p.negated = True
    return p
