"""Build masked signal context from contract text and as-of price reads."""

from __future__ import annotations

import calendar
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import cache
from typing import Literal

from implied.forecaster.world import DAY, View
from implied.priors.conditional_base_rate import market_type

SAME_Q_OTHER_DEADLINE = "SAME_Q_OTHER_DEADLINE"
SAME_DEADLINE_OTHER_LEVEL = "SAME_DEADLINE_OTHER_LEVEL"
OTHER_LEVEL_OTHER_DEADLINE = "OTHER_LEVEL_OTHER_DEADLINE"
SIBLING = "SIBLING"
SAME_FAMILY_OTHER_SUBJECT = "SAME_FAMILY_OTHER_SUBJECT"
OTHER = "OTHER"

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if i}
_MONTHS.update({name[:3]: i for name, i in _MONTHS.copy().items()})
_MONTHS["sept"] = 9
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_NAMED_DATE = rf"(?:{_MONTH})\.?(?:\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?!\d))?(?:,?\s+20\d{{2}}\b)?"
_CALENDAR_DATE = rf"(?:20\d{{2}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}(?:/20\d{{2}})?|{_NAMED_DATE})"
_CONNECTOR = (r"on or before|no later than|prior to|before|by|on|through|throughout|until|"
              r"in|during|around|scheduled for|held for|as of")
_ENDING = r"(?:(?:the )?(?:end|last (?:calendar |trading )?day|final (?:calendar |trading )?day) of)"
_TITLE_DATE = re.compile(
    rf"(?<!\w)(?:(?P<connector>{_CONNECTOR})\s+(?:(?:at\s+)?{_ENDING}\s+)?|"
    rf"(?:at\s+)?{_ENDING}\s+)(?P<value>{_CALENDAR_DATE}|20\d{{2}})\b", re.I)
_ANY_DATE = re.compile(rf"(?<![\w/]){_CALENDAR_DATE}\b", re.I)
_PERIOD_END = re.compile(r"\b(?:between|from)\b", re.I)
_ELECTION_SCHEDULE = re.compile(r"\b(?:scheduled|expected|will be held|second round|runoff)\b", re.I)
_ELECTION_TITLE = re.compile(r"\b(?:election|governor race|senate race)\b", re.I)
_ELECTION_FALLBACK = re.compile(r"\b(?:if|unless)\b.{0,120}\b(?:not|isn't|aren't)\b", re.I)
_CONTRACT = re.compile(
    r"\b(?:resolv\w+|qualif\w+|wins?|sworn in|remain open|expires?|deadline|checked)\b", re.I)
_RELATIVE = re.compile(r"^[a-z]+$", re.I)
_ABBREVIATION = re.compile(r"(?:\b(?:[A-Z]\.)+[A-Z]|\b(?:Mr|Mrs|Ms|Dr|St|vs|e\.g|i\.e))$", re.I)
_THRESHOLD_SENTENCE = re.compile(
    r"[$€£]\s*\d|\d\s*%|\b(?:above|below|threshold|at least|at most|less than|more than|"
    r"equal to|fewer than|no more than|no less than|or higher|or lower)\b", re.I)
_NO_IF = re.compile(r'\bresolves? to [“"\']?no[”"\']? if\b', re.I)

_LEVEL = r"(?P<level>[$€£]?\s*(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+)\s*(?:%|[kmbt]\b|bn\b|bps\b)?)"
_COMPARATOR = (r"hit\s*\(high\)|hit\s*\(low\)|hit|reach|touch|dip to|fall to|drop to|"
               r"above|exceed(?:s)?|over|at least|greater than|more than|"
               r"below|under|at most|less than|fewer than|<=|>=|≤|≥")
_FORWARD_LEVEL = re.compile(rf"(?<!\w)(?P<op>{_COMPARATOR})\s*{_LEVEL}(?![\w.]|,\d)", re.I)
_REVERSE_LEVEL = re.compile(
    rf"(?<![\w.]){_LEVEL}(?![\w.]|,\d)\s+or\s+(?P<op>higher|greater|above|lower|below|less)\b", re.I)
_BUCKET = re.compile(
    r"\bbetween\s+[$€£]?\s*\d|\d\s*[-–]\s*[$€£]?\s*\d|\bwill (?:there be )?exactly\s+\d", re.I)
_DIRECTIONS = {
    "hit (low)": "hit-low", "dip to": "hit-low", "fall to": "hit-low", "drop to": "hit-low",
    "hit (high)": "hit-high", "hit": "hit-high", "reach": "hit-high", "touch": "hit-high",
    **dict.fromkeys(("below", "under", "at most", "less than", "fewer than", "<=", "≤", "lower", "less"), "below"),
}
_SCALE = {"k": 1e3, "m": 1e6, "b": 1e9, "bn": 1e9, "t": 1e12}
_FAMILY_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"^(?P<subject>.+?) fdv (?:above|below) <level> one day after launch$",
    r"^(?P<subject>.+?) launch (?:a|its|their) token$",
    r"^russia capture (?:all of )?(?P<subject>.+)$",
    r"^(?P<subject>.+?) be the largest company in the world by market cap$",
    r"^(?P<subject>.+?) have the best ai model$",
    r"^(?P<subject>.+?) leave the trump administration$",
    r"^trump agree to (?P<subject>.+)$",
    r"^trump and putin (?P<subject>meet next in .+|not meet)$",
    r"^the next diplomatic us iran meeting be in (?P<subject>.+)$",
    r"^(?P<subject>.+?) win the (?:20\d{2} )?.*\b(?:presidential|governor) election(?: in 20\d{2})?$",
))
_CRYPTO_SERIES = re.compile(r"^what-price-will-(?P<subject>.+?)-hit(?:-in-|-before-|-by-)", re.I)
_SERIES_DATES = re.compile(
    rf"(?:(?:-end-of|-by|-on|-in|-before|^)-(?:{_MONTH}|20\d{{2}})(?:-\d{{1,2}})?(?:-20\d{{2}})?)(?=-|$)"
    r"|-(?:20\d{2}|\d{3,})$",
    re.I,
)
_EXCLUSIVE = re.compile(
    r"\bresolv\w+ (?:according|based) (?:to|on) (?:the )?(?:listed )?(?:candidate|winner|location|"
    r"numerical rank|number of seats|exact amount|party that wins|margin of victory|name ranked|title of the film|asset)\b|"
    r"\bresolv\w+ (?:to|according to) (?:the )?(?:next individual|largest company|"
    r"company (?:which|that)|individual who officially holds|first listed individual|political party whose)\b|"
    r"\bresolv\w+ based on the first official announcement\b|"
    r"\bresolv\w+ based on .{0,65}\b(?:market capitalization|total number of earthquakes|number of times)\b|"
    r"\bresolv\w+ according to (?:the )?(?:number of times|total number of earthquakes)\b|"
    r"\bfederal open market committee\b.{0,110}\bresolv\w+ to the (?:change|difference)\b",
    re.I | re.S,
)
_OTHER_OPTION = re.compile(
    r"\b(?:will\s+)?(?:anyone else|any other|another (?:country|company|person|candidate)|other(?: candidate| party| company)?)\b",
    re.I,
)
_NO_EVENT = re.compile(r"\b(?:not meet|no (?:qualifying |listed )?meeting|no qualifying .*?meeting|no one|no listed leader)\b", re.I)
_BINARY_RULES = re.compile(
    r"\b(?:candidates|parties) other than .{0,120}(?:will be considered|will not|will resolve|count as)", re.I)


@dataclass(frozen=True)
class Contract:
    """Allowlisted metadata for an already-listed market."""

    market_id: str
    title: str
    rules: str = ""
    series: str | None = None
    open_time: int | None = None
    close_time: int | None = None


@dataclass(frozen=True)
class Deadline:
    date: str | None
    source: Literal["title", "rules", "close_time"] | None
    days: int | None
    differs_from_close_time: bool


@dataclass(frozen=True)
class MarketContext:
    market_id: str
    title: str
    deadline: Deadline
    rules_summary: str
    rules_truncated: bool
    market_type: str


@dataclass(frozen=True)
class MarketShape:
    underlying_key: str
    threshold: float | None
    direction: Literal["above", "below", "hit-high", "hit-low"] | None
    unit: str
    question: str
    family: str | None
    subject: str | None
    series_template: str


@dataclass(frozen=True)
class PriceHistory:
    as_of: float | None
    minus_7d: float | None
    minus_30d: float | None


@dataclass(frozen=True)
class ClueContext(MarketContext):
    strength: float
    relation: str
    underlying_key: str
    threshold: float | None
    direction: Literal["above", "below", "hit-high", "hit-low"] | None
    threshold_unit: str
    history: PriceHistory
    liquidity: float | None = None


@dataclass(frozen=True)
class ContextV4:
    as_of: str
    target: MarketContext
    clues: tuple[ClueContext, ...]


def _utc_date(timestamp: int) -> date:
    return datetime.fromtimestamp(timestamp, timezone.utc).date()


@cache
def sentences(text: str) -> tuple[str, ...]:
    """Separate sentences while preserving decimals, URLs and common abbreviations."""
    pieces = re.split(r'(?:\r?\n\s*){2,}|(?<=[.!?])(?=\s)|(?<=[.!?][”"])\s+', text.strip())
    joined = []
    for piece in pieces:
        if not piece.strip():
            continue
        if joined and _ABBREVIATION.search(joined[-1].rstrip(".")):
            joined[-1] += " " + piece.strip()
        else:
            joined.append(piece.strip())
    return tuple(" ".join(piece.split()) for piece in joined)


def _read_date(value: str, reference: date, connector: str = "", *, year_hint: int | None = None) -> date | None:
    explicit_year = re.search(r"20\d{2}", value)
    year = int(explicit_year[0]) if explicit_year else year_hint or reference.year
    month = day = None
    if re.fullmatch(r"20\d{2}", value):
        month = 1 if connector in {"before", "prior to"} else 12
    elif re.fullmatch(r"20\d{2}-\d{2}-\d{2}", value):
        _, month, day = (int(part) for part in value.split("-"))
    elif "/" in value:
        month, day = (int(part) for part in value.split("/")[:2])
    else:
        name = re.match(r"[a-z]+", value, re.I)
        month = _MONTHS.get(name[0].lower()) if name else None
        rest = value[name.end():].lstrip(". ") if name else ""
        number = re.match(r"\d{1,2}\b(?!\d)|\d{1,2}(?=st|nd|rd|th)", rest, re.I)
        day = int(number[0]) if number else None
    if month is None:
        return None
    exclusive = connector in {"before", "prior to"}
    try:
        def day_in(year: int) -> date:
            return date(year, month, day or (1 if exclusive else calendar.monthrange(year, month)[1]))

        result = day_in(year)
        if not explicit_year and year_hint is None and result < reference:
            result = day_in(year + 1)
    except ValueError:
        return None
    return result - timedelta(days=1) if exclusive else result


def _title_dates(title: str):
    for match in _TITLE_DATE.finditer(title):
        connector = (match["connector"] or "").casefold()
        value = match["value"]
        # A named election year identifies the event. Its calendar date is stated separately.
        if _ELECTION_TITLE.search(title) and connector in {"in", "during"} and value.isdigit():
            continue
        # Bare May is both a month and a modal verb. Require a clear calendar phrase.
        if value.casefold() == "may" and connector in {"on", "as of"}:
            continue
        yield match, connector


def _explicit_year_hint(rules: str, value: str, reference: date, connector: str) -> int | None:
    for match in _ANY_DATE.finditer(rules):
        year = re.search(r"20\d{2}", match[0])
        if not year:
            continue
        resolved = _read_date(match[0], reference)
        if resolved is None:
            continue
        inferred = _read_date(value, reference, connector, year_hint=resolved.year)
        if inferred == resolved or (_RELATIVE.fullmatch(value) and inferred and inferred.month == resolved.month):
            return resolved.year
    return None


def _rules_date(title: str, rules: str, reference: date) -> date | None:
    candidates = []
    for sentence in sentences(rules):
        options = list(_title_dates(sentence))
        calendar_mentions = [m for m in _ANY_DATE.finditer(sentence)
                             if not _RELATIVE.fullmatch(m[0]) or sentence[m.start():m.end()] in _MONTHS]
        # Explicit intervals use the ending date even when the start has a date or clock time.
        interval = _PERIOD_END.search(sentence)
        if interval and _CONTRACT.search(sentence):
            ends = [m for m in calendar_mentions if m.start() > interval.end()]
            if ends and re.search(r"\b(?:and|to|through)\b", sentence[interval.end():ends[-1].start()], re.I):
                end = _read_date(ends[-1][0], reference)
                if end:
                    candidates.append((0, end))
                    continue
        if _ELECTION_TITLE.search(title) and _ELECTION_SCHEDULE.search(sentence):
            scheduled = [_read_date(m[0], reference) for m in calendar_mentions]
            if available := [value for value in scheduled if value]:
                candidates.append((-1, max(available)))
                continue
        if not _CONTRACT.search(sentence):
            continue
        for match, connector in options:
            # First prefer an explicit operational cutoff or observation day. Fallback
            # resolution clauses are useful when they are the only calendar deadline.
            if connector == "as of" and match.start() > 0:
                continue
            if connector in {"in", "during"} and match["value"].isdigit():
                continue
            parsed = _read_date(match["value"], reference, connector)
            if parsed:
                priority = 2 if _ELECTION_FALLBACK.search(sentence) else 0
                candidates.append((priority, parsed))
    if not candidates:
        return None
    priority = min(rank for rank, _ in candidates)
    matching = [value for rank, value in candidates if rank == priority]
    return max(matching) if priority == -1 else matching[0]


@cache
def _stated_deadline(contract: Contract, reference: date) -> tuple[date | None, str | None]:
    for match, connector in _title_dates(contract.title):
        value = match["value"]
        if connector in {"in", "during"} and re.match(r"\s+meeting\b", contract.title[match.end():], re.I):
            continue
        hint = None if re.search(r"20\d{2}", value) else _explicit_year_hint(contract.rules, value, reference, connector)
        parsed = _read_date(value, reference, connector, year_hint=hint)
        if parsed is not None:
            return parsed, "title"
    stated = _rules_date(contract.title, contract.rules, reference)
    if stated is not None:
        return stated, "rules"
    return None, None


def deadline_for(contract: Contract, as_of: int) -> Deadline:
    """Prefer the stated calendar date, with the listing date anchoring yearless statements."""
    today = _utc_date(as_of)
    reference = _utc_date(contract.open_time) if contract.open_time is not None else today
    stated, source = _stated_deadline(contract, reference)
    close = _utc_date(contract.close_time) if contract.close_time is not None else None
    mismatch = stated is not None and close is not None and abs((stated - close).days) > 3
    if stated is None and close is not None:
        stated, source = close, "close_time"
    return Deadline(stated.isoformat() if stated else None, source, (stated - today).days if stated else None, mismatch)


@cache
def summarize_rules(rules: str) -> tuple[str, bool]:
    parts = sentences(rules)
    if not parts:
        return "", False
    rest = [s for s in parts[1:] if _ANY_DATE.search(s) or _TITLE_DATE.search(s)
            or _THRESHOLD_SENTENCE.search(s) or _NO_IF.search(s)]
    summary = " ".join([parts[0], *rest])
    return (summary[:299].rstrip() + "…", True) if len(summary) > 300 else (summary, False)


def _key(text: str) -> str:
    text = re.sub(r"[^\w%$€£<>.]+", " ", text.casefold().replace("’", "'"))
    return re.sub(r"^will\s+", "", " ".join(text.split())).strip(" .")


def _without_dates(contract: Contract) -> str:
    title = contract.title
    for match, _ in reversed(list(_title_dates(title))):
        title = title[:match.start()] + " " + title[match.end():]
    return title


@cache
def market_shape(contract: Contract) -> MarketShape:
    """Parse one comparable threshold and normalize the question and event template."""
    title = _without_dates(contract)
    question = _key(title)
    direction = threshold = None
    unit = ""
    template = title
    if not _BUCKET.search(title):
        level = _FORWARD_LEVEL.search(title) or _REVERSE_LEVEL.search(title)
        if level:
            op = " ".join(level["op"].lower().split())
            direction = _DIRECTIONS.get(op, "above")
            raw = level["level"].lower().replace(" ", "").replace(",", "")
            number = re.fullmatch(r"([$€£]?)(\d+(?:\.\d+)?|\.\d+)([a-z%]*)", raw)
            currency, value, suffix = number.groups()
            unit = currency or (suffix if suffix in ("%", "bps") else "")
            threshold = float(value) * _SCALE.get(suffix, 1)
            template = title[:level.start()] + f" {direction} <level> " + title[level.end():]
    # Preserve the direction as a separate field while grouping upper and lower prices by asset.
    underlying = _key(template)
    if direction:
        underlying = re.sub(r"\b(?:above|below|hit high|hit low)\s+(?=<level>)", "", underlying)
    family = subject = None
    if crypto := _CRYPTO_SERIES.match(contract.series or ""):
        subject = crypto["subject"]
        family = f"crypto {direction}" if direction else None
        underlying = "crypto " + subject
    else:
        key = _key(template)
        for pattern in _FAMILY_PATTERNS:
            if match := pattern.fullmatch(key):
                subject = match["subject"]
                family = key[:match.start("subject")] + "<subject>" + key[match.end("subject"):]
                if pattern is _FAMILY_PATTERNS[-1]:
                    family = "governor election" if "governor" in key else "presidential election"
                break
    series = contract.series or ""
    for _ in range(2):
        series = _SERIES_DATES.sub("", series)
    return MarketShape(underlying, threshold, direction, unit, question, family, subject, series)


@cache
def _exclusive(rules: str) -> bool:
    return bool(_EXCLUSIVE.search(rules))


def relation_type(target: Contract, target_deadline: Deadline, clue: Contract, clue_deadline: Deadline) -> str:
    a, b = market_shape(target), market_shape(clue)
    dates_known = target_deadline.date is not None and clue_deadline.date is not None
    date_differs = dates_known and target_deadline.date != clue_deadline.date
    common_limit = (a.threshold is not None and b.threshold is not None
                    and a.unit == b.unit and a.direction == b.direction and a.underlying_key == b.underlying_key)
    common_subject = a.subject is not None and a.subject == b.subject
    series_match = bool(a.series_template and a.series_template == b.series_template)
    same_series_question = common_subject and a.family == b.family and series_match and a.threshold == b.threshold
    if date_differs and (a.question == b.question or (common_limit and a.threshold == b.threshold) or same_series_question):
        return SAME_Q_OTHER_DEADLINE
    if dates_known and common_limit and a.threshold != b.threshold:
        return OTHER_LEVEL_OTHER_DEADLINE if date_differs else SAME_DEADLINE_OTHER_LEVEL
    if target.series and target.series == clue.series and a.question != b.question and not date_differs:
        if _exclusive(target.rules) and _exclusive(clue.rules):
            return SIBLING
    if a.family and a.family == b.family and a.subject != b.subject:
        return SAME_FAMILY_OTHER_SUBJECT
    return OTHER


def partition_roster(target: Contract, deadline: Deadline, members: Sequence[Contract], as_of: int) -> frozenset[str]:
    """Return all listed mutually exclusive alternatives when their rules establish coverage."""
    if not target.series or not _exclusive(target.rules):
        return frozenset()
    others = [m for m in members if m.market_id != target.market_id]
    if not others or any(relation_type(target, deadline, m, deadline_for(m, as_of)) != SIBLING for m in others):
        return frozenset()
    titles = [m.title for m in (target, *others)]
    covered = (any(_OTHER_OPTION.search(title) for title in titles)
               and (not re.search(r"\blocation of the next meeting\b", target.rules, re.I)
                    or any(_NO_EVENT.search(title) for title in titles)))
    covered |= len(titles) == 2 and bool(_BINARY_RULES.search(target.rules))
    return frozenset(m.market_id for m in others) if covered else frozenset()


@cache
def _descriptors(contract: Contract) -> tuple[str, bool, str]:
    return (*summarize_rules(contract.rules), market_type(contract.title, contract.rules))


def _market_context(contract: Contract, as_of: int) -> MarketContext:
    return MarketContext(contract.market_id, contract.title, deadline_for(contract, as_of), *_descriptors(contract))


def build_context(view: View, target: Contract, clues: Sequence[tuple[Contract, float]]) -> ContextV4:
    """Preserve the frozen clue order and read their three historical prices through View."""
    target_context = _market_context(target, view.as_of)
    visible = []
    for contract, strength in clues:
        current = _market_context(contract, view.as_of)
        shape = market_shape(contract)
        history = PriceHistory(*(view.price(contract.market_id, view.as_of - days * DAY) for days in (0, 7, 30)))
        visible.append(ClueContext(
            current.market_id, current.title, current.deadline, current.rules_summary, current.rules_truncated,
            current.market_type, strength, relation_type(target, target_context.deadline, contract, current.deadline),
            shape.underlying_key, shape.threshold, shape.direction, shape.unit, history,
        ))
    return ContextV4(_utc_date(view.as_of).isoformat(), target_context, tuple(visible))


def render(context: ContextV4) -> str:
    """Render the masked fields for human review."""
    def describe(market: MarketContext) -> str:
        deadline = market.deadline
        flag = " / differs from close_time by >3 days" if deadline.differs_from_close_time else ""
        truncated = " (truncated)" if market.rules_truncated else ""
        return (f"{market.title} [{market.market_id}]\n"
                f"  {market.market_type} / deadline {deadline.date or 'None'} ({deadline.source}, {deadline.days} days){flag}\n"
                f"  Rules{truncated} — {market.rules_summary or 'None'}")

    lines = [f"As of {context.as_of}", f"Target — {describe(context.target)}"]
    for i, clue in enumerate(context.clues, 1):
        history = " / ".join("None" if p is None else f"{p:g}" for p in
                             (clue.history.as_of, clue.history.minus_7d, clue.history.minus_30d))
        lines.extend((f"Clue {i} — {describe(clue)}",
                      f"  {clue.relation} / key {clue.underlying_key} / threshold {clue.threshold} "
                      f"{clue.threshold_unit} / direction {clue.direction}",
                      f"  Strength {clue.strength:g} / price now, −7d, −30d {history} / liquidity None"))
    return "\n".join(lines)
