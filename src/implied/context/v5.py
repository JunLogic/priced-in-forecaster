"""Context v5: context v4 plus a cap on same-template, other-subject clues (EXPLORATORY, prompt v4).

Twin rule, fixed before any model call:

* A clue is a *template twin* when context v4 labels it ``SAME_FAMILY_OTHER_SUBJECT``, or when it is
  labelled ``OTHER``, sits in a different series from the target, names a different entity, and its
  title skeleton (title minus named entities, numbers, dates and stop words) overlaps the target's
  skeleton by at least ``SKELETON_OVERLAP`` (overlap coefficient, both skeletons at least two words).
  The second clause exists because v4 has no family pattern for some recurring templates, such as
  IPO market-cap ladders, and labels those twins ``OTHER``.
* At most ``TWIN_CAP`` twins are kept, in the existing (frozen) clue order. Every non-twin is kept.
* If some clue names the target's entity but no kept clue does, the first such twin replaces the last
  kept twin, so an entity-matching clue always survives the cap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date

from implied.context.v4 import (
    OTHER, OTHER_LEVEL_OTHER_DEADLINE, SAME_DEADLINE_OTHER_LEVEL, SAME_FAMILY_OTHER_SUBJECT, SAME_Q_OTHER_DEADLINE,
    SIBLING, ClueContext, Contract, ContextV4, MarketContext, market_shape,
)

TWIN_CAP = 3
SKELETON_OVERLAP = 0.6
TEMPLATE_TWIN = "TEMPLATE_TWIN"

RELATION_TEXT = {
    SAME_Q_OTHER_DEADLINE: "same question, different deadline (a DIFFERENT market, not the target)",
    SAME_DEADLINE_OTHER_LEVEL: "same underlying and deadline, different threshold",
    OTHER_LEVEL_OTHER_DEADLINE: "same underlying, different threshold and different deadline",
    SIBLING: "another outcome of the same event (mutually exclusive with the target)",
    SAME_FAMILY_OTHER_SUBJECT: "same template, different subject",
    TEMPLATE_TWIN: "same template, different subject",
    OTHER: "different question",
}

_MONTH_WORDS = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
    "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
_CAPITAL_STOP = {
    "will", "the", "a", "an", "what", "which", "who", "when", "how", "does", "do", "is", "are", "yes", "no",
    "by", "on", "in", "of", "at", "end", "before", "after", "day", "ipo", "fdv", "high", "low", "et", "utc",
    "q1", "q2", "q3", "q4", "high)", "low)", "not", "be", "any", "next", "new", "first", "last",
} | _MONTH_WORDS
_STOP = {
    "will", "the", "a", "an", "be", "by", "on", "in", "of", "at", "to", "for", "and", "or", "is", "are", "its",
    "their", "his", "her", "this", "that", "than", "or", "from", "with", "as", "after", "before", "end", "between",
    "above", "below", "under", "over", "less", "more", "greater", "higher", "lower", "least", "most", "any",
    "day", "one", "it", "s",
} | _MONTH_WORDS
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9&.\-]*")
_NUMBERISH = re.compile(r"[$€£]?\d[\d,.]*[a-z%]*", re.I)


def _clean(word: str) -> str:
    return re.sub(r"(?:['’�]s?)$", "", word.strip(".-")).casefold()


def entities(title: str, subject: str | None = None) -> frozenset[str]:
    """Capitalised name tokens (plus the v4 family subject), casefolded, generic words removed."""
    found = set()
    for i, match in enumerate(_TOKEN.finditer(title.replace("’", "'"))):
        raw = match[0]
        word = _clean(raw)
        if not word or word in _CAPITAL_STOP or not any(ch.isupper() for ch in raw):
            continue
        found.add(word)
    if subject:
        found.update(part for part in subject.casefold().split() if part not in _CAPITAL_STOP)
    return frozenset(found)


def _stem(word: str) -> str:
    if len(word) > 4:
        word = re.sub(r"(?:ing|ed|es|s)$", "", word)
    return word.rstrip("e") or word


def skeleton(title: str, names: frozenset[str]) -> frozenset[str]:
    words = []
    for raw in re.split(r"[\s/()?,:;\"“”]+", title.replace("’", "'")):
        if not raw or _NUMBERISH.fullmatch(raw.strip(".")):
            continue
        word = _clean(raw)
        if not word or word in names or word in _STOP or not re.fullmatch(r"[a-z][a-z\-]*", word):
            continue
        words.append(_stem(word))
    return frozenset(words)


@dataclass(frozen=True)
class TwinInfo:
    twin: bool
    rule: str | None          # "v4_family" or "template" when twin
    entity_match: bool


def classify_twin(target: Contract, clue: Contract, relation: str) -> TwinInfo:
    t_shape, c_shape = market_shape(target), market_shape(clue)
    t_names = entities(target.title, t_shape.subject)
    c_names = entities(clue.title, c_shape.subject)
    entity_match = bool(t_names) and t_names <= c_names
    if relation == SAME_FAMILY_OTHER_SUBJECT:
        return TwinInfo(True, "v4_family", entity_match)
    if relation != OTHER or (target.series and target.series == clue.series):
        return TwinInfo(False, None, entity_match)
    if not t_names or not c_names or t_names <= c_names or c_names <= t_names:
        return TwinInfo(False, None, entity_match)
    a, b = skeleton(target.title, t_names | c_names), skeleton(clue.title, t_names | c_names)
    if len(a) < 2 or len(b) < 2:
        return TwinInfo(False, None, entity_match)
    overlap = len(a & b) / min(len(a), len(b))
    return TwinInfo(overlap >= SKELETON_OVERLAP, "template" if overlap >= SKELETON_OVERLAP else None, entity_match)


@dataclass(frozen=True)
class CapResult:
    context: ContextV4
    kept: tuple[int, ...]            # indices into the v4 clue tuple
    dropped: tuple[int, ...]
    twins: tuple[int, ...]
    rules: tuple[str | None, ...]     # per v4 clue
    swapped_in: int | None


def cap_twins(context: ContextV4, target: Contract, clues: dict[str, Contract], cap: int = TWIN_CAP) -> CapResult:
    """Apply the v5 twin cap to a built v4 context. ``clues`` maps market ID to its contract."""
    infos = [classify_twin(target, clues[c.market_id], c.relation) for c in context.clues]
    twins = [i for i, info in enumerate(infos) if info.twin]
    kept_twins = twins[:cap]
    swapped = None
    non_twins = [i for i, info in enumerate(infos) if not info.twin]
    any_match = any(info.entity_match for info in infos)
    kept_match = any(infos[i].entity_match for i in (*non_twins, *kept_twins))
    if any_match and not kept_match and kept_twins:
        swapped = next(i for i in twins[cap:] if infos[i].entity_match)
        kept_twins = [*kept_twins[:-1], swapped]
    kept = tuple(sorted((*non_twins, *kept_twins)))
    dropped = tuple(i for i in range(len(infos)) if i not in kept)
    new = []
    for i in kept:
        clue = context.clues[i]
        if infos[i].rule == "template":
            clue = replace(clue, relation=TEMPLATE_TWIN)
        new.append(clue)
    return CapResult(replace(context, clues=tuple(new)), kept, dropped, tuple(twins),
                     tuple(info.rule for info in infos), swapped)


def deadline_line(market: MarketContext, as_of: str) -> dict:
    """Deadline date, source and days-to-deadline, recomputed in code from the as-of date."""
    d = market.deadline
    days = (date.fromisoformat(d.date) - date.fromisoformat(as_of)).days if d.date else None
    if d.days is not None and days != d.days:
        raise ValueError(f"days-to-deadline mismatch for {market.market_id}")
    return {"deadline": d.date, "days_to_deadline": days}


def prompt_payload(context: ContextV4, strength_key: str = "strength") -> dict:
    """The JSON the model sees in V3+: target and clues with deadlines, rules summaries and relations.

    V3 keeps the v3c key ``strength``; prompt v4 (V4+) renames it ``relevance``.
    """
    target = context.target
    payload = {
        "as_of_date": context.as_of,
        "target": {"question": target.title, **deadline_line(target, context.as_of),
                   "rules_summary": target.rules_summary},
        "clues": [],
    }
    for clue in context.clues:
        payload["clues"].append({
            "question": clue.title, **deadline_line(clue, context.as_of), "rules_summary": clue.rules_summary,
            "relation": RELATION_TEXT[clue.relation], "price": clue.history.as_of, strength_key: clue.strength,
        })
    return payload
