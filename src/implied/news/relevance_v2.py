"""relevance-v2: a STRICTER, SECONDARY coverage rule. The primary number stays relevance-v1 (``coverage.py``).

Why it exists: on the smoke index (1.6% of the plan) relevance-v1 called 82% of questions covered, and a hand read of
those hits judged about half of them off-topic ("state" + "mine" matched a coal-mine story for "Arizona State Mine
Inspector winner?"). Two common words are too easy to share. v2 was written after seeing that smoke output and is
committed BEFORE its coverage was computed on any index, smoke or full. It is a secondary reading, never the gate.

RULE (``RULE_VERSION_V2`` = "relevance-v2", frozen with the commit that introduces this file). Same key terms, same
BM25 top-10, same strict as-of cut as v1. A retrieved document is RELEVANT iff all three hold:
  1. >= 2 distinct key terms of the question are in its TITLE (entity-list matches alone do not count here);
  2. title and entities together hold at least 60% of the question's key terms (ceil(0.6 * n));
  3. title or entities hold the question's RAREST key term: the one with the lowest document frequency among documents
     first seen before as_of (ties: any of the tied terms). If the rarest term occurs in no such document, no document
     is relevant.
A question is COVERED iff at least one of its top-10 is relevant; a question with < 2 key terms cannot be covered but
stays in the denominator.

Hand check (fixed here too): for each rule, 40 questions drawn with seed 0 among those it marks covered; a reader judges
from the top-3 relevant headlines whether at least one would be used by a careful forecaster as evidence or context for
THIS question. Reported: precision (with a Wilson CI) and coverage x precision.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

RULE_VERSION_V2 = "relevance-v2"
MIN_TITLE = 2
MIN_SHARE = 0.60


def rarest_terms(terms: Sequence[str], df: Mapping[str, int]) -> set:
    """The key term(s) with the lowest pre-as-of document frequency; empty if that frequency is 0."""
    if not terms:
        return set()
    lo = min(df.get(t, 0) for t in terms)
    return {t for t in terms if df.get(t, 0) == lo} if lo > 0 else set()


def relevant_v2(terms: Sequence[str], title_terms: Iterable[str], core_terms: Iterable[str], df: Mapping[str, int]) -> bool:
    """``title_terms`` / ``core_terms``: the key terms found in the title / in the title or entities of one document."""
    n = len(terms)
    if n < 2:
        return False
    keys = set(terms)
    title, core = set(title_terms) & keys, set(core_terms) & keys
    return (len(title) >= MIN_TITLE and len(core) >= math.ceil(MIN_SHARE * n - 1e-9)
            and bool(core & rarest_terms(terms, df)))
