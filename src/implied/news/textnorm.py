"""Tokenising, the fixed stoplist, and key-term extraction. Pure python; no learned model; deterministic.

``tokens`` is used for indexing AND for queries, so a query term matches exactly the index term.
"""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[^\W_]+", re.UNICODE)

# General English function words (fixed list; never edited after the coverage rule is committed).
STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren as at be because been before being below between
both but by can cannot could did do does doing down during each few for from further had has have having he her here
hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
s t d ll m re ve y said says say new news one two three first last next will may might must shall per via
""".split())

# Words that start or pad prediction-market questions; carry no topic. Also fixed.
QUESTION_WORDS = frozenset("""
win wins won winner winners winning lose loses lost happen happens occur occurs reach reaches reached exceed exceeds
above below least most more less than over under between before after by on at during within end ends ending
become becomes announce announced announces announcement official officially yes outcome result results
price prices market markets question questions odds chance probability percent percentage number total amount
cost value rate rates level levels high higher highest low lower lowest top bottom rank ranked ranking
who what when where which how many much long year years month months week weeks day days today tomorrow
january february march april may june july august september october november december
jan feb mar apr jun jul aug sep sept oct nov dec
2025 2026 2027 2028 2029 2030
""".split())

NON_TOPIC = STOPWORDS | QUESTION_WORDS


def _norm(w: str) -> str:
    w = w.lower()
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss") and not w.endswith("us"):
        return w[:-1]
    return w


def tokens(text: str, *, drop_stop: bool = True) -> list[str]:
    """Lower-cased, accent-folded alphanumeric tokens with a light plural fold; stopwords dropped by default."""
    out = []
    for w in _WORD.findall(unicodedata.normalize("NFKD", text or "")):
        w = "".join(ch for ch in w if not unicodedata.combining(ch))
        n = _norm(w)
        if drop_stop and (n in STOPWORDS or w.lower() in STOPWORDS):
            continue
        out.append(n)
    return out


def key_terms(question: str) -> list[str]:
    """The key terms of a question: tokens minus stopwords and question words, length >= 3, not pure digits
    unless 4+ digits that are not a year (so '2028' is dropped but '500' and 'F-35' parts survive via length rule),
    in order of first appearance, unique."""
    seen, out = set(), []
    for t in tokens(question):
        if t in seen or t in NON_TOPIC or len(t) < 3:
            continue
        if t.isdigit() and len(t) == 4 and 1990 <= int(t) <= 2100:
            continue
        seen.add(t)
        out.append(t)
    return out
