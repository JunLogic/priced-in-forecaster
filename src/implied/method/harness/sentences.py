"""The number rule for sentences a model writes (harness-v0.4, ``docs/method/EXPLAIN_SPEC.md``).

Numbers in the report come from code. A model's sentence may state a chance ("27%", "27 per cent", "1 in 4", "3 out of 11", "0.27",
"fifty-fifty") only if the same number is in the text it reports on (the claim, the question), or if it equals, rounded, a number
that code computed for that place (the part's start, the market's price). Anything else is refused, with the sentence quoted.

Two more rules: when a price last moved is code's to say (``timing_errors``), and the sentence of a count is an ordinary one (``sentence_shape``).
"""

from __future__ import annotations

import re
from typing import Iterable, Optional, Sequence

__all__ = ["chances_in", "stray", "number_errors", "timing_errors", "sentence_shape"]

_WORDS = {w: i for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), 1)}
_WORDS.update(fifteen=15, twenty=20, fifty=50, hundred=100)
_N = r"(\d{1,3}(?:,\d{3})*|\d+|" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")"
_MONTH = r"(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*\.?\s+$"
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|per\s?cent\b|percent\b)", re.I)
_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-|–|to|and)\s*(\d+(?:\.\d+)?)\s*(?:%|per\s?cent\b|percent\b)", re.I)
_IN = re.compile(rf"\b{_N}\s+(?:chance\s+)?in\s+{_N}\b", re.I)
_OUT_OF = re.compile(rf"\b{_N}\s+out\s+of\s+(?:every\s+)?{_N}\b", re.I)
_DECIMAL = re.compile(r"(?<![\d.,$€£])(0?\.\d+)(?!\d)(?!\s*(?:%|per\s?cent|percent|percentage|points?|pp\b|bps|degrees?|°|million|billion|trillion))", re.I)
_EVEN = re.compile(r"\b(?:fifty[- ]fifty|50[-/ ]50|coin (?:flip|toss)|even (?:odds|chance)|evens)\b", re.I)


def _num(s: str) -> float:
    s = s.lower().replace(",", "")
    return float(_WORDS[s]) if s in _WORDS else float(s)


def _close(x: float, y: float) -> bool:
    return abs(x - y) <= 1e-9


def chances_in(text: str) -> list:
    """[(the words, kind, value or (k, n), decimals)] of every chance or percentage stated in ``text``."""
    t, out = text or "", []
    for m in _RANGE.finditer(t):
        a = m.group(1)
        out.append((m.group(0), "pct", float(a), len(a.partition(".")[2])))
    for m in _PCT.finditer(t):
        out.append((m.group(0), "pct", float(m.group(1)), len(m.group(1).partition(".")[2])))
    for rx in (_IN, _OUT_OF):
        for m in rx.finditer(t):
            k, n = _num(m.group(1)), _num(m.group(2))
            if rx is _IN and (n >= 1000 or n < 2 or k > n or re.search(_MONTH, t[:m.start()], re.I)):
                continue  # "1 in 2027", "March 3 in 10 cities"
            if n > 0:
                out.append((m.group(0), "of", (k, n), 0))
    for m in _DECIMAL.finditer(t):
        out.append((m.group(1), "dec", float(m.group(1)), len(m.group(1).partition(".")[2])))
    for m in _EVEN.finditer(t):
        out.append((m.group(0), "of", (1.0, 2.0), 0))
    return sorted(out, key=lambda c: t.find(c[0]))


def _equals_number(c: tuple, numbers: Iterable[float], counts: Iterable[tuple]) -> bool:
    _, kind, v, dec = c
    if kind == "of":
        k, n = v
        return any(_close(k, a) and _close(n, b) for a, b in counts) or \
            any(p > 0 and abs(k / n - p) <= (0.5 / n if k != 1 else max(0.5 / n, abs(1 / n - 1 / (n + 0.5)))) for p in numbers)
    tol = 0.5 * 10 ** -dec + 1e-9
    return any(abs(v - (100 * p if kind == "pct" else p)) <= tol for p in numbers)


def _in_text(c: tuple, texts: Sequence[str]) -> bool:
    for t in texts:
        for _, kind, v, _ in chances_in(t):
            if kind == c[1] and v == c[2]:
                return True
        if c[1] == "pct" and re.search(rf"(?<![\d.]){c[2]:g}(?![\d.]*\d)", t or "") and "%" in (t or ""):
            return True  # "tied at 25 and 26%"
    return False


def stray(sentence: Optional[str], texts: Sequence[str] = (), numbers: Iterable[float] = (), counts: Iterable[tuple] = ()) -> list:
    """The chances a sentence states without a source, as written."""
    numbers, counts = [float(x) for x in numbers if x is not None], list(counts)
    bad = [c[0] for c in chances_in(sentence or "") if not _in_text(c, texts) and not _equals_number(c, numbers, counts)]
    return list(dict.fromkeys(bad))


def number_errors(where: str, sentence: Optional[str], texts: Sequence[str] = (), numbers: Iterable[float] = (),
                  counts: Iterable[tuple] = ()) -> list:
    """Problems of one sentence (empty = fine). ``texts``: what it may quote from; ``numbers``: probabilities that code computed for
    this place; ``counts``: (k, n) pairs that code or a cited page gives."""
    bad = stray(sentence, texts, numbers, counts)
    if not bad:
        return []
    return [f"{where}: \"{' '.join(str(sentence).split())}\" states {', '.join(bad)}, which is neither in the source nor a number "
            "that code computed here. Say it without the number."]


# ------------------------------------------------------------------ when a price moved
_MARKET = re.compile(r"\b(?:prices?|markets?|odds|betting|bettors|traders|wagers?)\b", re.I)
_VERB = r"(?:moved|changed|updated|traded|reacted|adjusted|budged|shifted|caught up|priced (?:it|this|that) in|taken (?:it|this|that) in)"
_TIMING = re.compile(rf"\b(?:last|not(?: yet| fully)?|\w+n['’]t(?: yet| fully)?|never|yet to|has|have|had|was|were)\s+(?:last\s+|been\s+|since\s+)?{_VERB}\b"
                     rf"|\b{_VERB}\s+(?:\w+\s+){{0,3}}?(?:before|since|after|until|yet)\b"
                     r"|\b(?:predates?|(?:is|are|was|were) (?:from before|older than|set before|out of date|stale)|dates? from)\b", re.I)


def timing_errors(where: str, sentence: Optional[str]) -> list:
    """A model cannot see when a price moved, so it may not say so ("the price last moved before this poll")."""
    s = " ".join(str(sentence or "").split())
    m = _TIMING.search(s) if _MARKET.search(s) else None
    return [f"{where}: \"{s}\" says when a price moved or whether it has reacted (\"{m.group(0)}\"). You cannot see that. Leave it out, and if the news was "
            "public before \"price_holds_news_until\", set already_in_price to true."] if m else []


_FIRST = re.compile(r"(?<![\w.])(?:I|I['’](?:m|ve|d|ll))(?![\w.])(?! (?:Corps|Pillar))")


def voice_errors(where: str, sentence: Optional[str]) -> list:
    """The page speaks as "we"; words inside quotation marks are somebody else's."""
    s = " ".join(str(sentence or "").split())
    return [f"{where}: \"{s}\" speaks as \"I\". The page says \"we\", or better, just says what is known"] if _FIRST.search(re.sub(r"[\"“][^\"“”]*[\"”]", "", s)) else []


# ------------------------------------------------------------------ the sentence of a count
_FINITE = re.compile(r"\b(?:is|are|was|were|has|have|had|did|does|do|led|left|kept|stood|held|won|lost|became|took|went|came|got|saw|fell|rose|made|gave|began|"
                     r"stay|stays|end|ends|\w{2,}ed)\b", re.I)


def sentence_shape(s: str) -> list:
    """Problems of a sentence that shall read like one (empty = fine)."""
    out = []
    if not s:
        return ["'sentence' is empty"]
    if ":" in s or "(" in s or ";" in s:
        out.append("no colon, semicolon or brackets in the sentence")
    if not s.endswith(".") or not (s[0].isupper() or s[0].isdigit()):
        out.append("the sentence starts with a capital letter and ends with a full stop")
    if not 7 <= len(s.split()) <= 45:
        out.append("the sentence needs 7 to 45 words")
    if not _FINITE.search(s):
        out.append("this is a label, not a sentence: it has no verb")
    return [f"{e}: \"{s}\"" for e in out]
