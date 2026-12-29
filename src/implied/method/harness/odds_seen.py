"""harness-v0.4.5: did a run come across the answer while it searched the web?

Denied sites cannot be opened, but a search summary can still quote them ("Polymarket odds put Li's chance at about 80-86%"). So code reads
every tool result of the count and judge steps and looks for a price, betting odds or a published chance on the question. It uses the
project's leak scanner (``leak.scan_text``, class ``odds_pattern``) and adds the odds that the scanner cannot read: decimal odds ("$2.75").

A hit is put aside as "about something else" only when the text says so: neither its sentence nor the ones next to it name anybody or anything of the
question, and its own sentence names somebody else. In doubt it is a hit: a false alarm costs one more model call, a miss breaks a promise.

Not seen: unusual ways to write odds, odds without a number ("the bookmakers' favourite"), and what the model knows from its training.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from .find import _COUNTRY, words
from ..leak import (_WORD, KEY_WINDOW, MIN_KEY_TERMS, ODDS_WINDOW, ODDS_WORDS, _norm, _prepare, find_numbers, key_terms, percent_question, read_transcript, scan_text)

__all__ = ["odds_in", "scan", "AGAIN", "told"]

_BOOKIES = r"bet365|paddy ?power|william hill|unibet|pointsbet|skybet|draftkings|fanduel|betfair|sportsbet|ladbrokes|oddschecker|smarkets"
_FUTURES = r"\bfutures? (?:now |currently )?(?:show|price|suggest|point|put|imply)\w*|\bcme\b"
_BETTING = re.compile(rf"\b(?:{_BOOKIES})\b|{_FUTURES}|" r"\bodds\b|\bbet(?:s|ting|tors?)?\b|\bbook(?:makers?|ies?)\b|\boddschecker\b|\bfedwatch\b|\bfutures?[- ](?:implied|pric\w+|markets?|traders?)|\bsportsbooks?\b|\bpunters?\b|\bwager\w*|\btraders?\b|\bimplied probabilit|\bprediction[- ]markets?\b|"
                      r"\bkalshi\b|\bpolymarket\b|\bpredictit\b|\bmetaculus\b|\bmanifold\b|\bsmarkets\b|\bbetfair\b|\bsportsbet\b|\bladbrokes\b|\btab\.com|\byes (?:price|shares?|contracts?)\b", re.I)
_PAYS = re.compile(rf"\b(?:{_BOOKIES})\b|" r"\bodds\b|\bbet(?:s|ting|tors?)?\b|\bbook(?:makers?|ies?)\b|\bpunters?\b|(?<!fan[- ])\bfavou?rites?\b(?! (?:food|dessert|snacks?|meals?|hot dogs?|menu|items?|products?|deals?)\b)|\bpaying\b(?! (?:shareholders?|out|more than|customers|workers)\b)|\boddschecker\b|\bsportsbet\b|\bladbrokes\b|\bTAB\b|\bbetfair\b", re.I)
_PRICED = re.compile(rf"\b(?:{_BOOKIES})\b|{_FUTURES}|" r"\bodds\b|\bfedwatch\b|\bfutures?[- ](?:implied|pric\w+|markets?|traders?)|\bbook(?:makers?|ies?)\b|\bimplied probabilit|\btraders?\b|\bprediction[- ]markets?\b|\bkalshi\b|\bpolymarket\b|\bpredictit\b|\bmetaculus\b|\bmanifold\b|\bbetfair\b", re.I)
# "A Kalshi-based market asked whether ... It showed about 47%": the number stands one sentence after the market's name (harness-v0.4.12)
_GOES_ON = re.compile(r"^\W*(?:it|they|that|this|which|traders|the (?:market|price|contract|odds))\b|\bmarket(?:'s|’s)? price\b|\bthe market\b|\bcontracts?\b", re.I)
_DECIMAL = re.compile(r"(?<![\w.,/-])\$?(\d{1,2}\.\d{1,2})(?![\d%]|[.,]\d|\s*(?:%|per\s?cent|pc\b|points?|million|billion|trillion|m\b|bn\b|b\b|tonnes?|km|kg|degrees|per\b|a\s))", re.I)
_FRACTION = re.compile(r"(?<![\w.,/-])(\d{1,3})\s?[/-]\s?([1-9]|[12]\d|3[0-3]|40|100)(?![\w/-]|[.,]\d|\s*(?:%|per\s?cent))|(?<![\w.,/-])(\d{1,3}) to (\d{1,2})(?![\w/-]|[.,]\d|\s*(?:%|per\s?cent))")  # 9/4, 3-1: pays 9 for a stake of 4
_LINE = re.compile(r"(?<![\w.,/])([+\-−])([1-9]\d{2,3})(?![\w/%-]|[.,]\d)")  # -250: 250 to win 100; +150: 100 to win 150
_EVENS = re.compile(r"\b(?:evens|even money)\b", re.I)
_BOOK = re.compile(rf"\bodds\b|\bbook(?:makers?|ies?)\b|\bpunters?\b|\bTAB\b|\b(?:{_BOOKIES})\b", re.I)
_NAMED_BOOKIE = re.compile(rf"\b(?:{_BOOKIES})\b", re.I)  # beside a named bookmaker every fraction is taken for odds: a false alarm is cheap, a miss is not
_NO_ODDS_BEFORE = re.compile(r"\b(?:won|beat|lost|voted?|votes?|passed|january|february|march|april|may|june|july|august|september|october|november|december)\s*$", re.I)
_NO_ODDS_AFTER = re.compile(r"\s*(?:a\.?m\b|p\.?m\b|split|years?|months?|weeks?|days?|hours?|votes?|majority|victory|defeat|gig|decision|ruling)", re.I)
_NOT_ODDS = {"24/7", "9/11", "50/50", "50-50"}
_NAME = re.compile(r"(?<![.!?:]\s)(?<![.!?:]\s\*)(?<!^)\b[A-Z][\w'’-]+")
_NOBODY = frozenset("""polymarket kalshi predictit metaculus manifold smarkets betfair sportsbet ladbrokes tab prediction market markets yes no the a an it its he she his her they their this that
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december as at in on of and but if when while traders bettors
bookmakers odds mr mrs ms dr president prime minister premier jan feb mar apr jun jul aug sep sept oct nov dec above below over under least exceed""".split())
_MONTHS = words("january february march april may june july august september october november december")
_GENERIC = words("party republican democratic government parliament congress committee minister prime president ministry department court state national federal standing first next member election")
# "–" in a web address is written %E2%80%93, which reads like "80%". Only a UTF-8 lead byte (it holds a letter) with its followers, so "30%40%50%" of a table is still read (harness-v0.4.11).
_WEB_CODE = re.compile(r"%[C-F][0-9A-F](?:%[89AB][0-9A-F])+", re.I)
# harness-v0.4.14: a search result is a list of links, and the title next door says nothing about this one; a threshold of the question is no price; a chance named early in a long sentence
_NEXT_LINK = '"},{"title":"'
_LIMIT = re.compile(r"\b(?:above|below|over|under|at least|at most|exceed\w*|(?:more|less|higher|lower) than)\s*$", re.I)
_CHANCE = re.compile(r"\b(?:chances?|odds|probability|likelihood)\b.*\b(?:at|to|is|was)(?: about| around| roughly| only| just)?\s*$", re.I | re.S)
_FORECAST = re.compile(r"\bforecast\s*:\s*$", re.I)
_ABOUT_PRICE = re.compile(r"\bprices?\b|\bcosts?\b|\$\s?\d", re.I)
_ENDS = re.compile(r"(?<=[.!?])[\"”’)*]*\s+(?=[\"“‘(*\[]*[A-Z0-9$])|\n+")


def _terms(question: dict) -> tuple[set, frozenset, frozenset]:
    """(key terms, names, names that are not just a country or an office)."""
    text = question.get("text") or ""
    caps = [m for m in re.findall(r"\b[A-Z][\w'’-]*", text) if m.lower() not in ("will", "the", "a", "an")]
    names = frozenset(w for m in caps for w in words(m))
    return key_terms(text) | {_norm(m) for m in caps if len(m) == 2}, names, names - _COUNTRY - _GENERIC - _MONTHS


def _sentences(text: str, at: int) -> tuple[int, str, str]:
    """(where it begins, the sentence that holds position ``at``, that sentence with one before and one after, within the same link of a list)."""
    first, last = text.rfind(_NEXT_LINK, 0, at) + 1, text.find(_NEXT_LINK, at)
    last = len(text) if last < 0 else last
    cuts = [first, *[m.end() for m in _ENDS.finditer(text, first, last)], last]
    i = max(k for k, c in enumerate(cuts[:-1]) if c <= at)
    return cuts[i], text[cuts[i]:cuts[i + 1]], text[cuts[max(0, i - 1)]:cuts[min(len(cuts) - 1, i + 2)]]


def _block(text: str, at: int) -> str:
    """The text around ``at`` in its own link: a list of chances stands below its heading, an answer behind its question."""
    end = text.find(_NEXT_LINK, at)
    return text[max(text.rfind(_NEXT_LINK, 0, at) + 1, at - 400):min(len(text) if end < 0 else end, at + 200)]


def _asks(text: str, at: int) -> bool:
    """Is the number at ``at`` only the question's threshold, repeated: in a question, or beside the chance itself? "Traders give Labour over 50%" is a chance."""
    own = _sentences(text, at)[1]
    return "?" in own or sum(n.form in ("percent", "range") for n in find_numbers(own)) > 1


def _priced(text: str, at: int) -> bool:
    """Does the number at ``at`` belong to a market or a bookmaker: named in its own sentence, or in the one before if its own goes on about it?"""
    begin, own, _ = _sentences(text, at)
    return bool(_PRICED.search(own) or begin and _GOES_ON.search(own) and _PRICED.search(_sentences(text, begin - 1)[1]))


def _fractions(text: str) -> list:
    """[(match, decimal odds)] of "9/4", "3-1", "2 to 1", "-250" and "evens". A date, a score or "24/7" is none: a fraction counts next to a bookmaker or the
    word odds in its sentence, or right after "at" or before "shot", "favourite" or "chance" when the sentence is about betting (third review, S3 and S4)."""
    out = []
    for m in _FRACTION.finditer(text):
        a, b = (int(x) for x in ((m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))))
        begin, own, _ = _sentences(text, m.start())
        before, after = own[:m.start() - begin], text[m.end():m.end() + 14]
        if not a or not b or re.sub(r"\s", "", m.group(0)) in _NOT_ODDS or not _NAMED_BOOKIE.search(own) and (_NO_ODDS_BEFORE.search(before) or _NO_ODDS_AFTER.match(after)):
            continue
        beside = re.search(r"\b(?:at|odds of)\s*$", before, re.I) or re.match(r"\s*(?:shot|favou?rite|chance|outsider|on\b)", after, re.I)
        if _BOOK.search(own) or beside and _PAYS.search(own):
            out.append((m, 1 + a / b))
    for m in _LINE.finditer(text):
        if _BOOK.search(_sentences(text, m.start())[1]):
            n = int(m.group(2))
            out.append((m, 1 + (n / 100 if m.group(1) == "+" else 100 / n)))
    return out + [(m, 2.0) for m in _EVENS.finditer(text) if _BOOK.search(_sentences(text, m.start())[1])]


def _elsewhere(own: str, near: str, terms: set, names: frozenset, telling: frozenset) -> bool:
    if words(near) & (telling or names):
        return False
    if len({_norm(w) for w in _WORD.findall(own)} & terms - {_norm(n) for n in _COUNTRY}) >= MIN_KEY_TERMS:
        return False
    return any(_norm(m.group(0)) not in _NOBODY and _norm(m.group(0)) not in terms for m in _NAME.finditer(own))


def _quote(s: str, value_at: int, n: int = 170) -> str:
    s = re.sub(r'^.*?"title":"|","url":.*$', lambda m: " " * len(m.group(0)), s, flags=re.S)  # of a link the title only
    s = re.sub(r"[*_`#]+|\]?\(\s*[\w.-]+\.[a-z]{2,}\b[^)]*\)?|[\[\]]", lambda m: " " * len(m.group(0)), s)
    a = max(0, min(value_at - n // 2, len(s) - n))
    t = s[a:a + n]
    t = t if a == 0 else t.split(" ", 1)[-1]
    t = t if a + n >= len(s) else t.rsplit(" ", 1)[0]
    t = re.sub(r"^\s*prediction markets?:\s*|\s*\([^)]*$", "", " ".join(t.split()), flags=re.I)  # a list's label, and a bracket that lost its other half
    return t.strip(" -(;,")


def odds_in(text: str, question: dict) -> tuple[list, list]:
    """(hits, odds about something else) in one piece of text. A hit: {"kind": "betting" | "chance", "value", "quote"}."""
    text = re.sub(r"\bTrader Joe", "Trader_Joe", text)  # a shop, no trader; ``_quote`` takes the mark out again
    text = _WEB_CODE.sub(lambda m: "–" * len(m.group(0)), text)  # not blanks: "U.S. Australia" would look like the end of a sentence
    terms, names, telling = _terms(question)
    whole = " ".join(str(question.get(k) or "") for k in ("text", "resolution_criteria"))
    wording = [n.value for n in find_numbers("\n".join([whole, *map(str, question.get("edge_cases") or [])]))]
    found = {(h["match"], h["value"], h["snippet"]) for h in scan_text(text, terms, wording=wording, pct_question=percent_question(whole))[0] if h["class"] == "odds_pattern"}
    around = lambda n: re.sub(r"\s+", " ", text[max(0, n.start - 110):n.end + 110]).strip()  # noqa: E731 - as the scanner cuts it, to find the place again
    spots = [(n.start, round(n.value, 4)) for n in find_numbers(text) if (n.raw, round(n.value, 4), around(n)) in found] if found else []
    # a market's or bookmaker's number in a sentence that names nobody ("the premier's chance is 82% on Polymarket") counts as well
    spots += [(n.start, round(n.value, 4)) for n in (find_numbers(text) if _BETTING.search(text) else []) if not n.quantity and n.form in ("percent", "range", "cents", "one_in", "words")
              and _priced(text, n.start) and (n.start, round(n.value, 4)) not in spots]
    spots = [(at, v) for at, v in spots if (ODDS_WORDS.search(_block(text, at)) or _BETTING.search(_sentences(text, at)[2])) and not (v in {round(x, 4) for x in wording} and _LIMIT.search(text[max(0, at - 14):at].rstrip("*$ ")) and _asks(text, at))]
    if _BETTING.search(text) or ODDS_WORDS.search(text) or re.search(r"\bforecast\s*:", text, re.I):
        for n in find_numbers(text):
            begin, own, near = _sentences(text, n.start)
            says = _CHANCE.search(own[:n.start - begin]) or not percent_question(whole) and _FORECAST.search(own[:n.start - begin])
            if n.form in ("percent", "range") and says and len({_norm(w) for w in _WORD.findall(near)} & terms) >= MIN_KEY_TERMS and (n.start, round(n.value, 4)) not in spots:
                spots.append((n.start, round(n.value, 4)))
    toks = [(m.start(), _norm(m.group(0))) for m in _WORD.finditer(text)] if _PAYS.search(text) else []
    need = min(MIN_KEY_TERMS, len(terms)) if terms else 1
    shop = bool(_ABOUT_PRICE.search(whole))  # "$8.49" is what the thing costs then, unless a bookmaker is named beside it
    paid = [(m, float(m.group(1))) for m in _DECIMAL.finditer(text) if not (shop and m.group(0).startswith("$") and not _BOOK.search(_sentences(text, m.start())[1]))] if toks else []
    paid += _fractions(text) if toks else []
    for m, x in paid:
        if x <= 1.0:
            continue
        i = max((k for k, (s, _) in enumerate(toks) if s <= m.start()), default=0)
        lo, hi = toks[max(0, i - ODDS_WINDOW)][0], toks[min(len(toks) - 1, i + ODDS_WINDOW)][0]
        if not _PAYS.search(text[lo:hi + 12]):
            continue
        close = {w for _, w in toks[max(0, i - ODDS_WINDOW):i + ODDS_WINDOW + 1]} & terms
        wide = {w for _, w in toks[max(0, i - KEY_WINDOW):i + KEY_WINDOW + 1]} & terms
        if close or len(wide) >= need:
            spots.append((m.start(), round(1 / x, 4)))
    hits, other, done = [], [], set()
    for at, v in sorted(spots):
        begin, own, near = _sentences(text, at)
        q = _quote(own, at - begin)
        if q in done:
            continue
        done.add(q)
        h = {"kind": "betting" if _BETTING.search(near) else "chance", "value": v, "quote": q, "_own": bool(_BETTING.search(own))}
        (other if _elsewhere(own, near, terms, names, telling) else hits).append(h)
    hits.sort(key=lambda h: (not h["_own"], h["kind"] != "betting"))  # the clearest first: the page quotes it
    return [{k: v for k, v in h.items() if k != "_own"} for h in hits], [{k: v for k, v in h.items() if k != "_own"} for h in other]


def scan(transcript: Optional[str], question: dict) -> dict:
    """{"scanned", "hits", "other"} of one step. Without a transcript nothing was checked, and ``scanned`` says so."""
    if not transcript or not Path(transcript).is_file():
        return {"scanned": False, "hits": [], "other": []}
    hits, other = [], []
    for tr in read_transcript(Path(transcript)):
        if tr.is_error or not tr.text or not tr.answered:
            continue
        a, b = odds_in(_prepare(tr.tool, tr.input, tr.text), question)
        hits += [{**h, "tool": tr.tool} for h in a]
        other += [{**h, "tool": tr.tool} for h in b]
    return {"scanned": True, "hits": sorted(hits, key=lambda h: (h["kind"] != "betting", not _BETTING.search(h["quote"])))[:6], "other": other[:6]}


AGAIN = """

One more thing. A first try at this task was thrown away, because its web search brought up betting odds or somebody's published chance for this very question. Search only for \
reports of what happened and what was said: no words such as odds, chance, betting, bookmaker, prediction market, forecast, favourite or "who will win" in a search. If such a \
number turns up all the same, leave it out and rely on nothing that repeats it."""


def _readable(quote: str) -> str:
    """A stored quote as a person can read it: without the label of a list ("signal: ..."), and with "..." where it was cut off."""
    q = re.sub(r"^\s*[a-z_ ]{3,24}:\s+(?=[A-Z])", "", quote).strip().rstrip(".")
    return q + "…" if re.search(r"(?:\b(?:a|an|the|of|to|in|on|at|and|or|is|was|with|for|by|not)|,)$|\b(?:a|an|the)\s+[\w-]+$", q) else q


def others_saw(priced: Optional[dict], check: Optional[dict]) -> dict:
    """The check ``answer_hidden`` when the run shown saw nothing, but another one behind the middle answer did; else nothing to change."""
    if not priced or not (check or {}).get("ok"):
        return {}
    return {"answer_hidden": {**check, "ok": False, "fatal": False, "detail": f"another run behind this forecast was shown odds or a published chance on the question: \"{priced['quote']}\""}}


def told(seen: Optional[dict]) -> Optional[str]:
    """What the page says at the top. ``seen``: {"kind", "quote", "where": "shown" | "other" | "count", "votes", "of"}."""
    if not seen:
        return None
    from .explain import _count
    what = "betting odds" if seen["kind"] == "betting" else "a chance that somebody else had published"
    n, of = seen.get("votes") or 1, seen.get("of") or 1
    if seen["where"] == "count":
        who = "While it looked for past cases, the AI model"
    elif of > 1 and seen["where"] == "other":
        who = f"{'One' if n == 1 else _count(n)} of the {_count(of).lower()} runs behind this forecast, though not the one shown here,"
    elif of > 1:
        who = f"{'The run shown here' if n == 1 else _count(n) + ' of the ' + _count(of).lower() + ' runs behind this forecast, including the one shown here,'}"
    else:
        who = "This run"
    quote = f": “{_readable(seen['quote'])}”" if seen.get("quote") else ""
    return (f"{who} came across {what} on this question, or on one very close to it, while searching the web{quote}. The model was told to leave such numbers out, but nobody can check "
            "whether it did. So do not take this forecast as independent of what people bet.")
