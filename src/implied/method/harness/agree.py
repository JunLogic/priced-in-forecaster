"""harness-v0.4.7: do the words agree with the numbers?

Ten questions run with the local model on 23 December showed three faults that no check caught: numbers and ids copied from the answer template, a reason
that said "moving the forecast downward" beside a push up, and a headline sentence ("a new exercise is likely") beside 31%. This module holds the checks.
All of them prefer missing a case to a false alarm: they read only clear phrases, and say nothing about a sentence with a negation, a condition or both directions.

* ``left_over``: text of the answer template that was not filled in;
* ``push_in``: the direction in which a sentence says that the forecast moves; ``item_conflict``: the same against the item's number and its ``towards``;
* ``side_in``: which answer a sentence calls likely; ``because_conflict``: the same against the finished number;
* ``because_prompt`` / ``because_errors`` / ``code_because``: the main reason, asked again when the number is known, checked, and written by code if it still does not fit.
  No number ever changes because of it.
"""

from __future__ import annotations

import re
from typing import Optional

from ..arithmetic import logit
from .find import _COUNTRY, words
from .sentences import number_errors, timing_errors, voice_errors

__all__ = ["left_over", "wording_near", "push_in", "item_conflict", "side_in", "because_conflict", "because_prompt", "because_errors", "code_because", "BECAUSE_SCHEMA"]

_LEFT = re.compile(r"<[^<>]{3,}>|^\W*(?:\.\.\.|…)\W*$")


def left_over(text) -> bool:
    """The template's own words, or its dots, instead of an answer."""
    return bool(_LEFT.search(str(text or "")))


# ------------------------------------------------------------------ which way a sentence says that the forecast moves
_YN = r"[\"'“‘]?(?P<yn>Yes|YES|No|NO)\b[\"'”’]?(?=\s*(?:[.,;:)!]|$|(?:for|on|in|because|as|since|and|but|by|at|here|from)\b))"
_TOWARDS = re.compile(rf"\b(?:towards?|points?\s+to|pointing\s+to|favou?r(?:s|ing)?|argu(?:es|ing)\s+for)\s+(?:an?\s+)?{_YN}")
_CHANCE_YN = re.compile(rf"\b(?P<v>rais|increas|lift|boost|lower|reduc|cut|decreas)\w*\s+the\s+(?:chances?|probability|likelihood|odds)\s+of\s+(?:an?\s+)?{_YN}")
_MAKES_YN = re.compile(r"\bmak(?:es?|ing)\s+(?:an?\s+)?[\"'“‘]?(?P<yn>Yes|YES|No|NO)[\"'”’]?\s+(?:a (?:little|bit)\s+|much\s+|slightly\s+|somewhat\s+|even\s+)?(?P<v>more|less)\s+likely\b")
_OURS = r"(?:the|our|this)\s+(?:overall\s+)?(?:forecast|chances?|probability|likelihood|odds|estimate|answer)"
_MOVES = re.compile(rf"\b(?:mov|push|pull|shift|nudg|drag|tilt|bring)\w*\s+{_OURS}\s+(?:(?:a|little|bit|further|slightly|somewhat|even|clearly|strongly|sharply)\s+){{0,3}}"
                    r"(?P<d>up|upwards?|higher|down|downwards?|lower)\b", re.I)
_CHANGES = re.compile(r"\b(?P<v>rais|increas|lift|boost|lower|reduc|decreas)\w*\s+(?:our\s+(?:forecast|estimate)|(?:the|our)\s+(?:chances?|probability|likelihood))\s*(?=[.,;]|$)", re.I)
_LIKELY_THAT = re.compile(r"(?:\b(?P<v>more|less)\s+likely\s+that|\b(?P<w>rais|increas|lift|boost|lower|reduc|decreas)\w*\s+the\s+(?:chances?|probability|likelihood)\s+(?:that|of))\s+(?P<tail>[^.,;:]+)", re.I)
_UNSURE = re.compile(r"\b(?:not|never|cannot|without|rather than|instead of|if|unless|until|had|hardly|barely|fail\w*|from|otherwise|could|might|may|although|though|but|while|despite|"
                     r"offsets?|offsetting|counter\w*|however|whether)\b|n['’]t\b", re.I)
_UP = ("rais", "increas", "lift", "boost", "more", "up", "high")
_NEG = re.compile(r"\b(?:not|never|no|without|nobody|none|neither|cannot|fail\w*|avoid\w*|unlikely|other than|except|besides)\b|n['’]t\b", re.I)
# if one of these is in the question and not in the phrase, the phrase can mean the opposite ("a ban is likely" when the question asks whether the ban ends)
_TURNS = re.compile(r"\b(?:ends?|stops?|lifts?|leaves?|loses?|removes?|revokes?|withdraws?|cancels?|drops?|delays?|suspends?|rejects?|blocks?|repeals?|resigns?|closes?|quits?|out|below|"
                    r"above|under|over|less|fewer|most|exceeds?|falls?|rises?|miss(?:es)?|reverses?|overturns?|breaks?|refuses?|declines?|expires?)\b", re.I)
_DATES = re.compile(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|20\d\d|deadline|end of|by the end)\b", re.I)
_EMPTY = frozenset("""will would the and that this for with from its their his her has have had are was were been being get gets into about more most another any all such time date day days year years month
months question answer yes likely unlikely chance likelihood probability before after during between officially formally still""".split())


def _stems(text: str) -> frozenset:
    t = _DATES.sub(" ", str(text or ""))
    out = {w for w in words(t) if w not in _EMPTY and not (len(w) > 4 and w.endswith("ly"))}
    return frozenset(w if w in _COUNTRY else w[:5] for w in out)


def _asks(phrase: str, question: str, share: float) -> bool:
    """Whether ``phrase`` says what the question asks, close enough to carry its direction. No if either holds a negation."""
    if _NEG.search(question) or _NEG.search(phrase):
        return False
    p, q = _stems(phrase), _stems(question)
    hit = {w for w in p & q if w not in _COUNTRY}
    turns = lambda t: {m.group(0).lower().rstrip("s") for m in _TURNS.finditer(_DATES.sub(" ", t))}  # noqa: E731
    return len(hit) + len(turns(phrase)) >= 2 and len(p & q) >= share * len(p) and turns(phrase) == turns(question)


_NAMES = re.compile(r"\b[A-Z][\w'’.-]+(?:\s+(?:(?:of|the|de|van|von|bin|al)\s+)?[A-Z][\w'’.-]+)+")
_OTHER = re.compile(r"\b(?:rivals?|opponents?|challengers?|another|other|others|successors?|replacements?|new)\b", re.I)
_LATE = re.compile(r"\b(?:after|past|beyond|later than)\s+(?:the|that|our|this)\s+(?:deadline|date)\b|\btoo late\b|\bonly (?:in|by|after)\b", re.I)


def _foreign(phrase: str, question: str) -> bool:
    """Whether a phrase names somebody, a number or "another" that the question does not have: then it may be about something else, however alike the words are."""
    have = {w.lower()[:5] for w in re.findall(r"[^\W\d_]+", question)}
    names = [w for w in re.findall(r"\b[A-Z][^\W\d_]{2,}", phrase) if w.lower() not in _SMALL and not w.isupper() and not _DATES.fullmatch(w)]  # an acronym is often the question's own name, cut short
    return any(w.lower()[:5] not in have for w in names) or bool(set(re.findall(r"\d+", phrase)) - set(re.findall(r"\d+", question))) \
        or any(m.group(0).lower()[:5] not in have for m in _OTHER.finditer(phrase))


_BODIES = frozenset("congress parliament senate president government court courts fed inflation gdp unemployment republicans democrats labor labour conservatives voters scientists researchers any anyone someone there".split())
_SMALL = frozenset("the this that these those his her its their our there here yes and but for with both each all more most some such one two three many".split())


def wording_near(question: str, market: str) -> bool:
    """Whether a market's own words cover at least a third of what the question asks (countries and dates aside). A market that the model calls the same question is hidden
    either way; it is shown as "what the market says" only if this holds. A copied id once put "Trump visits China" beside a question about a beef quota.
    ``market``: its title only, because long rules hold every word. A title that names somebody whom the question does not name is about something else. When in doubt no
    comparison is shown; that costs a reader one line, and a wrong one would mislead."""
    have = {w.lower()[:5] for w in re.findall(r"[^\W\d_]+", question)}
    title = re.sub(r"^\s*(?:Will|Does|Is|Are|Who|What|Which|When|Has|Did)\s+(?:the\s+)?", "", market)
    if re.match(r"[A-Z][a-z]{2,}\s+[a-z]", title) and (w := title.split()[0]).lower()[:5] not in have and w.lower() not in _COUNTRY and w.lower() not in _BODIES and not (words(w) & _COUNTRY):
        return False  # a surname alone, as the one who acts: "Will Trump visit China"
    for m in _NAMES.finditer(title):
        if not any(w.lower()[:5] in have or w.lower() in _COUNTRY for w in re.findall(r"[^\W\d_]{2,}", m.group(0)) if w.lower() not in _SMALL and w.lower() not in ("of", "de")):
            return False
    q = {w for w in _stems(question) if w not in _COUNTRY}
    return bool(q) and len(q & _stems(market)) >= len(q) / 3


def push_in(sentence: Optional[str], question: str = "", fact: bool = False) -> tuple[int, str]:
    """(+1 towards Yes, -1 towards No or 0, the words that say so). ``fact``: the sentence reports what happened ("the bank moved the forecast down"), so only "towards No" counts."""
    s = " ".join(str(sentence or "").split())
    got = []

    def add(m, sign: int) -> None:
        clause = re.split(r"[.;]", s[:m.start()])[-1]
        after = re.split(r"[.;]", s[m.end():])[0]
        got.append((0 if _UNSURE.search(clause) or re.search(r"\b(?:rival|opponent|another|other)\b", after, re.I) else sign, m.group(0)))  # one phrase that is not plain makes the whole sentence unclear
    up = lambda v: 1 if v.lower().startswith(_UP) else -1  # noqa: E731
    yes = lambda m: 1 if m["yn"].lower() == "yes" else -1  # noqa: E731
    for m in _TOWARDS.finditer(s):
        add(m, yes(m))
    if not fact:
        for rx in (_CHANCE_YN, _MAKES_YN):
            for m in rx.finditer(s):
                add(m, yes(m) * up(m["v"]))
        if not re.search(r"\b(?:forecast|estimate|probability|odds)\b", question, re.I):  # a question about somebody's forecast
            for m in _MOVES.finditer(s):
                if not re.search(r"\b(?:has|have|had|bank|agency|ministry|analysts?|economists?)\b[^.;]*$", s[:m.start()], re.I):  # somebody else's estimate
                    add(m, up(m["d"]))
            for m in _CHANGES.finditer(s):
                add(m, up(m["v"]))
        for m in _LIKELY_THAT.finditer(s):
            if question and _asks(m["tail"], question, 1.0) and len(_stems(m["tail"])) >= 0.6 * len(_stems(question)):
                add(m, up(m["v"] or m["w"]))
    signs = {x for x, _ in got}
    return got[0] if len(signs) == 1 else (0, "")


def item_conflict(it: dict, lr: float, question: str = "") -> Optional[str]:
    """What is wrong if an item's words, or its ``towards``, go against its number; else None."""
    if not lr:
        return None
    sign, goes = (1, "up") if lr > 0 else (-1, "down")
    t = str(it.get("towards") or "").strip().lower()
    if t in ("yes", "no") and (1 if t == "yes" else -1) != sign:
        return f"'towards' says {t.capitalize()}, but log_lr {lr:g} moves the forecast {goes}"
    if t == "neither":
        return f"'towards' says neither, but log_lr {lr:g} moves the forecast {goes}"
    said = [(f, *push_in(it.get(f), question, fact=f == "learned")) for f in ("why", "learned")]
    said = [x for x in said if x[1]]
    if len({x[1] for x in said}) == 1 and said[0][1] != sign:
        return f"'{said[0][0]}' says \"{said[0][2]}\", but log_lr {lr:g} moves the forecast {goes}"
    return None


# ------------------------------------------------------------------ which answer a sentence calls likely
_CUT = re.compile(r"\b(?:suggest(?:s|ing)?|indicat(?:es?|ing)|show(?:s|ing)?|mean(?:s|ing)?|imply|implies|so|therefore|because|and|that|think|expect)\b(?:\s+that\b)?|[,;:.]", re.I)
_STOP = re.compile(r"\b(?:due to|because|given|since|as|thanks to|despite|although|but|and|while|unless|if)\b|[,;:.]", re.I)
_ADV = r"(?:(?:very|quite|highly|most|still|now|therefore|rather|fairly)\s+)?"
_IS = re.compile(rf"\b(?:is|are|remains?|looks?|seems?|appears?)\s+(?P<not>not\s+)?{_ADV}(?P<l>likely|unlikely|probable|improbable)\b", re.I)
_WILL = re.compile(r"\bwill\s+(?P<not>not\s+|never\s+)?(?:(?:very\s+)?(?P<l>likely|probably|almost certainly|certainly)\s+)?(?P<n2>not\s+)?(?=\w)", re.I)
_CHANCE = re.compile(r"\b(?P<l>high|strong|good|low|small|slim|little)\s+(?:likelihood|chance|probability)\s+(?:of|that)\s+", re.I)
_ASIDE = re.compile(r"\b(?:whether|if|unless|until|would|could|might|although|though|despite|not enough|too|when|once|even)\b", re.I)
_YET = re.compile(r"\b(?:but|although|though|however|yet|except|unless|only|if|once)\b", re.I)


def side_in(sentence: Optional[str], question: str) -> tuple[int, str]:
    """(+1: the sentence calls a Yes likely, -1: a No, 0: neither or unclear; the words)."""
    s = " ".join(str(sentence or "").split())
    if _LATE.search(s):
        return 0, ""
    sign, said = push_in(s, question, fact=True)
    got = [(sign, said)] if sign else []
    for rx in (_IS, _WILL, _CHANCE):
        for m in rx.finditer(s):
            before = re.split(r"[.;]", s[:m.start()])[-1]
            if _ASIDE.search(before) or _YET.search(s[m.end():]):  # "he will probably still lead, but it is far from clear that his party wins"
                continue
            head = "" if rx is _CHANCE else _CUT.split(before)[-1]
            tail = _STOP.split(s[m.end():])[0]
            pos = 1
            if rx is _CHANCE:
                pos = 1 if m["l"].lower() in ("high", "strong", "good") else -1
            elif (m["l"] or "").lower() in ("unlikely", "improbable"):
                pos = -1
            if rx is not _CHANCE and (m["not"] or (rx is _WILL and m["n2"])):
                pos = -pos
            if _asks(f"{head} {tail}", question, 0.6) and not _foreign(f"{head} {tail}", question):
                got.append((pos, f"{head.strip()} {m.group(0).strip()} {tail.strip()}".strip()))
    return got[0] if len({x for x, _ in got}) == 1 else (0, "")


def because_conflict(because: Optional[str], q: float, question: str) -> Optional[str]:
    side, said = side_in(because, question)
    if side and side != (1 if q >= 0.5 else -1):
        return f"the main reason says \"{said}\", but the answer is on the side of {'Yes' if q >= 0.5 else 'No'}"
    return None


# ------------------------------------------------------------------ the main reason, once the number is known
BECAUSE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer_leans", "because"],
                  "properties": {"answer_leans": {"type": "string", "enum": ["Yes", "No"]}, "because": {"type": "string"}}}
_BECAUSE = """A forecast is finished. Its number is fixed and is not your concern. Write the ONE sentence that stands at the top of its page: the main reason for the answer.

The question: {question}
The answer: {other} is less likely than {side}{close}. So the sentence has to explain why {side} is the likelier answer.
Where the forecast started, before any evidence: {start}
{steps}

Rules:
- Explain {side}. {hint}
- One plain sentence of at most 35 words, for a reader who knows nothing about this project. Say "we", never "I". No percentage, no chance in numbers.
- Use only what stands above. Do not add facts.

Answer with one JSON object and nothing else:
{{"answer_leans": "<Yes or No, as given above>", "because": "<the sentence>"}}"""


def _start_side(rec: dict) -> float:
    """Where the whole forecast stood before any evidence."""
    v = (rec.get("updates") or {}).get("prior")
    if v is None:
        v = rec["decomposition"]["sub_questions"][0]["start"]["p"]
    return float(v)


def _steps(rec: dict, k: int = 4) -> list:
    on = [e for e in rec["evidence"] if e["enabled"] and e["log_lr"]]
    return sorted(on, key=lambda e: -abs(e["log_lr"]))[:k]


def _start_words(rec: dict) -> str:
    """The start in words: which way it leaned and what it was."""
    subs, p = rec["decomposition"]["sub_questions"], _start_side(rec)
    lean = "it stood close to the middle" if _middle(p) else "it leaned towards " + ("Yes" if p >= 0.5 else "No") + (", but only just" if abs(p - 0.5) < 0.05 else "")
    if len(subs) > 1:
        what = "several things have to happen one after the other" if rec["decomposition"]["formula"] == "product" else "there are several ways to a Yes"
        return f"{what} ({'; '.join(s['name'] for s in subs)}). Taken together, {lean}."
    kind = subs[0]["start"]["kind"]
    what = {"market": "the price of a market close to this question", "history": "how often this happened in the past"}.get(kind, "how similar questions ended in the past")
    return f"{what}; {lean}."


def because_prompt(rec: dict) -> str:
    q, st = float(rec["q"]), _steps(rec)
    side, other = ("Yes", "No") if q >= 0.5 else ("No", "Yes")
    lines = [f"- towards {'Yes' if e['log_lr'] > 0 else 'No'}: {e.get('name') or ''}. {e.get('learned') or e['claim']}" for e in st]
    steps = "The biggest steps after that:\n" + "\n".join(lines) if lines else "Nothing that we found moved it from there."
    against = not st or _moved(rec) * (1 if q >= 0.5 else -1) <= 0.05
    hint = f"What we found does not lead to {side} by itself, so the starting point is the main reason: say that, and that what we found is not enough to change it." if against else \
        f"Name what counts most for {side}."
    return _BECAUSE.format(question=rec["question"]["text"], side=side, other=other, close=", though not by much" if abs(q - 0.5) < 0.1 else "", start=_start_words(rec), steps=steps, hint=hint)


def because_errors(raw, rec: dict, texts=(), denied=()) -> tuple[str, list]:
    """(the sentence, what is wrong with it)."""
    s = " ".join(str((raw or {}).get("because") or "").split()) if isinstance(raw, dict) else ""
    if not s:
        return "", ["no sentence"]
    q = float(rec["q"])
    errs = []
    if raw.get("answer_leans") != ("Yes" if q >= 0.5 else "No"):
        errs.append("it explains the other answer")
    if left_over(s):
        errs.append("the template was not filled in")
    if len(s.split()) > 45 or s[-1] not in ".!”\"":
        errs.append("not one short sentence")
    if any(t in s for t in denied):
        errs.append("it names a hidden market")
    if c := because_conflict(s, q, rec["question"]["text"]):
        errs.append(c)
    claims = [rec["question"]["text"], *[e["claim"] for e in _steps(rec)], *texts]
    return s, errs + number_errors("because", s, claims) + timing_errors("because", s) + voice_errors("because", s)


def _middle(p: float) -> bool:
    """Neither answer is clearly likelier."""
    return abs(p - 0.5) < 0.02


def _moved(rec: dict) -> float:
    """How far the whole answer moved, in log-odds. Not the sum of the steps: in a chain a strong step of one link can weigh less than a weaker one of another."""
    return logit(float(rec["q"])) - logit(_start_side(rec))


def code_because(rec: dict) -> str:
    """An honest main reason that code can stand behind, from the start, the way the answer moved, and the answer."""
    q, p, st, move = float(rec["q"]), _start_side(rec), _steps(rec), _moved(rec)
    name = lambda up: "Yes" if up else "No"  # noqa: E731
    subs, lean = rec["decomposition"]["sub_questions"], name(p > 0.5)
    if len(subs) > 1:
        how = "about as likely as not" if _middle(p) else "more likely than not" if p > 0.5 else "less likely than not"
        first = ("Several things have to happen for a Yes, and at the start they were together " if rec["decomposition"]["formula"] == "product" else
                 "There are several ways to a Yes, and at the start they were together ") + how
    elif subs[0]["start"].get("without"):
        first = "What the same actor did before and how other cases ended, taken together, " + ("stand close to the middle" if _middle(p) else f"lean towards {lean}")
    elif subs[0]["start"]["kind"] == "market":
        first = "A market close to this question " + ("stands close to the middle" if _middle(p) else f"leans towards {lean}")
    elif _middle(p):
        first = "Questions like this end in Yes about as often as in No"
    else:
        first = f"Questions like this {'usually end' if abs(p - 0.5) > 0.15 else 'end a little more often'} in {lean}" + ("" if abs(p - 0.5) > 0.15 else f" than in {name(p < 0.5)}")
    if abs(move) < 0.15:
        if max((abs(e["log_lr"]) for e in st), default=0.0) >= 0.4:
            both = "pulls in both directions and " if len({e["log_lr"] > 0 for e in st}) == 2 else ""
            return first + f"; what we found {both}changes that very little."
        return first + ", and we found little that changes that."
    goes = name(move > 0)
    if _middle(q):
        return first + f"; what we found makes {goes} more likely, and that brings the answer close to the middle."
    if _middle(p):
        return first + f"; what we found makes {goes} the likelier answer."
    if (p > 0.5) != (q > 0.5):
        top = next((e for e in st if (e["log_lr"] > 0) == (q > 0.5) and e.get("name")), None)
        return f"What we found points to {goes}, although we started nearer to {name(q < 0.5)}." + (f" It counts most here: {top['name'].rstrip('.')}." if top else "")
    if goes == name(q > 0.5):
        return first + ", and what we found points the same way."
    size = "a little " if abs(move) < 0.6 else "" if abs(move) < 1.2 else "much "
    return first + f"; what we found makes {goes} {size}more likely, but not enough to change that."
