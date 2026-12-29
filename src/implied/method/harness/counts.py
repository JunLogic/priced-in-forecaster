"""harness-v0.4, a step of its own before the judge: a COUNT of past cases from a page, where a part has only a weak start.

A rate over three months says little about two years, and the broad category says little about anything. For such parts the model looks
for a class of past cases that fits (same kind of actor, same kind of event, about as much time) on a page that can be cited. It has seen no
price and no starting number when it does this. The count comes before the judgement, so the strengths are set for the start that is used.

**The model reads, code counts and checks** (``check``):

* it lists the cases with how each ended, and code adds them up; or the page itself states the two numbers;
* code opens the page and looks for the cases (or the two numbers) in its text. If the page cannot be opened, the count is used but called
  weak. Whether a listed case really ended as the model says is NOT checked by code: the report lists the cases, so a reader can;
* the sentence for the reader has to be a normal sentence with both numbers in it.

A count that fails goes back once with the reasons; after that the part keeps its weak start, and the page tells the reader what was refused and why (``refused``).

**The subject's own record** (harness-v0.4.13, ``check_own``, docs/method/OWN_RECORD.md): when the same actor has done the same thing several times, the model gives the dates of the
acts and code cuts the time into periods as long as the time that is left. Such a record is never firm and gets half of the say.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from datetime import date, timedelta
from typing import Callable, Optional, Sequence

from ..l1 import normalise_url
from ..runners.denylist import denied_by
from ..schema import parse_utc, parse_when
from ..signals import base_rate as BR
from .quality import source_name
from .sentences import chances_in, sentence_shape

__all__ = ["MIN_CASES", "FIRM_CASES", "needs_count", "COUNT_SCHEMA", "count_prompt", "check", "check_own", "apply", "open_page"]

MIN_CASES, FIRM_CASES = 5, 10
SHARE_FOUND = 0.8     # this share of the listed cases must be findable on the pages that the model opened
MAX_MORE_PAGES = 7    # pages besides the cited one that code opens to look for the cases
MAX_CASES = 60

_S = {"type": "string"}
_CASE = {"type": "object", "additionalProperties": False, "required": ["case", "yes", "how_it_ended"],
         "properties": {"case": _S, "yes": {"type": "boolean"}, "how_it_ended": _S}}
_COUNT = {"type": "object", "additionalProperties": False,
          "required": ["part", "rule", "sentence", "cases", "k", "n", "outcomes_from", "source_url", "published_at"],
          "properties": {"part": _S, "rule": _S, "sentence": _S, "cases": {"type": "array", "items": _CASE, "maxItems": MAX_CASES},
                         "k": {"type": "integer"}, "n": {"type": "integer"}, "outcomes_from": {"type": "string", "enum": ["page", "memory"]}, "source_url": _S, "published_at": _S}}
_ACT = {"type": "object", "additionalProperties": False, "required": ["date", "what"], "properties": {"date": _S, "what": _S}}
_OWN = {"type": "object", "additionalProperties": False, "required": ["part", "act", "since", "since_is", "since_why", "acts", "source_url", "published_at"],
        "properties": {"part": _S, "act": _S, "since": _S, "since_is": {"type": "string", "enum": ["list begins", "older dates are background", "actor began"]}, "since_why": _S, "acts": {"type": "array", "items": _ACT, "maxItems": MAX_CASES}, "source_url": _S, "published_at": _S}}
COUNT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["counts", "own_records", "none_found"],
                "properties": {"counts": {"type": "array", "items": _COUNT, "maxItems": 4}, "own_records": {"type": "array", "items": _OWN, "maxItems": 4}, "none_found": _S}}

BODY = """You are looking for one kind of number for a forecast: how often did something like this happen before? You have not seen any price or \
estimate, and you should not give one.

{parts}

For each part above, find a class of past cases and count it from a web page.

Choosing the class:
- The same kind of actor and the same kind of event. It must cover about as long a time as this part has left ({left}). If the part runs until \
the next election or the end of a term, count whole terms, not months.
- Cases for which the question was simply there, not cases that people asked about because something was already going wrong. Example: to judge \
whether a prime minister will still lead the party at the next election, count ALL terms since some year, and in how many the prime \
minister who began the term led the party into the next election.
- Every case is another actor, decision or term. The years in which one single thing did not happen are ONE case, not many: "the lease was not ended in 2016, in 2017, \
in 2018 ..." is no count, and neither are months or years of one figure. Then widen the class ("foreign-owned ports or utilities that a government said it would take back, and whether it took a formal step within about that time") or \
leave the part out. What the actor of the question itself did before goes into "own_records" (below), never into "counts".
- If the part asks whether an announced plan or a promise is carried out by a date, count announced plans or promises of that kind, and how many were carried out, or on time: \
this government's election promises, defence projects, openings of infrastructure. Audit offices, parliaments, universities and promise trackers publish lists and numbers like that.
- Fix the rule first (which country or countries, since when, what counts as yes), then count every case that meets it. Do not leave out any and do not \
move the starting year to get a nicer number. At least {n} cases; {firm} or more is better. A wider class (several similar countries) is \
better than four cases.

Counting:
- Search, then open the page and read it. A list, a table or an official record is best. Count from the page, never from memory.
- "cases": every case, with a name and a year as the page writes them ("Gorton 1968"), whether it ended the way that makes THIS part YES, and \
in a few words how it ended. The program adds them up, so k and n are what your list gives.
- If the page itself states the two numbers ("52 of 66 promises were kept"), leave "cases" empty and give k and n from the page.
- "outcomes_from": "page" if a page that you opened says how the cases ended, "memory" if it only lists the cases and you know the outcomes yourself. Such a count is allowed, but \
it counts for less, so look for a page with the outcomes first.
- "source_url": the page you opened. "published_at": its date (YYYY-MM-DD), "" if it shows none.
- If no page gives an honest count for a part, leave the part out and say in "none_found" what you looked for. A forced count is worse than none.

The subject's own record ("own_records"), besides the count above:
- Only if the SAME actor has already done the SAME thing, at least twice, and could do it again at any time: a government that held such exercises before, a leader who met the \
other one before, an agency that issued such orders before. Each act must be one that would have made this part YES if it had come within the time that is left.
- Not for something that never happened or happened once, not for a state that simply goes on (still in office, a lease still running), and not for figures, votes or meetings that come on fixed \
days. Then leave "own_records" empty. Most questions have none.
- "act": what the actor did, as a short clause in the past tense that starts with its name, without a full stop: "Canada closed its border".
- "acts": the date (YYYY-MM-DD, or YYYY-MM if the page gives only the month) and a few words for EVERY such act since "since", also those that make the record look less regular. Take the dates from the page; \
the program opens it and looks for them.
- "since": the day on which your page's list begins, also if the first years hold no such act ("since_is": "list begins"). Not the first act, and not the year in which it started again or in which things \
became as they are now: quiet years belong to the record. Only if the actor itself was not there yet (the leader had not taken office, the agency did not exist), begin on the day it began ("since_is": \
"actor began"). The program looks for that year on the pages that you opened, and for older dates on the cited page. If it holds older dates that are about something else (history, another list), say \
"older dates are background". "since_why": how one can see that, in a few words.
- The program makes the periods itself and counts in how many of them the act happened. It gives such a record only half of the say, so the count of other cases above still matters.

Writing: "rule" says what was counted. "sentence" is what the reader sees: one ordinary sentence that holds both numbers, for example \
"Of the 29 terms since 1949, 20 ended with the same prime minister still leading the party." No brackets, no colon, no title of a table. For 0 write "none".

Do not look at prediction markets, betting odds or forecasting sites. Everything is as of {as_of}. Answer with one JSON object and nothing else:
{{"counts": [{{"part": "<part id>", "rule": "<what was counted>", "sentence": "<one sentence with both numbers>", "cases": [{{"case": "<name and year>", "yes": <true or false>, "how_it_ended": "<a few words>"}}],
  "k": <whole number>, "n": <whole number>, "outcomes_from": "<page or memory>", "source_url": "<address of the page>", "published_at": "<YYYY-MM-DD, or empty>"}}],
  "own_records": [{{"part": "<part id>", "act": "<who did what>", "since": "<YYYY-MM-DD>", "since_is": "<list begins, older dates are background or actor began>", "since_why": "<a few words>", "acts": [{{"date": "<YYYY-MM-DD>", "what": "<a few words>"}}],
  "source_url": "<address of the page>", "published_at": "<YYYY-MM-DD, or empty>"}}], "none_found": "<what you looked for, or empty>"}}"""


def needs_count(pack: dict) -> list:
    """The parts whose start is weak for want of comparable cases (a thin market is weak too, but a price is not replaced by history)."""
    return [p for p in pack["parts"] if p["start"]["weak"] and p["start"]["kind"] in ("category", "same_kind")]


def count_prompt(pack: dict, left: str) -> str:
    q = pack["question"]
    parts = [{k: p[k] for k in ("id", "name", "question", "given") if p.get(k)} for p in needs_count(pack)]
    head = {"the whole question": q["text"], "deadline": q["deadline"], "parts that need a count": parts}
    return BODY.format(parts=json.dumps(head, ensure_ascii=False, indent=1), left=left, n=MIN_CASES, firm=FIRM_CASES, as_of=pack["as_of"])


# ------------------------------------------------------------------ checking
def open_page(url: str) -> Optional[str]:
    """The page's text as code sees it, or None (blocked, a PDF, a page made by scripts)."""
    from ..runners.local import fetch_url
    try:
        t = fetch_url(url, "hidden_price", timeout=20)
    except Exception:  # noqa: BLE001 - whatever goes wrong, the count is then unchecked and says so
        return None
    return t if len(t) > 400 else None


_NUM_WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def _says(text: str, x: int) -> bool:
    if re.search(rf"(?<![\d.,]){x:,}(?![\d%]|[.,]\d)|(?<![\d.,]){x}(?![\d%]|[.,]\d)", text):
        return True
    return x < len(_NUM_WORDS) and bool(re.search(rf"\b{_NUM_WORDS[x]}\b", text, re.I)) or x == 0 and bool(re.search(r"\b(?:none|no|never)\b", text, re.I))


def _together(page: str, a: int, b: int, span: int = 250) -> bool:
    return any(_says(page[max(0, m.start() - span):m.end() + span], a) for m in re.finditer(rf"(?<![\d.,]){b:,}(?![\d%])|(?<![\d.,]){b}(?![\d%])", page))


_DATES = re.compile(r"\b(?:\d+|jan\w*|feb\w*|mar\w*|apr\w*|may|june?|july?|aug\w*|sep\w*|oct\w*|nov\w*|dec\w*|to|until|from|and|the|year|month|period|term|quarter|first|second|third|fourth|half)\b|[^\w\s]", re.I)


def _name(case: str) -> str:
    """A case without its dates: "October 2015 to October 2016" has no name, "Hawke 1983" and "Hawke 1984" share one."""
    return " ".join(_DATES.sub(" ", case).lower().split())


def _on_page(case: str, page: str) -> bool:
    """The telling words of a case (names; else its year) are in the page's text."""
    names = [w for w in re.findall(r"[^\W\d_][\w'’-]{2,}", case) if w[0].isupper() and w.lower() not in ("the", "and", "term", "government", "election")]
    years = re.findall(r"\b(?:1[89]|20)\d\d\b", case)
    if names:
        return sum(w in page for w in names) >= (len(names) + 1) // 2
    return bool(years) and all(y in page for y in years)


def _cut(s: str, n: int = 700) -> str:
    """At most ``n`` characters, ending with a whole sentence where there is one."""
    if len(s) <= n:
        return s
    i = s.rfind(". ", 0, n)
    return s[:i + 1] if i > n // 3 else s[:n].rsplit(" ", 1)[0] + " ..."


def check(c: dict, pack: dict, seen: set, page: Optional[Callable] = None, opened: Sequence[str] = ()) -> tuple[Optional[dict], list]:
    """(start, []) or (None, what is wrong). ``page(url)`` gives the page's text or None; ``seen``: normalised URLs of this run; ``opened``: the pages
    that the model opened. A count can rest on several pages, so the cases are looked for on all of them, and the reader gets the list."""
    errs, want = [], {p["id"]: p for p in needs_count(pack)}
    if not isinstance(c, dict) or c.get("part") not in want:
        return None, [f"count for part {c.get('part') if isinstance(c, dict) else c!r}: no such part needs a count"]
    who, url, cases = f"count for part {c['part']}", str(c.get("source_url") or ""), [x for x in c.get("cases") or [] if isinstance(x, dict) and str(x.get("case") or "").strip()]
    if cases:
        k, n = sum(bool(x.get("yes")) for x in cases), len(cases)
        twice = {x["case"].strip().lower() for x in cases}
        if len(twice) != n:
            errs.append(f"{who}: a case is listed twice")
    else:
        k, n = c.get("k"), c.get("n")
    if not isinstance(k, int) or not isinstance(n, int) or not 0 <= k <= n:
        return None, [f"{who}: k and n must be whole numbers with 0 <= k <= n"]
    if n >= MIN_CASES and cases and len({_name(x["case"]) for x in cases} - {""}) < max(3, n / 6):
        return None, [f"{who}: these are periods of one thing, not separate cases ({cases[0]['case']}; {cases[-1]['case']}; ...). Count different actors, decisions or terms, or "
                      "leave this part out"]
    if n < MIN_CASES:
        return None, [f"{who}: only {n} cases, at least {MIN_CASES} are needed"]
    if normalise_url(url) not in seen:
        return None, [f"{who}: {url[:120]} is not a page that this run found"]
    if denied_by(url, "hidden_price"):
        return None, [f"{who}: a prediction, betting or forecasting site"]
    pub = str(c.get("published_at") or "") or None
    if pub:
        try:
            if parse_when(pub) > parse_utc(pack["as_of"]):
                return None, [f"{who}: the page is dated after the snapshot"]
        except (ValueError, TypeError):
            pub = None
    text, notes, more = (page or open_page)(url), [], []
    if cases:
        for u in [u for u in dict.fromkeys(opened) if normalise_url(u) != normalise_url(url) and not denied_by(u, "hidden_price")][:MAX_MORE_PAGES]:
            t = (page or open_page)(u)
            if t and sum(_on_page(x["case"], t) for x in cases) >= 2:
                more.append(u)
                text = (text or "") + "\n" + t
    if text is None:
        notes.append("Our program could not open the page, so nobody has checked this count.")
    elif cases:
        lost = [x["case"] for x in cases if not _on_page(x["case"], text)]
        if len(lost) > (1 - SHARE_FOUND) * n:
            errs.append(f"{who}: these cases are not on the pages you opened: {', '.join(lost[:6])}. Count only what a page lists, and open the page that lists them")
    elif not (_together(text, k, n) or _together(text, n - k, n)):
        errs.append(f"{who}: the page does not state {k} (or {n - k}) of {n}. List the cases so that the program can count them, or take the numbers of the page")
    s = " ".join(str(c.get("sentence") or "").split())
    errs += [f"{who}: {e}" for e in sentence_shape(s)]
    if not (_says(s, k) and _says(s, n)):
        errs.append(f"{who}: the sentence must hold both numbers, {k} and {n} (that is what your list gives): \"{s}\"")
    other = [x[0] for x in chances_in(s) if not (x[1] == "of" and x[2] == (float(k), float(n))) and not (x[1] == "pct" and abs(x[2] - 100 * k / n) <= 0.51)]
    if other:
        errs.append(f"{who}: the sentence states {', '.join(other)}, which is not the count")
    if errs:
        return None, errs
    if n < FIRM_CASES:
        notes.append(f"There are only {n} past cases.")
    if from_memory(c):
        notes.append(MEMORY)
    lo, hi = BR.wilson(k, n)
    p = (k + 1) / (n + 2)
    from .reason import _pulled
    return {"kind": "history", "p": p, "lo": min(lo, p), "hi": max(hi, p), "weak": bool(notes), "sentence": s + _pulled(k / n, p, n), "said": s,
            "source_label": source_name(url), "source_url": url, "published_at": pub, "n": n, "k": k, "note": " ".join(notes) or None,
            "rule": _cut(" ".join(str(c.get("rule") or "").split())) or None, "pages": more or None,
            "cases": [{"case": " ".join(x["case"].split())[:90], "yes": bool(x.get("yes")), "how": " ".join(str(x.get("how_it_ended") or "").split())[:120]}
                      for x in cases] or None}, []


# ------------------------------------------------------------------ the subject's own record
OWN_WEIGHT = 0.5      # of the start, in log-odds; fixed before any number was seen (docs/method/OWN_RECORD.md)
MIN_ACTS = 2          # separate periods in which the actor did it: once is no record
OWN = "own "          # the key of a record in what a search found, beside the part's id for a count of other cases
_MONTHS = "january february march april may june july august september october november december".split()


def _when(s) -> Optional[tuple]:
    """(day, is the day itself known) of "2024-10-14" or "2024-10" (then its middle)."""
    m = re.fullmatch(r"(\d{4})-(\d\d)(?:-(\d\d))?", str(s or "").strip())
    try:
        return (date(int(m[1]), int(m[2]), int(m[3] or 15)), bool(m[3])) if m else None
    except ValueError:
        return None


_MON = "(?:" + "|".join(dict.fromkeys(f(m[:n]) for m in _MONTHS for n in (9, 4, 3) for f in (str.title, str.upper))) + ")(?![A-Za-z])"  # never "may" the verb
_ORD = r"(?:st|nd|rd|th)?"
_DAY = rf"(?<![\d.,])(?P<d>\d{{1,2}}){_ORD}(?P<more>(?:,\s*\d{{1,2}}){{0,3}}\s*(?:-|–|—|/|to|and|&)\s*\d{{1,2}}{_ORD}(?!\d))?"  # "14", "23-24", "8, 9 and 10"
_YEAR = r"((?:19|20)\d\d)(?!\d)"
_LATER = rf"(?:\s*(?:-|–|—|to|until)\s*(?:\d{{1,2}}\s+(?P<m2>{_MON})|(?P<m3>{_MON})\.?\s+\d{{1,2}}))?"  # "31 March to 2 April 2025": the year stands after the second day
_THEN = r"(?:(?:[^\S\r\n]|[,(-])*(?P<y>(?:19|20)\d\d)(?!\d))?"  # on the same line: the next line can be the heading of another year
_WRITTEN = (re.compile(rf"{_DAY}[\s-]+(?:of\s+)?(?P<m>{_MON})\.?{_LATER}{_THEN}"), re.compile(rf"\b(?P<m>{_MON})\.?\s+{_DAY}(?![\d:]){_LATER}{_THEN}"))
_MONTH_YEAR = re.compile(rf"\b(?P<m>{_MON})\.?,?\s+{_YEAR}")
_DIGITS = re.compile(r"(?<!\d)((?:19|20)\d\d)\s*(?:[-/.]|年)\s*(\d{1,2})(?:\s*(?:[-/.]|月)\s*(\d{1,2}))?(?!\d)"), re.compile(r"(?<![\d/.-])(\d{1,2})[-/.](\d{1,2})[-/.]((?:19|20)\d\d)(?!\d)")


def _dates_on(page: str) -> set:
    """{(year, month, day or None)} of every date that a page writes. A date without a year of its own has the nearest year before it (a heading, or the sentence before)."""
    out, num = set(), lambda m: next(i for i, x in enumerate(_MONTHS, 1) if x[:3] == m[:3].lower())
    years = [(m.start(), int(m[1])) for m in re.finditer(rf"(?<![\d.,$€£]){_YEAR}(?!%)", page)]
    at = [x for x, _ in years]
    for rx in _WRITTEN:
        for m in rx.finditer(page):
            i, later = bisect_right(at, m.start()) - 1, m["m2"] or m["m3"]
            y = int(m["y"]) - (later is not None and num(later) < num(m["m"])) if m["y"] else years[i][1] if i >= 0 else None  # "31 December to 2 January 2026"
            if y:
                days = [int(m["d"]), *(int(x) for x in re.findall(r"\d+", m["more"] or ""))]
                if len(days) == 2 and not re.search(r"and|&", m["more"]):
                    days = range(days[0], days[1] + 1)
                out |= {(y, num(m["m"]), d) for d in days if 1 <= d <= 31}
    out |= {(int(m[2]), num(m["m"]), None) for m in _MONTH_YEAR.finditer(page)}
    out |= {(int(m[1]), int(m[2]), int(m[3]) if m[3] else None) for m in _DIGITS[0].finditer(page)}
    return out | {(int(m[3]), int(x), int(d)) for m in _DIGITS[1].finditer(page) for d, x in ((m[1], m[2]), (m[2], m[1])) if int(x) <= 12}  # 8/4/2023 is read both ways


def _date_there(d: date, exact: bool, page) -> bool:
    """The date stands on the page (its text, or what ``_dates_on`` made of it)."""
    on = _dates_on(page) if isinstance(page, str) else page
    return (d.year, d.month, d.day) in on if exact else any((y, m) == (d.year, d.month) for y, m, _ in on)


def check_own(c: dict, pack: dict, seen: set, page: Optional[Callable] = None, opened: Sequence[str] = ()) -> tuple[Optional[dict], list]:
    """(record, []) or (None, what is wrong). Code cuts the time from the day of the forecast backwards into periods as long as the time that is left, until the day from
    which the page lists the acts. The length is fixed, those without the act are always in the list, and the beginning is the list's or the actor's own (OWN_RECORD.md)."""
    from .explain import day
    from .pack import _days
    from .reason import _span
    if not isinstance(c, dict) or c.get("part") not in {p["id"] for p in needs_count(pack)}:
        return None, [f"own record for part {c.get('part') if isinstance(c, dict) else c!r}: no such part needs one"]
    who, url, act = f"own record for part {c['part']}", str(c.get("source_url") or ""), " ".join(str(c.get("act") or "").split()).rstrip(".")
    act = re.sub(r"^(The|A|An) ", lambda m: m[0].lower(), act)
    acts, since, today = [(_when(x.get("date")), str(x.get("what") or "")) for x in c.get("acts") or [] if isinstance(x, dict)], _when(c.get("since")), parse_utc(pack["as_of"]).date()
    if since is None or any(w is None for w, _ in acts):
        return None, [f"{who}: write every date, and \"since\", as YYYY-MM-DD"]
    if late := [w[0].isoformat() for w, _ in acts if w[0] > today]:
        return None, [f"{who}: {', '.join(late)} is after the day of this forecast"]
    if early := [w[0].isoformat() for w, _ in acts if w[0] < since[0]]:
        return None, [f"{who}: {', '.join(early)} is before \"since\""]
    days = max(1, round(_days(pack["as_of"], pack["question"]["deadline"])))
    n = (today - since[0]).days // days
    ends = [today - timedelta(days=days * i) for i in range(n)]
    rows = [(end - timedelta(days=days - 1), end, [(w, t) for w, t in acts if end - timedelta(days=days) < w[0] <= end]) for end in ends][::-1]
    k = sum(bool(x) for _, _, x in rows)
    if k < MIN_ACTS:
        return None, [f"{who}: it happened in {k} of {n} periods as long as the time that is left ({_span(days)}). Something that never happened or happened once is no record" + (", and acts within one period count once" if len(acts) > 1 else "") + ": leave it out"]
    if n < MIN_CASES:
        return None, [f"{who}: only {n} periods as long as the time that is left ({_span(days)}) fit in since {c['since']}, at least {MIN_CASES} are needed"]
    if min(w[0] for w, _ in acts) - since[0] < timedelta(days=31) and (since[0].month, since[0].day) != (1, 1):
        return None, [f"{who}: \"since\" is the first act itself. Begin where the page begins to list, or on 1 January of a year"]
    if normalise_url(url) not in seen:
        return None, [f"{who}: {url[:120]} is not a page that this run found"]
    if denied_by(url, "hidden_price"):
        return None, [f"{who}: a prediction, betting or forecasting site"]
    pub = _when(c.get("published_at"))
    if pub and pub[0] > today:
        return None, [f"{who}: the page is dated after the snapshot"]
    texts = {u: (page or open_page)(u) for u in [url, *[u for u in dict.fromkeys(opened) if normalise_url(u) != normalise_url(url) and not denied_by(u, "hidden_price")][:MAX_MORE_PAGES]]}
    if texts[url] is None:
        return None, [f"{who}: the program could not open {url[:120]}, so it cannot check the dates. Give a page that it can open"]
    on = {u: _dates_on(t or "") for u, t in texts.items()}
    before = sorted({(y, m) for y, m, _ in on[url] if (y, m) < (since[0].year, since[0].month)})
    began, old = c.get("since_is") == "actor began", len(before) >= MIN_CASES
    if old and c.get("since_is") not in ("actor began", "older dates are background"):
        return None, [f"{who}: the page holds older dates, from {len(before)} months before {c['since']}, the first in {before[0][0]}. If they belong to the list, begin where it begins and give every act since then. If they are about "
                      "something else, say \"older dates are background\"; if the actor itself was not there before, say \"actor began\""]
    named = next((u for u, x in texts.items() if x and re.search(rf"(?<!\d){since[0].year}(?!\d)", x)), None)
    if not (began or named):
        return None, [f"{who}: the year {since[0].year} stands on no page that you opened, so no list begins there. Begin where the list on the page begins"]
    if lost := [w[0].isoformat() for w, _ in acts if not any(_date_there(*w, x) for x in on.values())]:
        return None, [f"{who}: these dates are not on the pages you opened: {', '.join(lost[:8])}. Give the dates as a page writes them, and open that page"]
    s = f"In {k} of the last {n} periods of about {_span(days)}, {act}."
    if errs := [f"{who}: {e}" for e in sentence_shape(s)] + ([f"{who}: \"act\" states a chance"] if chances_in(act) else []) + ([f"{who}: \"act\" has to be a short clause, 3 to 25 words"] if not 3 <= len(act.split()) <= 25 else []):
        return None, errs
    lo, hi = BR.wilson(k, n)
    p = (k + 1) / (n + 2)
    shown = rows if n <= MAX_CASES else [r for r in rows if r[2]]
    say = lambda xs: "; ".join(f"{day(w[0].isoformat()) if w[1] else _MONTHS[w[0].month - 1].title() + ' ' + str(w[0].year)}: {' '.join(t.split())[:80]}" for w, t in sorted(xs, key=lambda x: x[0][0]))  # noqa: E731
    dry = next(i for i, r in enumerate(rows) if r[2])
    first = min(w for w, _ in acts)[0]
    aside = bool(before) and c.get("since_is") == "older dates are background"
    rest, left = [x for x in acts if x[0][0] < rows[0][0]], (rows[0][0] - since[0]).days
    return {"p": p, "lo": min(lo, p), "hi": max(hi, p), "k": k, "n": n, "sentence": s, "source_label": source_name(url), "source_url": url,
            "published_at": pub[0].isoformat() if pub and pub[1] else None,
            "rule": f"Our program cut the time since {day(since[0].isoformat())} into periods as long as the time that this question has left, counting back from {day(today.isoformat())}. "
                    f"A period is a Yes if {act} in it. " + (f"The page also holds older dates, the first from {before[0][0]}. " if before and (old or aside) else "")
                    + (f"The AI model left those out, because they are about something else, and began on {day(since[0].isoformat())}" + (f" with a list on {source_name(named)}" if named != url else "") if aside else
                       f"The record begins on {day(since[0].isoformat())} because {'the actor itself began then' if began else 'the list begins there' if named == url else f'a list on {source_name(named)} begins there'}, says the AI model")
                    + (f": {_cut(_stop_(c.get('since_why')), 250)}" if str(c.get("since_why") or "").strip() else ".")
                    + (f" The first {left} days do not fill a whole period, so they are not counted" + (f", and neither is what happened in them ({_cut(say(rest), 400)})." if rest else ".") if left > 0 else "")
                    + ("" if n <= MAX_CASES else f" Only the {k} of the {n} periods with a Yes are listed."),
            "pages": [u for u, x in on.items() if u != url and (u == named and not began or any(not _date_there(*w, on[url]) and _date_there(*w, x) for w, _ in acts))] or None,
            "quiet": f" The first {dry} of the {n} periods passed before the first act, on {day(first.isoformat())}. If the actor could not do it yet at that time, this record looks too quiet." if dry >= MIN_CASES and not rest else "",
            "cases": [{"case": f"{day(a.isoformat())} to {day(b.isoformat())}", "yes": bool(x), "how": say(x)} for a, b, x in shown]}, []


def _stop_(s) -> str:
    s = " ".join(str(s).split())
    return s if s.endswith((".", "!", "?")) else s + "."


def _mid(*ps: float) -> float:
    from ..arithmetic import expit, logit
    return expit(sum(logit(p) for p in ps) / len(ps))


def with_own(start: dict, owns: Sequence[dict]) -> dict:
    """The start halfway (in log-odds, ``OWN_WEIGHT``) between the start that the part has without it and the subject's own record. Two searches with a record each: first
    halfway between their two rates. ``without`` keeps the other start whole, so the page can show both and L1 can check the place between them."""
    own, xs = _mid(*(x["p"] for x in owns)), list(owns)
    if len(xs) == 2 and (xs[0]["k"], xs[0]["n"]) == (xs[1]["k"], xs[1]["n"]):
        xs = xs[:1]
    p, first = _mid(start["p"], own), xs[0]
    counts = [{x: o.get(x) for x in ("sentence", "k", "n", "p", "rule", "source_label", "source_url")} for o in xs]
    if len(xs) == 2:  # its periods are not listed on the page, so its acts are named here
        counts[1]["rule"] = f"{xs[1]['rule']} What it counted: {_cut('; '.join(c['how'] for c in xs[1]['cases'] if c['yes']), 1500)}."
    base = {k: v for k, v in start.items() if k != "said"}
    said = first["sentence"] if len(xs) == 1 else f"{first['sentence']} A second, separate search with its own list gives {xs[1]['k']} of {xs[1]['n']}."
    return {"kind": "history", "p": p, "lo": min(p, start["lo"], *(x["lo"] for x in xs)), "hi": max(p, start["hi"], *(x["hi"] for x in xs)), "weak": True, "k": None, "n": None,
            **{x: first[x] for x in ("source_label", "source_url", "published_at", "rule", "pages", "cases")}, "counts": counts,
            "sentence": f"{said} That is the subject's own record, and alone it would say {100 * own:.0f}%. Other cases say {100 * start['p']:.0f}%. Each gets half of the say, so we start at {100 * p:.0f}%.",
            "note": OWN_NOTE + "".join((" In the second search:" if i else "") + x["quiet"] for i, x in enumerate(xs) if x.get("quiet")), "without": base}


OWN_NOTE = "What one actor did before is a rough guide: its acts are not independent of each other, and its situation can change. So this record never gets more than half of the say."

# what a reader is told when a count is refused: (what the program wrote to the model, plain words)
_WHY = ((r"periods of one thing", "These are periods of one and the same thing. They are not separate cases, so together they say less than their number suggests."),
        (r"within one period count once", "At most one whole period as long as the time that is left holds it, so it is no record of something that comes back."), (r"no such part", "This part already had a firmer start, so it needed no count."),
        (r"holds older dates", "The page holds older dates too, so we could not tell where its list begins, and quiet years may be missing."),
        (r"no list begins there", "The year in which this record begins stands on no page that was opened."),
        (r"never happened or happened once", "Something that never happened, or happened only once, is no record of what the actor usually does."),
        (r"only \d+ (?:cases|periods)", f"It holds fewer than {MIN_CASES} cases."), (r"dated after|after the day", "It uses something from after the day of this forecast."),
        (r"could not open", "Our program could not open the page, so it could not check the dates."), (r"not on the pages", "Our program did not find these cases on the page."),
        (r"does not state", "Our program did not find these numbers on the page."), (r"prediction, betting", "The page is a prediction or betting site."),
        (r"not a page that this run", "The page was not among those that this forecast opened."), (r"first act itself", "The list begins with the first act, which makes the record look busier than it is."),
        (r"listed twice", "One case is in the list twice."), (r"sentence|\"act\"", "Its description did not fit its numbers, or could not be read as a sentence."))


def _refusal(c, errs: Sequence[str]) -> Optional[dict]:
    """{part, own, what, why} of a refused count, for the reader."""
    if not isinstance(c, dict) or not c.get("part"):
        return None
    from .explain import day
    own, since = "acts" in c, _when(c.get("since"))
    cases = [x for x in c.get("cases") or [] if isinstance(x, dict)]
    k, n = (sum(bool(x.get("yes")) for x in cases), len(cases)) if cases else (c.get("k"), c.get("n"))
    m = re.search(r"in (\d+ of \d+ periods)[^(]*\(([^)]*)\)", errs[0]) if own else None
    what = (f"{' '.join(str(c.get('act') or 'It').split()).rstrip('.')}: " + (f"in {m[1]} of about {m[2]}." if m else f"{len(c.get('acts') or [])} dates since {day(since[0].isoformat()) if since else c.get('since')}.")) if own else \
        " ".join(str(c.get("sentence") or c.get("rule") or f"{k} of {n} cases.").split())[:300]
    return {"part": c["part"], "own": own, "what": what, "k": None if own else k, "n": None if own else n, "why": next((w for rx, w in _WHY if re.search(rx, errs[0])), "It did not pass our checks.")}


def lost(tries: Sequence[tuple]) -> list:
    """The refused counts that did not come back. ``tries``: (what the search found in the end, the refusals of its first answer and of its correction)."""
    out = {}
    for i, (got, refused) in enumerate(tries):
        for r in refused:
            if (OWN if r["own"] else "") + r["part"] not in got:
                out[i, r["part"], r["own"]] = r
    return list({(r["part"], r["own"], r["why"] if r["own"] else r["what"]): r for r in out.values()}.values())  # one record refused twice for one reason is one record


MEMORY = "The page lists these cases but not how they ended. The outcomes come from the AI model's memory, and nobody has checked them."
_MEMORY = re.compile(r"\b(?:background|general|own|prior) knowledge\b|\b(?:from|by) memory\b|\bdoes not (?:report|say|show|state|list)\b[^.]{0,40}\b(?:outcomes?|how (?:they|it|each)|lawsuits?|results?)\b", re.I)


def from_memory(c: dict) -> bool:
    """The page names the cases, and the model filled in how they ended (harness-v0.4.8). "None of 16 laws was challenged in court" once came from a list of laws that says
    nothing about courts, and put a forecast at 6%. The model says so in its own field; an older count only in its rule."""
    return c.get("outcomes_from") == "memory" or c.get("outcomes_from") is None and bool(_MEMORY.search(str(c.get("rule") or "")))


def halfway(st: dict, broad: dict, why: str) -> Optional[dict]:
    """The start halfway (in log-odds) between a count and the broad rate, or None if ``st`` is no single count (it lies between two already). ``why``: a sentence, or empty."""
    from ..arithmetic import expit, logit
    if st.get("kind") != "history" or st.get("n") is None or st.get("k") is None:
        return None
    p = expit((logit((st["k"] + 1) / (st["n"] + 2)) + logit(broad["p"])) / 2)
    said = st.get("said") or f"In our count of past cases, {st['k']} of {st['n']} ended in a Yes."
    return {**st, "p": p, "lo": min(st["lo"], broad["lo"], p), "hi": max(st["hi"], broad["hi"], p), "k": None, "n": None, "weak": True,
            "counts": [{"sentence": said, "k": st["k"], "n": st["n"], "p": (st["k"] + 1) / (st["n"] + 2), **{x: st.get(x) for x in ("rule", "source_label", "source_url")}}],
            "sentence": f"{said} {why + ' ' if why else ''}So we start halfway between that count and our first, rougher start ({100 * broad['p']:.0f}%), at {100 * p:.0f}%."}


def _key(case: str) -> tuple:
    y = re.search(r"(?<!\d)(?:1[89]|20)\d\d\b", case)
    words = re.findall(r"[^\W\d_]{2,}", _name(case)) + re.findall(r"\bmay\b", case.lower())  # "May 2019" is Theresa May, not only a month
    words = [w for w in words if w != "fy"] + re.findall(r"\b[qh][1-4]\b|\bfy", case.lower())
    if not words:  # nothing but a date: one case only with the same date
        words = [" ".join(sorted(re.findall(r"\w+", case.lower())))] if case.strip() else []
    return frozenset(words), y.group(0) if y else None


def same_case(a: str, b: str) -> bool:
    """"Menzies 1949" and "Robert Menzies 1949" are one case; "Li Peng 1997" and "Li Peng 2002" are two."""
    (x, i), (y, j) = _key(a), _key(b)
    return bool(x and y) and (x <= y or y <= x) and (i == j or i is None or j is None)


_END = r"\b(?:left|ended|died|resigned|retired|removed|ousted|replaced|stepped down)\b(?:\s+(?:office|in|on|of|the|early|late|mid|\d{{1,2}}|[A-Z][a-z]+))*\s+{}\b"


def same_other_year(a: dict, b: dict, first: Sequence[dict] = (), second: Sequence[dict] = ()) -> bool:
    """One list names a case by the year it began, the other by the year it ended: "Churchill 1940, left in 1955" and "Churchill 1955" (harness-v0.4.9). One of them has to say
    that it ended in the year of the other. "Menzies 1949, led into the 1951 election" and "Menzies 1951" are two terms, and a name that a list holds more than once is never joined."""
    (x, i), (y, j) = _key(a["case"]), _key(b["case"])
    if not (x and y and i and j and i != j and (x <= y or y <= x)):
        return False
    if sum(_key(c["case"])[0] == x for c in first) > 1 or sum(_key(c["case"])[0] == y for c in second) > 1:
        return False
    return bool(re.search(_END.format(j), a.get("how") or "") or re.search(_END.format(i), b.get("how") or ""))


_ONE_THING = re.compile(r"\bnot\b[^.]{0,20}\bindependent\b|\b(?:belongs?|part) (?:to|of) (?:one|the same|a single) (?:programme|program|project|plan|deal)\b", re.I)


def thin_pool(counts: Sequence[dict]) -> Optional[str]:
    """Why a start pooled from two counts is still weak, although together they reach ``FIRM_CASES`` (review A6, S3): each alone is small, or a count says itself that
    its cases hang together. Two counts of five steps of one programme are not ten cases."""
    if len(counts) < 2:
        return None
    if any(_ONE_THING.search(str(c.get("rule") or "")) for c in counts):
        return "Several of the past cases belong together, so they count for less than their number suggests."
    if all(c.get("n") is not None and c["n"] < FIRM_CASES for c in counts):
        return f"Each of the two counts found fewer than {FIRM_CASES} past cases."
    return None


def pool(a: dict, b: dict) -> dict:
    """One start from two separate counts, by a fixed rule, so that the start does not hang on which class of cases the model happened to choose:

    * both list their cases: the DISTINCT cases together, one case counted once; a case on which they disagree is left out;
    * one of them only has two numbers from a page: halfway between the two in log-odds, because nobody can see which cases they share."""
    from ..arithmetic import expit, logit
    from .reason import _pulled
    both = [{"sentence": x["said"], **{k: x.get(k) for k in ("k", "n", "p", "rule", "source_label", "source_url")}} for x in (a, b)]
    notes = " ".join(dict.fromkeys(x["note"] for x in (a, b) if x.get("note") and not x["note"].startswith("There are only")))
    out = {**a, "counts": both, "rule": " ".join(f"{w} count: {x['rule']}" for w, x in (("First", a), ("Second", b)) if x.get("rule")) or None,
           "pages": list(dict.fromkeys([*(a.get("pages") or []), *([b["source_url"]] if b["source_url"] != a["source_url"] and b.get("cases") else []),
                                        *(u for u in b.get("pages") or [] if u != a["source_url"])])) or None}
    if a.get("cases") and b.get("cases"):
        cases, odd = [dict(c) for c in a["cases"]], []
        for c in b["cases"]:
            old = next((x for x in cases if same_case(x["case"], c["case"])), None) or next((x for x in a["cases"] if same_other_year(x, c, a["cases"], b["cases"])), None)
            old = old and next((x for x in cases if x["case"] == old["case"]), None)
            if old is None:
                cases.append(dict(c))
            elif old["yes"] != c["yes"]:
                odd.append(old)
        cases = [c for c in cases if c not in odd]
        k, n = sum(c["yes"] for c in cases), len(cases)
        if n < MIN_CASES:
            return max((a, b), key=lambda x: x["n"])
        lo, hi = BR.wilson(k, n)
        p = (k + 1) / (n + 2)
        if n < FIRM_CASES:
            notes = (notes + f" There are only {n} past cases.").strip()
        apart = f", leaving out {len(odd)} on which the two counts disagree" if odd else ""
        same = (a["k"], a["n"]) == (b["k"], b["n"]) == (k, n)
        s = a["said"] + " A second, separate count found the same." if same else \
            f"We counted past cases twice, each time with a rule of its own. {a['said']} {b['said']} Together that is {k} of {n} different cases{apart}."
        out.update(p=p, lo=min(lo, p), hi=max(hi, p), k=k, n=n, cases=cases, sentence=s + _pulled(k / n, p, n))
    elif (a["k"], a["n"]) == (b["k"], b["n"]):  # the same two numbers twice
        out.update(cases=a.get("cases") or b.get("cases"), sentence=a["said"] + " A second, separate count found the same." + _pulled(a["k"] / a["n"], a["p"], a["n"]))
    else:
        p = expit((logit(a["p"]) + logit(b["p"])) / 2)
        out.update(p=p, lo=min(a["lo"], b["lo"]), hi=max(a["hi"], b["hi"]), k=None, n=None, cases=a.get("cases") or b.get("cases"),
                   sentence=f"We counted past cases twice, each time with a rule of its own. {a['said']} {b['said']} We start halfway between the two, at {100 * p:.0f}%.")
    if "There are only" not in notes and (thin := thin_pool(both)):
        notes = f"{notes} {thin}".strip()
    return {**out, "note": notes or None, "weak": bool(notes)}


def looked(raw, part: str) -> bool:
    """The other search looked for this part and left it out: it says so, or it found something else (a count for another part, the subject's own record). A reply that cannot be
    read, or that holds nothing at all, says nothing of the kind."""
    return isinstance(raw, dict) and isinstance(raw.get("counts"), list) and not any(isinstance(c, dict) and c.get("part") == part for c in raw["counts"]) \
        and (len(str(raw.get("none_found") or "").split()) >= 4 or bool(raw["counts"] or raw.get("own_records")))


def alone(st: dict, why: str) -> dict:
    """The one usable count of two searches, when the other one did not say that there are no such cases (harness-v0.4.13): it stands by itself, and it is weak."""
    return {**st, "weak": True, "note": " ".join(x for x in (st.get("note"), why) if x)}


def unconfirmed(parts: Sequence[dict], tries: Sequence[tuple]) -> dict:
    """{part: why the other search has no count for it}, except where it looked and found nothing. ``tries``: (found, refusals, [its replies]) of every search."""
    out = {}
    for got, refused, replies in tries:
        for p in parts:
            if p["id"] in got:
                continue
            if any(r["part"] == p["id"] and not r["own"] for r in refused):
                out[p["id"]] = REFUSED
            elif not any(looked(x, p["id"]) for x in replies):
                out[p["id"]] = NO_REPLY
    return out


REFUSED = "We searched twice. The other search also found a count, but we could not use it, so nothing confirms this one."
NO_REPLY = "We searched twice. The other search gave no usable answer, so nothing confirms this one."


def one_sided(st: dict, broad: dict) -> dict:
    """Only one of two counts found cases that fit. Then the start would hang on a toss of a coin, so it lies halfway (in log-odds) between that count and the
    broad rate that would stand without it, and it is weak."""
    from ..arithmetic import expit, logit
    p = expit((logit(st["p"]) + logit(broad["p"])) / 2)
    why = "Only one of two separate searches found past cases that fit."
    return {**st, "p": p, "lo": min(st["lo"], broad["lo"], p), "hi": max(st["hi"], broad["hi"], p), "k": None, "n": None, "weak": True, "note": " ".join(x for x in (st.get("note"), why) if x),
            "counts": [{"sentence": st["said"], **{k: st.get(k) for k in ("k", "n", "p", "rule", "source_label", "source_url")}}],
            "sentence": f"We searched twice for past cases like this one. One search found some: {st['said']} The other found none that fit well enough. So we start halfway "
                        f"between that count and our first, rougher start ({100 * broad['p']:.0f}%), at {100 * p:.0f}%."}


NOBODY = "But no page that we opened says how these cases ended."
_PULL = re.compile(r" With (?:so few|only \d+) cases we start a little closer to the middle, at \d{1,3}%\.")


def settle(pack: dict, got: Sequence[dict], other: Optional[dict] = None) -> None:
    """Puts the starts of one or two counts ({part: start} each) into the pack: pooled where both have the part, halfway to the broad rate where only one has and the other
    found nothing. ``other``: {part: why the missing count is missing} where the other search did NOT say that there is nothing. Then the subject's own record, with half of the say."""
    from .reason import implied_defaults
    for p in pack["parts"]:
        xs, owns = ([g[key] for g in got if key in g] for key in (p["id"], OWN + p["id"]))
        if p.get("replaced_start"):
            continue
        if owns:
            pack["retrieval_log"] += [{"url": x["source_url"], "retrieved_at": pack["as_of"], "how": "the page of a record, opened to check its dates"} for x in owns]
        if not xs:
            if owns:
                p["start"], p["replaced_start"], p["price_alive_at"] = with_own(p["start"], owns), p["start"], None
            continue
        seen = [x for x in xs if MEMORY not in (x.get("note") or "")]
        if len(seen) == 1 and len(xs) == 2:  # one count was read from a page and the other remembered: only the first counts
            xs = seen
        st = pool(xs[0], xs[1]) if len(xs) > 1 else xs[0] if seen and len(got) > 1 and all(p["id"] in g for g in got) else \
            xs[0] if len(got) == 1 else alone(xs[0], other[p["id"]]) if p["id"] in (other or {}) else one_sided(xs[0], p["start"])
        if all(MEMORY in (x.get("note") or "") for x in xs):  # nobody has seen how these cases ended, so the count gets half of the say
            whole = st["sentence"] if len(xs) > 1 else st["said"]
            st = halfway({**st, "said": _PULL.sub("", whole)}, p["start"], NOBODY) or halfway(xs[0], p["start"], NOBODY) or st
        p["start"], p["replaced_start"], p["price_alive_at"] = {k: v for k, v in st.items() if k != "said"}, p["start"], None
        pack["retrieval_log"] += [{"url": x["source_url"], "retrieved_at": pack["as_of"], "how": "the page of a count, opened to check it"} for x in xs]
        if owns:
            p["start"] = with_own(p["start"], owns)
    implied_defaults(pack)


THREE = ("count", "broad", "halfway")


def other_start(pack: dict, which: str) -> dict:
    """A copy of the pack in which every part whose start was counted begins at the plain count ("count"), at the rougher start it had before ("broad") or halfway between
    the two ("halfway"). A start that lies halfway already keeps that place, and "count" goes back to its one count. Three judges that begin in three places are three views; three that begin in one place mostly repeat it (docs/method/A5_WHY.md)."""
    from .reason import implied_defaults
    from .reason import _pulled
    out = json.loads(json.dumps(pack))
    for p in out["parts"]:
        old = p.get("replaced_start")
        if not old or p["start"].get("without"):  # the subject's own record never gets more than its half
            continue
        one = (p["start"].get("counts") or []) if p["start"].get("n") is None else []
        if which == "broad":
            p["start"] = old
        elif which == "count":
            if len(one) == 1:
                c = one[0]
                lo, hi = BR.wilson(c["k"], c["n"])
                p["start"] = {**p["start"], **{x: c[x] for x in ("k", "n", "p")}, "lo": min(lo, c["p"]), "hi": max(hi, c["p"]), "counts": None, "sentence": c["sentence"] + _pulled(c["k"] / c["n"], c["p"], c["n"])}
        elif (st := halfway({**p["start"], "said": _PULL.sub("", p["start"]["sentence"])}, old, "")) is not None:
            p["start"] = {k: v for k, v in st.items() if k != "said"}
    implied_defaults(out)
    return out


def three_starts(pack: dict) -> list:
    """The packs of three judges that begin in three different places, or [] if there are no three (nothing was counted, or two counts met halfway already)."""
    packs = [other_start(pack, w) for w in THREE]
    return packs if len({tuple(round(p["start"]["p"], 6) for p in x["parts"]) for x in packs}) == 3 else []


def apply(pack: dict, raw, retrieved: Sequence[dict], page: Optional[Callable] = None, into: Optional[dict] = None) -> list:
    """Puts the counts that pass in place of the weak starts (changes ``pack``); returns the problems of the others. With ``into`` they are only
    collected there, for ``settle``."""
    from .reason import _as_retrieved
    got = {} if into is None else into
    if not isinstance(raw, dict) or not isinstance(raw.get("counts"), list):
        pack["counts"] = {"none_found": "", "problems": [], "refused": []}
        return ["the reply is not a JSON object with a list 'counts'"]
    seen, errs, by = {normalise_url(r["url"]) for r in retrieved if r.get("url")}, [], {p["id"]: p for p in pack["parts"]}
    opened = [r["url"] for r in retrieved if r.get("url") and r.get("via") == "WebFetch" and r.get("status") in (None, "ok")]
    refused = []
    own = raw.get("own_records") if isinstance(raw.get("own_records"), list) else []
    for c, key, checked in [(c, "", check) for c in raw["counts"]] + [(c, OWN, check_own) for c in own]:
        c = {**c, "source_url": _as_retrieved(str(c.get("source_url") or ""), retrieved)} if isinstance(c, dict) else c
        if isinstance(c, dict) and (by.get(c.get("part"), {}).get("replaced_start") or key + str(c.get("part")) in got):
            continue  # taken already
        st, bad = checked(c, pack, seen, page, opened)
        if st is None:
            errs += bad
            refused += [r for r in [_refusal(c, bad)] if r]
            continue
        got[key + c["part"]] = st
    pack["counts"] = {"none_found": str(raw.get("none_found") or "")[:600], "problems": errs, "refused": refused}
    if into is None:
        settle(pack, [got])
    return errs
