"""harness-v0.4, the two steps before any price: PLAN (break the question up) and CHOOSE (which markets and past questions count).

Order of events, kept by code and logged with a hash (``commitment``):

1. plan: the model breaks the question into 1 to 4 parts and names who and what each part is about. It has seen no market;
2. choose: code searched markets and resolved questions; the model picks from titles and rules. No price, volume or outcome is in
   the list (``choose_prompt``), and the prompt says so;
3. only then does code read the prices of the chosen markets and count the outcomes of the chosen questions (``reason.reveal``).

Both answers are cleaned by code, not sent back: an unknown id is dropped, a missing choice means "none". Only a plan that cannot be
read at all needs the run's one repair.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Optional, Sequence

from .agree import left_over
from .find import _COUNTRY, offer, queries_of, search_events, words
from .pack import QUESTION_SCHEMA, _days
from .sentences import number_errors

__all__ = ["unlinked", "PLAN_SCHEMA", "PLAN_SCHEMA_TEXT", "CHOICE_SCHEMA", "plan_prompt", "clean_plan", "candidates", "choose_prompt",
           "clean_choice", "commitment", "MAX_CHOSEN", "single_plan"]

IDS = "ABCD"
MAX_CHOSEN = 10
_STRS = lambda lo, hi: {"type": "array", "items": {"type": "string"}, "minItems": lo, "maxItems": hi}  # noqa: E731
_CATS = QUESTION_SCHEMA["properties"]["category"]["enum"]
_PART = {"type": "object", "additionalProperties": False,
         "required": ["name", "question", "given", "category", "entities", "market_searches", "same_kind_searches"],
         "properties": {"name": {"type": "string"}, "question": {"type": "string"}, "given": {"type": "string"},
                        "category": {"type": "string", "enum": _CATS}, "entities": _STRS(1, 8), "market_searches": _STRS(1, 4),
                        "same_kind_searches": _STRS(1, 3)}}
PLAN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["structure", "note", "parts", "news_searches"],
               "properties": {"structure": {"type": "string", "enum": ["single", "chain", "routes"]}, "note": {"type": "string"},
                              "parts": {"type": "array", "items": _PART, "minItems": 1, "maxItems": 4}, "news_searches": _STRS(1, 3)}}
_QUESTION = {**QUESTION_SCHEMA, "required": ["text", "resolution_criteria", "deadline", "category"],
             "properties": {k: v for k, v in QUESTION_SCHEMA["properties"].items() if k != "search_terms"}}
PLAN_SCHEMA_TEXT = {**PLAN_SCHEMA, "required": ["question", *PLAN_SCHEMA["required"]],
                    "properties": {"question": _QUESTION, **PLAN_SCHEMA["properties"]}}

# No template holds an id, a number or a sentence that could stand as an answer (harness-v0.4.7): the local model copied them.
_SHAPE = """{%s"structure": "<single, chain or routes>",
 "note": "<one sentence: why these parts, or why none>",
 "parts": [{"name": "<at most 7 words>", "question": "<a yes/no question>", "given": "<the condition, or empty>", "category": "<one of the categories>",
            "entities": ["<full name>"], "market_searches": ["<short phrase>"], "same_kind_searches": ["<the kind of event, without names>"]}],
 "news_searches": ["<1 to 3 short searches>"]}"""
_SHAPE_Q = """"question": {"text": "<a yes/no question>", "resolution_criteria": "<what counts as YES>", "deadline": "<YYYY-MM-DD>", "category": "<one of the categories>", "edge_cases": ["<short case>"]},
 """

PLAN_BODY = """You are planning a forecast. A program will do the sums; you decide how to think about the question. You have not \
seen any market price, and you should not guess a probability anywhere in this step.
{ask}
Break it up only if that helps. Three shapes:
- "chain": YES needs one thing AND THEN another. Example: "Will Mrs X still be mayor after the election?" is "her party wins" and then \
"she still leads the party, given that it wins". The parts are multiplied. In every part after the first, put the condition in \
"given" and ask the question under that condition.
- "routes": there are different ways to reach YES that cannot both happen. The parts are added.
- "single": no useful breakdown. Choose this when the parts would only be guesses about each other. Use one part, the whole question.
Use 2 to 4 parts for a chain or routes. Together they must mean exactly the same as the question.

For each part:
- "entities": the people, parties, countries and organisations that matter to it, including the rivals and whoever decides. A \
program looks for prediction markets about each of them, so give full names ("Anthony Albanese", not "the PM").
- "market_searches": short phrases for other questions whose answer would tell you something about this part (an election, a \
change of leader, a court ruling, a trade deal).
- "same_kind_searches": the kind of event in general words, without names ("prime minister leaves office before", "government forces \
sale of a company"). A program uses them to find past questions of the same kind and count how they ended.
"news_searches": what you would type to find the latest reports.

Everything is as of {as_of}. Answer with one JSON object and nothing else:
{shape}
Categories: {cats}."""


def plan_prompt(question: Optional[dict], as_of: str, text: Optional[str] = None) -> str:
    """``question``: the fixed question block (a ticker, or a question already written down); else ``text`` is the user's question,
    and the model also writes it down precisely."""
    if question is not None:
        ask = ("\nThe question:\n" + json.dumps({k: question[k] for k in ("text", "resolution_criteria", "deadline", "edge_cases")},
                                                ensure_ascii=False, indent=1) + "\n")
        shape = _SHAPE % ""
    else:
        ask = (f"\nThe question, as the user asked it: {text}\n\nFirst write it down precisely in \"question\": \"text\" (a yes/no question), "
               "\"resolution_criteria\" (what exactly counts as YES, and which source decides), \"deadline\" (the last day on which it can become "
               "YES), \"category\", and up to 5 short \"edge_cases\".\n")
        shape = _SHAPE % _SHAPE_Q
    return PLAN_BODY.format(ask=ask, as_of=as_of, shape=shape, cats=", ".join(_CATS))


def _txt(x, n: int = 300) -> str:
    return " ".join(str(x or "").split())[:n]


def _list(x, n: int, size: int = 120) -> list:
    out = []
    for s in x if isinstance(x, list) else []:
        s = _txt(s, size)
        if s and not left_over(s) and s.lower() not in {o.lower() for o in out}:
            out.append(s)
    return out[:n]


def _short(name: str, n: int = 7) -> str:
    w = name.rstrip(".").split()
    return " ".join(w[:n])


def single_plan(question: dict, note: str, terms: Sequence[str] = (), category: Optional[str] = None, base: Optional[dict] = None) -> dict:
    """The plan without a breakdown (also the fallback): one part, the whole question."""
    b = base or {}
    return {"structure": "single", "note": note, "news_searches": list(terms)[:3] or [question["text"]],
            "parts": [{"id": "A", "name": _short(_txt(b.get("name")) or "The whole question"), "question": question["text"], "given": None,
                       "category": b.get("category") or category, "entities": _list(b.get("entities"), 8),
                       "market_searches": _list(b.get("market_searches"), 4), "same_kind_searches": _list(b.get("same_kind_searches"), 3)}]}


def clean_plan(raw, question: Optional[dict], category: Optional[str] = None) -> tuple[Optional[dict], list]:
    """(plan, problems). A plan with problems is None: the caller repairs it once or falls back to ``single_plan``."""
    if not isinstance(raw, dict):
        return None, ["the reply is not one JSON object"]
    if question is None:
        return None, ["no question"]
    errs, st, parts = [], raw.get("structure"), [p for p in raw.get("parts") or [] if isinstance(p, dict)]
    if st not in ("single", "chain", "routes"):
        errs.append("'structure' must be single, chain or routes")
    if not parts:
        errs.append("'parts' is empty")
    if st in ("chain", "routes") and not 2 <= len(parts) <= 4:
        errs.append(f"a {st} has 2 to 4 parts, not {len(parts)}")
    if any(left_over(p.get(k)) for p in parts for k in ("name", "question", "given")):
        errs.append("the plan still holds text of the template (\"<...>\"): fill it in")
    note = _txt(raw.get("note"))
    if left_over(note) or number_errors("note", note, [question["text"], question["resolution_criteria"]]):
        note = ""  # no chances before the calculation
    news = _list(raw.get("news_searches"), 3) or [question["text"]]
    if errs:
        return None, errs
    if st == "single":
        merged = {**parts[0], "entities": [e for p in parts for e in p.get("entities") or []],
                  "market_searches": [e for p in parts for e in p.get("market_searches") or []]}
        return single_plan(question, note, news, category, merged), []
    out = []
    for i, p in enumerate(parts):
        name, q = _short(_txt(p.get("name"))), _txt(p.get("question"), 400)
        if not name or len(q) < 8:
            errs.append(f"part {i + 1} needs a name and a question")
            continue
        given = _txt(p.get("given")) if st == "chain" and i else ""
        if st == "chain" and i and given.lower() in ("", "null", "none"):
            given = " and ".join(x["name"] for x in out)
        out.append({"id": IDS[i], "name": name, "question": q, "given": given or None,
                    "category": p.get("category") if p.get("category") in _CATS else category, "entities": _list(p.get("entities"), 8),
                    "market_searches": _list(p.get("market_searches"), 4), "same_kind_searches": _list(p.get("same_kind_searches"), 3)})
    if len({p["name"].lower() for p in out}) != len(out):
        errs.append("two parts have the same name")
    return (None, errs) if errs else ({"structure": st, "note": note, "news_searches": news, "parts": out}, [])


# ------------------------------------------------------------------ what the model may choose from
def candidates(snap, question: dict, plan: dict, hidden: Sequence[str], *, use_market: bool = True, skip_events: Sequence[str] = (),
               same_kind=None, own_event: Optional[str] = None, aside: Sequence[str] = ()) -> dict:
    """``aside``: markets that code hid from a free-text question because of their wording; they are listed by title, so that the model can say which ask it.
    {"markets": shown list, "market_ids": {id: ticker}, "past": {part: shown list}, "past_ids": {id: hit}}. Titles only."""
    out = {"markets": [], "market_ids": {}, "past": {}, "past_ids": {}, "aside": [], "aside_ids": {}}
    named = [e for p in plan["parts"] for e in p["entities"]]
    if use_market:
        ev = search_events(snap, queries_of(question["text"], plan["parts"]), hidden)
        out["markets"], out["market_ids"] = offer([e for e in ev if e["event"] not in set(skip_events)], named)
        out["aside"], out["aside_ids"] = offer([{"rows": [snap.by_ticker[t]]} for t in aside if t in snap.by_ticker], named)
        out["aside_ids"] = {"h" + i[1:]: t for i, t in out["aside_ids"].items()}  # hidden already: the model only says which of them ask the question
        for e in out["aside"]:
            e["outcomes"] = [{**o, "id": "h" + o["id"][1:]} for o in e["outcomes"]]
    if same_kind is not None:
        horizon = _days(snap.as_of_utc, question["deadline"])
        seen: dict = {}
        for p in plan["parts"]:
            hits = same_kind.search(p["same_kind_searches"], snap.as_of_utc, drop_words=named, horizon_days=horizon,
                                    exclude_events=[own_event] if own_event else [], k_events=24 // len(plan["parts"]) + 4)
            shown = []
            for h in hits:
                i = f"{p['id'].lower()}{h['id']}"
                out["past_ids"][i] = {**h, "part": p["id"]}
                shown.append({"id": i, "asked": re.sub(r"\s+[-–—:]\s+(?:yes|no)\s*$", "", h["title"], flags=re.I),  # "- Yes" is the outcome's name and reads like a result
                               "days_open": h["days_open"]})
                seen[i] = h
            if shown:
                out["past"][p["id"]] = shown
    return out


IF_YES = ("more likely", "less likely", "no different")
# "shared", "link" and "if_yes" come before the relation, so that a model that writes without thinking first has to say why (harness-v0.4.7)
_CHOSEN = {"type": "object", "additionalProperties": False, "required": ["id", "part", "shared", "link", "if_yes", "relation"],
           "properties": {"id": {"type": "string"}, "part": {"type": "string"}, "shared": {"type": "string"}, "link": {"type": "string"},
                          "if_yes": {"type": "string", "enum": list(IF_YES)},
                          "relation": {"type": "string", "enum": ["asks_part", "needed", "bears_on"]}}}
_KIND = {"type": "object", "additionalProperties": False, "required": ["part", "kind", "same_way", "reverse"],
         "properties": {"part": {"type": "string"}, "kind": {"type": "string"}, "same_way": _STRS(0, 24), "reverse": _STRS(0, 24)}}
_CLOSEST = {"type": "object", "additionalProperties": False, "required": ["part", "id", "how"],
            "properties": {"part": {"type": "string"}, "id": {"type": "string"}, "how": {"type": "string", "enum": ["same", "nearly", "far", "none"]}}}
CHOICE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["same_question", "opposite_question", "closest", "markets", "same_kind"],
                 "properties": {"same_question": _STRS(0, 6), "opposite_question": _STRS(0, 6), "closest": {"type": "array", "items": _CLOSEST, "maxItems": 4}, "markets": {"type": "array", "items": _CHOSEN, "maxItems": MAX_CHOSEN},
                                "same_kind": {"type": "array", "items": _KIND, "maxItems": 4}}}

CHOOSE_BODY = """You are choosing evidence for a forecast. Below are prediction markets and past questions that a word search found. \
Choose by what they ask. Their prices and results are left out on purpose, so that nobody can pick the ones that suit; you see the \
prices of the chosen markets in the next step.

The question and its parts:
{question}

MARKETS (each outcome has an id):
{markets}
{aside}
PAST QUESTIONS, already settled, per part:
{past}

1. "same_question": ids of outcomes that ask the WHOLE question in other words, so that their price would simply be the answer. A \
different deadline of a "by date" question makes it a different question; so does a different person or party. Usually there is none or \
one. Another office, another year, another kind of meeting, winning instead of being nominated: these are different questions. The program hides what you list and shows it to the reader at the very end.
   "opposite_question": ids of outcomes that ask exactly the reverse of the whole question, so that the answer would be 1 minus their price ("X wins" when the question is whether X loses, or whether \
someone other than X wins). They are hidden as well. Usually there is none.
2. "closest": for EVERY part, the one outcome that comes nearest to asking that part's own question, and how near: "same" (a YES there is \
almost always a YES here), "nearly" (the same event, but without this part's condition or in slightly different words: "Labor wins the election" for "she is still \
prime minister after it, given that she leads Labor into it"), "far" (it only bears on it), or "none" with id "". "same" and "nearly" make its price the starting \
point of the part. An outcome that you call "same" for one part of several, or "nearly", has to be listed under "markets" as well.
3. "markets": up to {k} outcomes that tell you something about a part, most useful first. For each give the part and the relation:
   - "asks_part": it asks what that part asks. Its price becomes the starting point of the part, which is usually the best start there is. For a part with a condition, take a market that asks the same thing without the condition ("the party wins" for "she stays in office, given that she still leads the party").
   - "needed": the part can only be YES if this outcome is YES.
   - "bears_on": it says something about the part: a rival's chance, a change of leader, an election that decides whether a promise is kept.
   Say for each why it matters, before you give the relation:
   - "shared": the one decision, person, vote or event that both the market and the part turn on. A country, a topic or the general climate is not enough: then write "".
   - "link": one sentence: suppose this market ends in YES. What does that change for our part, and why?
   - "if_yes": is our part then "more likely", "less likely" or "no different"?
   The program drops a market with nothing shared, without a link, or with "no different". Test: would somebody who learned only how this market ended change their mind about our \
question? Leave out what only shares a word, a country or a year with the question. No market at all is better than one that has nothing to do with it, and an empty list is a good answer.
4. "same_kind": for each part, the past questions that are truly the same kind: the same type of actor, the same type of action, a similar \
length of time ("days_open"). Put them in "same_way" if a YES there corresponds to a YES here, and in "reverse" if it corresponds to a NO \
here ("leaves office" when the part asks whether someone stays). Take all that fit, also when you remember how one ended; if fewer than \
{min_events} separate events fit, leave the lists empty. "kind" says in a few words what they have in common.

Answer with one JSON object and nothing else:
{{"same_question": [<ids, or nothing>], "opposite_question": [<ids, or nothing>], "closest": [{{"part": "<part id>", "id": "<an id, or empty>", "how": "<same, nearly, far or none>"}}],
 "markets": [{{"id": "<an id>", "part": "<part id>", "shared": "<what both turn on, or empty>", "link": "<one sentence>", "if_yes": "<more likely, less likely or no different>", "relation": "<asks_part, needed or bears_on>"}}],
 "same_kind": [{{"part": "<part id>", "kind": "<a few words>", "same_way": [<ids, or nothing>], "reverse": [<ids, or nothing>]}}]}}"""


def _nothing_shared(s: str) -> bool:
    """Nothing, a bare country or topic word ("China", "the economy"), or the template's text."""
    w = {x for x in words(s) if x not in _COUNTRY}
    return left_over(s) or not w or w <= _TOPICS


_TOPICS = frozenset(x for s in ("economy economic economics politics political geopolitics geopolitical government country countries nation trade security diplomacy diplomatic relations relation tension "
                                "tensions climate stability confidence influence policy policies market markets world international global region regional none nothing general year").split() for x in words(s))


def unlinked(raw) -> list:
    """The chosen markets that come without a reason. An answer from before harness-v0.4.7 holds none at all; a new one has to."""
    return [str(m.get("id")) for m in (raw or {}).get("markets") or [] if isinstance(m, dict) and m.get("if_yes") not in IF_YES]



def choose_prompt(question: dict, plan: dict, cand: dict) -> str:
    from ..signals.same_kind import MIN_EVENTS
    q = {"question": question["text"], "yes_if": question["resolution_criteria"], "deadline": question["deadline"], "shape": plan["structure"],
         "parts": [{k: p[k] for k in ("id", "name", "question", "given")} for p in plan["parts"]]}
    def listed(e: dict) -> list:
        head = f"* {e['event']} (closes {e['closes']})" + (f" | asks: {e['asks']}" if e.get("asks") and e["asks"] != e["event"] else "")
        out = [head + f"\n  rule: {e['rule_of_first']}"]
        out += [f"  {o['id']}: {o['outcome']}" + (f" | {o['asks']}" if o.get("asks") and o["asks"] != o["outcome"] else "") for o in e["outcomes"]]
        if e.get("more_outcomes_not_listed"):
            out.append(f"  (and {e['more_outcomes_not_listed']} more outcomes)")
        return out
    lines = [x for e in cand["markets"] for x in listed(e)]
    aside = [x for e in cand.get("aside") or [] for x in listed(e)]
    aside = ("\nALREADY SET ASIDE, because their wording is close to the question. Use these ids only in \"same_question\" or \"opposite_question\", and only if they really ask it:\n"
             + "\n".join(aside) + "\n") if aside else ""
    past = []
    for part, hits in cand["past"].items():
        past.append(f"Part {part}:")
        past += [f"  {h['id']}: {h['asked']} ({h['days_open']} days)" for h in hits]
    return CHOOSE_BODY.format(question=json.dumps(q, ensure_ascii=False, indent=1), markets="\n".join(lines) or "(none found)",
                              past="\n".join(past) or "(none found)", aside=aside, k=MAX_CHOSEN, min_events=MIN_EVENTS)


BEFORE_LINKS = "before harness-v0.4.7"  # set by a session that was begun with such a version: its choice cannot hold links, and an empty list of markets does not show that


def clean_choice(raw, plan: dict, cand: dict) -> tuple[dict, list]:
    """(choice, what was dropped and why). Never fails: whatever cannot be used is left out."""
    raw = raw if isinstance(raw, dict) else {}
    parts, notes = {p["id"]: p for p in plan["parts"]}, []
    ids = cand["market_ids"]
    askable = {**ids, **(cand.get("aside_ids") or {})}
    same = [i for i in dict.fromkeys(map(str, raw.get("same_question") or [])) if i in askable]
    opposite = [i for i in dict.fromkeys(map(str, raw.get("opposite_question") or [])) if i in askable and i not in same]
    single, got = plan["structure"] == "single", []
    old = raw.get(BEFORE_LINKS) is True or bool(raw.get("markets")) and not any(isinstance(m, dict) and "if_yes" in m for m in raw["markets"])  # an answer from before harness-v0.4.7, taken over by a rerun
    silly = set()
    for m in raw.get("markets") or []:
        if not isinstance(m, dict) or m.get("id") not in ids:
            notes.append(f"unknown market {m.get('id') if isinstance(m, dict) else m!r}")
            continue
        i, rel = m["id"], m.get("relation") if m.get("relation") in ("asks_part", "needed", "bears_on") else "bears_on"
        part = m.get("part") if m.get("part") in parts else ("A" if single else None)
        if part is None:
            notes.append(f"{i}: unknown part")
            continue
        if single and rel == "asks_part":  # the only part IS the question
            same.append(i)
            continue
        if rel != "bears_on" and m.get("if_yes") == "less likely":  # "needed" or "asks" beside "makes a Yes less likely" contradicts itself: no limit and no start (harness-v0.4.10)
            rel = "bears_on"
        if i in same + opposite or i in [g["id"] for g in got]:
            continue
        shared, link = _txt(m.get("shared"), 160), _txt(m.get("link"))
        if not old:
            why = "it would change nothing" if m.get("if_yes") not in IF_YES[:2] else "nothing that both turn on" if _nothing_shared(shared) else \
                "no reason given" if left_over(link) or len(link.split()) < 4 else None
            if why:
                notes.append(f"{i}: not used, {why}")
                silly.add(i)
                continue
        got.append({"id": i, "part": part, "relation": rel, **({} if old else {"if_yes": m["if_yes"], "shared": shared, "link": "" if number_errors("link", link) else link})})
    # ---- the nearest market of a part is its starting point, whatever relation the list above gives it
    for c in raw.get("closest") or []:
        if not isinstance(c, dict) or c.get("how") not in ("same", "nearly") or c.get("id") not in ids or c["id"] in same + opposite:
            continue
        i, part = c["id"], "A" if single else c.get("part")
        if part not in parts:
            continue
        if single:  # "same" is the whole question; "nearly" is a neighbour of it, so it stays evidence
            if c["how"] == "same":
                same.append(i)
            elif i not in [g["id"] for g in got]:
                if old:
                    got.insert(0, {"id": i, "part": part, "relation": "bears_on"})
                elif i not in silly:
                    notes.append(f"{i}: not used, called near but not listed with a reason")
            continue
        if i in silly:
            continue
        had = next((g for g in got if g["id"] == i), None)
        if had is None and not old:
            notes.append(f"{i}: not used, called the closest to part {part} but not listed with a reason")
        elif had is None:
            got.insert(0, {"id": i, "part": part, "relation": "asks_part"})
        elif had["part"] == part and had["relation"] != "asks_part" and had.get("if_yes") != "less likely":
            notes.append(f"{i}: the closest market of part {part}, so it is its starting point and not a push")
            had["relation"] = "asks_part"
    got = [g for g in got if g["id"] not in same + opposite][:MAX_CHOSEN]
    kinds = {}
    for k in raw.get("same_kind") or []:
        part = k.get("part") if isinstance(k, dict) and k.get("part") in parts else ("A" if single and isinstance(k, dict) else None)
        if part is None or part in kinds:
            continue
        mine = lambda xs: [i for i in dict.fromkeys(map(str, xs or [])) if cand["past_ids"].get(i, {}).get("part") == part]  # noqa: E731,B023
        fwd = mine(k.get("same_way"))
        rev = [i for i in mine(k.get("reverse")) if i not in fwd]
        name = _txt(k.get("kind"), 160)
        kinds[part] = {"kind": "" if left_over(name) or number_errors("kind", name) else name, "same_way": fwd, "reverse": rev}
    return {"same_question": list(dict.fromkeys(same)), "opposite_question": [i for i in opposite if i not in same], "markets": got, "same_kind": kinds}, notes


def commitment(plan: dict, cand: dict, choice: dict) -> str:
    """SHA-256 of the plan, of what was on offer and of the choice, taken before any price or outcome is read."""
    blob = json.dumps({"plan": plan, "offered": cand["market_ids"], "past": {i: h["row"] for i, h in cand["past_ids"].items()}, "choice": choice},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()

