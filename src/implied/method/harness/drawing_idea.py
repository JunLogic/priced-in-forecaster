"""A model's idea for the drawing of a finished forecast: which form, which clue in the middle, in which order the loose parts stand, and one sentence on why.

    prompt(view) -> str            what the model gets; the hidden market price is not in it
    read(text_or_dict, view)       the checked plan for ``drawing.draw``; raises ``BadIdea`` with the reason

The model never gives a number and never draws. Digits, numbers in words, words of chance, links and markup in its sentences are refused, and so is any form that the
view has no data for. ``drawing.figure`` then falls back to what code chooses, and that to the river.

Off in every run unless it is asked for (``forecast --drawing-idea``). Tested with made-up answers only: no model has been asked yet (24 Dec 2026).
"""

from __future__ import annotations

import json
import re
from typing import Union

from .drawing import FORMS, _ahead, _arms, _steps, possible
from .explain import day, pct_text

__all__ = ["SCHEMA", "BadIdea", "prompt", "read"]

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["form", "reason"],
          "properties": {"form": {"type": "string", "enum": list(FORMS) + ["river"]}, "hero": {"type": ["string", "null"]},
                         "order": {"type": "array", "items": {"type": "string"}}, "reason": {"type": "string"}, "caption": {"type": ["string", "null"]}}}
WHAT = {"river": "all possible futures as one stream down the page; every piece of evidence moves its dividing line. Right for most questions.",
        "clue": "the same stream as wide as the page, built around ONE piece of evidence (the hero). Right when one fact changed the picture.",
        "ladder": "basins side by side, one for every bar or date that people bet on, with ours in bold. Right when the neighbours explain our number.",
        "window": "the evidence on the left, and on the right the time until the last day as a window, with the things that could still come. Right when time decides.",
        "record": "every past case by name, filled or empty. Right when the past decides and the news hardly matters.",
        "delta": "the stream splits into one arm for each possible winner. Right when several people or sides compete."}
ORDERED = {"window": "the things that could still come", "delta": "the rivals"}

_PROMPT = """A forecast is finished. Its numbers are fixed. Choose how to DRAW it, so that somebody new can say within ten seconds where it started, what moved it and where it ended.

The question: {question}
Last day: {last}. Today: {today}.
Where it started: {start}
What moved it, in this order (the order of the evidence cannot change):
{steps}
Where it ended: {end}
{more}
You can choose from these forms, because the data for them is there:
{forms}

Answer with one JSON object and nothing else:
  "form"     one of: {names}
  "hero"     only for "clue": the id of the piece of evidence in the middle; null for every other form
  "order"    {order}
  "reason"   one plain sentence for the reader, at most 160 characters: why this form fits this question
  "caption"  null, or one short sentence under the drawing, at most 140 characters

Rules for "reason" and "caption": no digits, no numbers in words, no percentages, nothing about how likely the event is, no links. Code writes every number. A sentence that breaks a rule is thrown away together with your choice.
When in doubt choose "river"."""


class BadIdea(ValueError):
    """The proposal cannot be used; the message says why."""


def prompt(v: dict) -> str:
    """Everything here is on the page above the drawing already. ``market_says`` (the hidden price) is left out on purpose."""
    names = possible(v)
    steps = "\n".join(f"  {r['id']}: {r['name']} ({pct_text(r['a'])} to {pct_text(r['b'])})" for r in _steps(v)) or "  nothing"
    more = ""
    if "window" in names:
        more += "What could still come:\n" + "\n".join(f"  {w['id']}: {w['event']} ({w['when'] or 'any time'})" for w in _ahead(v)) + "\n"
    if "delta" in names:
        more += "The rivals:\n" + "\n".join(f"  {r['id']}: {r['name']}" for r in _arms(v)) + "\n"
    can = [f'for "{k}": the ids of {what}, in the order in which they should stand' for k, what in ORDERED.items() if k in names]
    return _PROMPT.format(question=v["question"]["text"], last=day(v["question"]["deadline"]), today=day(v["as_of"]),
                          start="; ".join((f"{p['name']}: " if len(v["parts"]) > 1 else "") + pct_text(p["start"]["p"]) for p in v["parts"]), steps=steps, end=pct_text(v["q"]), more=more,
                          forms="\n".join(f"  {k}: {WHAT[k]}" for k in names), names=", ".join(names), order=("; ".join(can) + "; [] for every other form") if can else "[]")


_NUMBER_WORDS = re.compile(r"\b(zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
                           r"hundreds?|thousands?|millions?|billions?|dozens?|half|thirds?|quarters?|twice|double[ds]?|per ?cent|percent(?:age)?)\b", re.I)
_CHANCE = re.compile(r"\b(un)?(likely|likelihood|probabl[ey]|probability|certain(?:ly|ty)?|chances?|odds|almost|surely|definitely|guaranteed|impossible|will (?:not )?(?:win|happen|pass|lose|fail))\b", re.I)
_MARKUP = re.compile(r"[<>{}\[\]\\`@|]|&\w*;|https?:|www\.|\w\.(?:com|org|net|io|gov|au)\b", re.I)


def _sentence(x, what: str, most: int) -> str:
    if not isinstance(x, str) or not x.strip():
        raise BadIdea(f"{what} is missing")
    x = re.sub(r"\s+", " ", x).strip()
    if len(x) > most:
        raise BadIdea(f"{what} is longer than {most} characters")
    if any(ch.isnumeric() for ch in x) or "%" in x:
        raise BadIdea(f"{what} holds a digit")
    for rx, why in ((_NUMBER_WORDS, "a number in words"), (_CHANCE, "a word of chance"), (_MARKUP, "markup or a link")):
        m = rx.search(x)
        if m:
            raise BadIdea(f"{what} holds {why}: {m.group(0)}")
    if not all(ch.isprintable() for ch in x):
        raise BadIdea(f"{what} holds a control character")
    if re.search(r"[.!?]\s+\S", x):
        raise BadIdea(f"{what} is more than one sentence")
    return x if x[-1] in ".!?" else x + "."


def read(raw: Union[str, dict], v: dict) -> dict:
    """The proposal as a plan for ``drawing.draw``. One fault in it and the whole of it is refused: half an idea is not an idea."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as e:
            raise BadIdea("not a JSON object") from e
    if not isinstance(raw, dict):
        raise BadIdea("not a JSON object")
    extra = set(raw) - set(SCHEMA["properties"])
    if extra:
        raise BadIdea(f"unknown field: {sorted(map(str, extra))[0][:40]}")
    form = raw.get("form")
    if not isinstance(form, str) or form not in SCHEMA["properties"]["form"]["enum"]:
        raise BadIdea("unknown form")
    if form not in possible(v):
        raise BadIdea(f"this question has no data for “{form}”")
    out = {"form": form, "why": _sentence(raw.get("reason"), "the reason", 160), "by": "model"}
    if raw.get("caption") not in (None, ""):
        out["caption"] = _sentence(raw["caption"], "the caption", 140)
    hero = raw.get("hero")
    if hero not in (None, ""):
        if form != "clue":
            raise BadIdea("a hero without the form that has one")
        if not isinstance(hero, str) or hero not in {r["id"] for r in _steps(v)}:
            raise BadIdea("no such clue")
        out["hero"] = hero
    order = raw.get("order") or []
    if order:
        if form not in ORDERED:
            raise BadIdea("the order of the evidence cannot change")
        known = [x["id"] for x in (_ahead(v) if form == "window" else _arms(v))]
        if not isinstance(order, list) or not all(isinstance(x, str) for x in order) or sorted(order) != sorted(known):
            raise BadIdea("the order does not name every part exactly once")
        out["order"] = list(order)
    return out
