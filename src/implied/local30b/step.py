"""What the model is asked, what it may answer, and everything code does with the answer.

The model judges each item: a direction, a strength in words, one sentence why. It never writes a probability, and it is not told the formula's number.
The instructions hold no example value, because this model has copied such values before. Code turns the words into log-odds, limits their sum, adds
it to the formula and checks the result. If anything fails, the forecast is the formula's number and says so.
"""

from __future__ import annotations

import json
import math
from typing import Optional

from ..outcomes import rules as R
from .formula import logit, sigmoid
from .packets import intact

PROMPT_VERSION = "local30b-prompt-v2"
PUSH = {"slight": 0.2, "some": 0.5, "strong": 1.0}
LIMIT = 1.0                                                     # the total push, either way
LOWEST, HIGHEST = 0.01, 0.99
DIRECTIONS = ("Yes", "No", "no effect")
NONE = "none"                                                   # the strength of an item without an effect
FALLBACK = "The local model did not give a usable answer. This number comes from the formula alone, so there is no AI explanation."
EMPTY = "No evidence was found for this question, so the local model was not asked. This number comes from the formula alone."

INSTRUCTIONS = """You judge evidence for a yes/no question. You do not forecast. Code does all the arithmetic.

Below are the question, its rules, its deadline, and a short list of items. Every item was known on the date shown at the top. Use only what is written below. You have no tools.

For EVERY item in the list, say:
- why: one short sentence that says how the item bears on this question, by its rules and its deadline;
- direction: "Yes" if it makes the answer Yes more likely, "No" if it makes it less likely, "no effect" if it says nothing about this question;
- strength: "slight", "some" or "strong". For an item with no effect write "none".

Rules:
- Judge each item once, by its id. Do not add items and do not leave any out.
- Many items may have nothing to do with the question. Then say "no effect". That is a good answer.
- If two items report the same fact, give the strength to one of them, and "no effect" to the other.
- A market price is what people paid for a DIFFERENT question. Say what it means for this one.
- Never write a probability or a percentage of your own.
- Answer with one JSON object and nothing else."""


def shown(x: dict) -> str:
    what = f"price {x['price']:.0%} for Yes on another question: {x['text']}" if x["kind"] == "market price" else f"headline: {x['text']}"
    return f"[{x['id']}] {x['date']}, {x['source']}, {what}"


def prompt(p: dict) -> str:
    """The whole message. Nothing in it says which arm it is, what the formula says, or that a price is hidden."""
    return "\n".join([INSTRUCTIONS, "", f"DATE: {R.day_of(p['as_of']).isoformat()}", f"QUESTION: {p['question']}", f"RULES: {p['rules']}", f"QUESTION OPENED: {p['opened']}", f"DEADLINE: {p['deadline']}",
                      "", "ITEMS:", *map(shown, p["items"])])


def schema(p: dict) -> dict:
    n = len(p["items"])
    item = {"type": "object", "additionalProperties": False, "required": ["id", "why", "direction", "strength"],
            "properties": {"id": {"type": "string", "enum": [x["id"] for x in p["items"]]}, "why": {"type": "string"},
                           "direction": {"type": "string", "enum": list(DIRECTIONS)}, "strength": {"type": "string", "enum": [*PUSH, NONE]}}}
    return {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {"type": "array", "minItems": n, "maxItems": n, "items": item}}}


def read(reply: Optional[str]) -> Optional[list]:
    """The judged items, or None if the reply is not in the fixed form (that is the one kind of answer that is asked for again)."""
    try:
        d = json.loads((reply or "").strip())
    except ValueError:
        return None
    if not isinstance(d, dict) or set(d) != {"items"} or not isinstance(d["items"], list):
        return None
    ok = all(isinstance(x, dict) and set(x) == {"id", "why", "direction", "strength"} and all(isinstance(v, str) for v in x.values()) for x in d["items"])
    return d["items"] if ok else None


def push(items: list) -> dict:
    """The sum in log-odds: {"raw", "used"}. An unknown word raises: ``check`` has to run first."""
    raw = math.fsum({"Yes": 1, "No": -1, "no effect": 0}[x["direction"]] * (0.0 if x["direction"] == "no effect" else PUSH[x["strength"]]) for x in items)
    return {"raw": round(raw, 10), "used": round(max(-LIMIT, min(LIMIT, raw)), 10)}


def move(formula: float, used: float) -> float:
    return min(max(sigmoid(logit(formula) + used), LOWEST), HIGHEST)


def check(p: dict, items: Optional[list], formula: float, claimed: Optional[float] = None, packet_problems=()) -> list[str]:
    """Every check of the plan; [] means that the forecast passes. ``claimed``: the stored result, to be worked out again. ``packet_problems``: what
    ``packets.problems`` found (price signs need the hidden price, so the build and the scorer look for them, not the runner)."""
    out = list(packet_problems)
    if not intact(p):
        out.append("the packet is not the one that was hashed")
    late = [x["id"] for x in p["items"] if x["known_at"] > p["as_of"] or (x["kind"] == "headline" and x["known_at"] == p["as_of"]) or x["date"] > R.day_of(p["as_of"]).isoformat()]
    if late:
        out.append(f"evidence later than the snapshot: {', '.join(late)}")
    if items is None:
        return out + ["the answer is not in the fixed form"]
    want, got = [x["id"] for x in p["items"]], [x["id"] for x in items]
    if [i for i in got if i not in want]:
        out.append("it judged an item that does not exist")
    if [i for i in want if i not in got]:
        out.append("it left an item out")
    if len(set(got)) != len(got):
        out.append("it judged an item twice")
    words = [x for x in items if x["direction"] not in DIRECTIONS or x["strength"] not in (*PUSH, NONE) or (x["direction"] != "no effect" and x["strength"] == NONE)]
    if words:
        return out + ["it used a word that is not allowed"]
    if any(x["direction"] != "no effect" and len(x["why"].split()) < 3 for x in items):
        out.append("a reason is missing")
    q = move(formula, push(items)["used"])
    if not LOWEST <= q <= HIGHEST:
        out.append("the result is not between 1% and 99%")
    if claimed is not None and abs(claimed - q) > 1e-9:
        out.append("the sum is not reproduced")
    return out


def outcome(p: dict, reply: Optional[str], formula: float) -> dict:
    """The forecast of one question from one reply."""
    items = read(reply)
    wrong = check(p, items, formula)
    if wrong:
        return {"status": "fallback", "p": formula, "why": wrong, "items": items, "push": None, "told": FALLBACK}
    s = push(items)
    return {"status": "passed", "p": move(formula, s["used"]), "why": [], "items": items, "push": s, "told": None}


def empty(formula: float) -> dict:
    """An empty packet is not a failure (plan): the formula's number stands. It passes, and it is counted by itself."""
    return {"status": "empty", "p": formula, "why": [], "items": [], "push": {"raw": 0.0, "used": 0.0}, "told": EMPTY}
