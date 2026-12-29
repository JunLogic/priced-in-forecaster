"""What the model sees on each replay date, built once and frozen.

    python -m implied.method.replay.inputs --cache E:/priced-in-pc/_p91_tmp/C2/world.pkl

Writes to ``eval/time_machine``: ``inputs.jsonl`` (one line per question and date: the facts, each with the time it became known, and the prompt),
``market_line.json`` (the market's own prices) and ``outcomes.json``. The program that asks the model reads only the first file.

One rule: every fact was known strictly before the date. :func:`check` stops the program otherwise. ``time_filter=False`` exists for the tests only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Callable, Optional

from ...outcomes import rules as R
from ...outcomes.facts import Builder, known_times, pct
from ...outcomes.news import INDEX, open_index
from ...outcomes.related import Related
from ...outcomes.select import Pick
from ...outcomes.source import World
from .choose import OUT, own_line
from .news import headlines
from .world import cached

SYSTEM = (
    "You are a careful forecaster. You estimate how likely it is that a question resolves YES. Today is the date shown in the message. Use only the message and general knowledge from "
    "before that date. If you think you know what happened later, ignore it.\n"
    "How to work: begin with the starting rate and the time that is left. Then ask what the headlines and the prices of other questions change. Most headlines change little. An event "
    "that nobody has announced usually does not happen before a near deadline. Do not go above 95 or below 5 unless the message almost settles the question.\n"
    "Answer with JSON only: \"reasoning\" (at most three short sentences, no probability in them), \"used\" (the numbers of the headlines that changed your estimate, the most important one "
    "first, at most 3, each with \"up\" or \"down\" for the chance of YES; an empty list if none did), and \"probability\" (the chance of YES in percent, a number from 1 to 99).")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reasoning", "used", "probability"], "properties": {
    "reasoning": {"type": "string", "maxLength": 600},
    "used": {"type": "array", "maxItems": 3, "items": {"type": "object", "additionalProperties": False, "required": ["headline", "direction"], "properties": {
        "headline": {"type": "integer"}, "direction": {"type": "string", "enum": ["up", "down"]}}}},
    "probability": {"type": "number", "minimum": 1, "maximum": 99}}}


RULES_CHARS = 900
_NAME = re.compile(r"(?<=[^.?!:] )[\"'(]*([A-Z][A-Za-z.'-]+)")
_COMMON = frozenset("""us u.s united states america american americans house senate senator senators congress president governor governors democrat democrats democratic republican republicans
gop dem party primary nominee nominees nov november jan january feb february mar march apr april may jun june jul july aug august sep september oct october dec december
before after above below between exactly yes no in the of and will who what general election winner supreme court q1 q2 q3 q4 truth social source agencies""".split())


def names(text: str) -> frozenset:
    """Capitalised words that are not at the start of a sentence and not common in politics: persons, places, offices."""
    return frozenset(x for x in (m.lower().rstrip(".'-").removesuffix("'s") for m in _NAME.findall(" " + text)) if x not in _COMMON and len(x) > 1)


class OtherQuestions(Related):
    """Related prices, with two more bars than in the dataset: nothing from the question's own series, and nothing that shares a name (person, place, office) with it. Such a price
    can carry the question's own price in other clothes: "Will Paxton beat Talarico?" says a lot about "Will the nominees be Paxton and Talarico?"."""

    def names_of(self, w: World, i: int) -> frozenset:
        self.__dict__.setdefault("_names", {})
        if i not in self._names:
            self._names[i] = names(w.question(i)) | names("x " + w.events[w.ev[i]].title)
        return self._names[i]

    def barred(self, w: World, p: Pick, j: int, cluster: dict) -> bool:
        return w.events[w.ev[j]].series == w.events[p.event].series or bool(self.names_of(w, p.market) & self.names_of(w, j)) or super().barred(w, p, j, cluster)


def short(rules: str) -> str:
    """The first RULES_CHARS characters, cut at the end of a sentence."""
    if len(rules) <= RULES_CHARS:
        return rules
    cut = rules[:RULES_CHARS]
    return cut[:cut.rfind(". ") + 1] or cut


def _bucket(days: int) -> int:
    b = R.bucket_of(days)
    return 9 if b is None else b                 # more than 60 days left: no such group, so the rate falls back to the whole topic


def facts_for(w: World, builder: Builder, news: Callable, i: int, day: date, deadline: date, time_filter: bool = True) -> dict:
    """The facts of one question on one date. ``news(question, t)`` -> headlines first seen before t."""
    p = Pick(i, int(w.ev[i]), "replay", day, deadline, _bucket((deadline - day).days))
    t = R.ts(day) if time_filter else R.CUTOFF
    related = builder.related.find(w, p, t - 1, {}, 7 * R.DAY if time_filter else R.NEVER)
    return {"plain_words": builder.plain_words(p, t - 1), "starting_rate": builder.starting_rate(p, t), "related": related,
            "news": news(w.question(i), t if time_filter else R.ts(day) + 7 * R.DAY)}


def check(facts: dict, day: date, own_event: str) -> None:
    """Every fact strictly before the date, and nothing of the question's own event."""
    for kind, at in known_times(facts):
        if at >= R.ts(day):
            raise R.LeakError(f"{kind} known at {at}, not before {day}")
    if own_event in {x["event"] for x in facts["plain_words"]["results"]} | {x["event_id"] for x in facts["related"]}:
        raise R.LeakError(f"{own_event}: its own event is among its facts")


def prompt(row: dict, without: tuple = ()) -> str:
    """The message for the model. ``without``: positions (from 1) of headlines to leave out; the others are numbered again."""
    days = (date.fromisoformat(row["deadline"]) - date.fromisoformat(row["as_of"])).days
    news = [x for n, x in enumerate(row["facts"]["news"], 1) if n not in without]
    related = row["facts"]["related"]
    parts = [f"DATE: {row['as_of']}\nQUESTION: {row['question']}\nRULES: {row['rules_short']}\nDEADLINE: {row['deadline']} ({days} day{'s' if days != 1 else ''} left). "
             "The question is still open today.", row["text_block"], row["text_rate"],
             "PRICES OF OTHER QUESTIONS (known before this date)\n" + ("\n".join(f"- {pct(x['price'])}: {x['question']}" for x in related) or "- None found."),
             "HEADLINES (from the 30 days before this date)\n" + ("\n".join(f"{n}. {R.day_of(x['known_at'])}: {x['title']}" for n, x in enumerate(news, 1)) or "None found.")]
    return "\n\n".join(parts)


def row_for(w: World, builder: Builder, news: Callable, i: int, day: date, deadline: date, time_filter: bool = True) -> dict:
    f = facts_for(w, builder, news, i, day, deadline, time_filter)
    e = w.events[w.ev[i]]
    if time_filter:
        check(f, day, e.id)
    p = Pick(i, int(w.ev[i]), "replay", day, deadline, min(2, _bucket((deadline - day).days)))      # only names the group, if there is one
    row = {"id": f"{e.id}:{day.isoformat()}", "event_id": e.id, "as_of": day.isoformat(), "deadline": deadline.isoformat(), "question": w.question(i),
           "rules_short": short(w.words(i)["rules"]), "facts": f, "text_block": builder.text_block(f["plain_words"], p), "text_rate": builder.text_rate(f["starting_rate"], p)}
    row["prompt"] = prompt(row)
    return row


def searcher(index) -> Callable:
    return lambda question, t: headlines(index, question, t)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--rebuild-check", type=int, default=0, metavar="N", help="build N dates again from a copy with everything later deleted, and compare; writes nothing")
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)
    chosen = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))["chosen"]
    w, links = cached(Path(a.cache), log=log)
    related = OtherQuestions(w, links.index)
    log("questions and related markets loaded")
    if a.rebuild_check:
        return rebuild_check(w, related, chosen, a.rebuild_check, log)
    news, builder = searcher(open_index(a.index)), Builder(w, related, {})
    rows, line, ends = [], {}, {}
    for c in chosen:
        i = w.at[c["market_id"]]
        dates = [date.fromisoformat(d) for d in c["dates"]]
        rows += [row_for(w, builder, news, i, d, date.fromisoformat(c["deadline"])) for d in dates]
        line[c["event_id"]] = [None if p is None else round(p, 4) for p in own_line(w, i, dates)]
        settled = w.settled[i] < R.NEVER and w.outcome[i] in (0, 1)
        ends[c["event_id"]] = {"outcome": int(w.outcome[i]) if settled else None, "settled": R.day_of(int(w.settled[i])).isoformat() if settled else None}
        log(f"{c['event_id']}: {len(dates)} dates")
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    (OUT / "inputs.jsonl").write_bytes(data)
    (OUT / "market_line.json").write_text(json.dumps(line, indent=1) + "\n", encoding="utf-8")
    (OUT / "outcomes.json").write_text(json.dumps(ends, indent=1) + "\n", encoding="utf-8")
    log(f"{len(rows)} rows, SHA-256 {hashlib.sha256(data).hexdigest()}")
    return 0


def rebuild_check(w: World, related: Related, chosen: list, n: int, log) -> int:
    """Builds rows from a world in which every later price, result, market and closing time is deleted. They must equal the frozen ones."""
    import copy
    rows = [json.loads(x) for x in (OUT / "inputs.jsonl").read_text(encoding="utf-8").split("\n") if x]
    rows.sort(key=lambda r: hashlib.sha256(("rebuild|" + r["id"]).encode()).hexdigest())
    market, bad = {c["event_id"]: c["market_id"] for c in chosen}, 0
    for r in rows[:n]:
        day = date.fromisoformat(r["as_of"])
        past = w.truncated(R.ts(day))
        rel = copy.copy(related)
        rel._pair, rel._places = {}, {}
        rel.cut_to(past)
        i = w.at[market[r["event_id"]]]
        got = row_for(past, Builder(past, rel, {}), lambda *_: r["facts"]["news"], i, day, date.fromisoformat(r["deadline"]))
        same = json.dumps(got, ensure_ascii=False) == json.dumps(r, ensure_ascii=False)
        bad += not same
        log(f"{r['id']}: {'same' if same else 'DIFFERENT'}")
    log(f"{n} rows rebuilt without the future, {bad} different")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
