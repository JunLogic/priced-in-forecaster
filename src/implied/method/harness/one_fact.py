"""One fact under several names: a second look at a finished forecast (item A20; opt-in, implemented and unit-tested, accuracy NOT tested).

The judge weighs every report by itself. When three reports rest on one fact (three outlets expect the same quota to fill early), the fact pushes three times. The judge is told to
avoid that and often does not: readers found it on several pages of the Asia brief. Here a model that did not write the forecast gets the list of what was counted, without
the sizes and without the result, and says only which items rest on one fact and what each further one adds, in words. Code does the rest: the strongest item of a group keeps its
full push, and each other one keeps ``ADDS`` of its own. No push grows or changes its direction; if the sums would do that, the forecast stays as it was.

It writes a second forecast beside the first (``<folder>/one_fact``); the first stays as it is.

    py -m implied.method.harness.one_fact ask <folder> --model claude:sonnet   the model answers, then the sums and a new report
    py -m implied.method.harness.one_fact apply <folder> --answer answer.json      the same from a given answer (no model)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Callable

from .agree import item_conflict, left_over
from .link_market import _read, _round, _sentence, may_ask, stored_finish
from .reason import MAX_SENTENCE, _obj
from .sentences import number_errors, timing_errors, voice_errors

__all__ = ["OneFactError", "ADDS", "counted", "prompt", "schema", "errors", "apply", "run"]

PROMPT_VERSION = "one-fact-v1"
ADDS = {"nothing": 0.0, "a little": 0.25, "half": 0.5}      # what a further item keeps of its push; our own choice, not measured
LEFT = {"nothing": "so it does not count again", "a little": "so it counts a quarter", "half": "so it counts half"}


class OneFactError(ValueError):
    """The answer does not fit the stored forecast; the forecast stays as it was."""


def counted(pack: dict, record: dict) -> list:
    """What moved the forecast and can be grouped. A size that the program worked out from the question's own event is not the model's to change."""
    by_code = {x["id"] for x in pack["market"]["items"] if x["kind"] == "market_implied"}
    return [e for e in record["evidence"] if e["enabled"] and e["log_lr"] and e["id"] not in by_code]


def groupable(pack: dict, record: dict) -> bool:
    side = [(e["part"], e["log_lr"] > 0) for e in counted(pack, record)]
    return len(set(side)) < len(side)


# ------------------------------------------------------------------ the question to the model
def schema() -> dict:
    s = {"type": "string"}
    more = _obj({"id": s, "adds": {"type": "string", "enum": list(ADDS)}, "why": s})
    return _obj({"groups": {"type": "array", "items": _obj({"fact": s, "first": s, "others": {"type": "array", "items": more}})}})


PROMPT = """A forecast was made by weighing pieces of evidence one by one and adding up their pushes. That goes wrong when several pieces rest on ONE underlying fact: \
the fact is then counted several times. You did not make this forecast. Find such cases. A program does the sums.

{view}

Two items rest on one fact when knowing the first already tells you most of what the second says about the answer. Signs of it:
- two outlets, or an outlet and an expert, report or repeat the same event, plan, figure or forecast;
- one item is the cause, the result or a detail of the other ("the bill passed" and "the ban in the bill lasts 18 months"; "the seats are empty" and "nobody was added");
- several people expect the same outcome because of the same known reason.
They do NOT rest on one fact only because they are about the same topic, person or country, or because they push the same way: two independent reasons for the same answer both count.

For each case give one group:
- "fact": the shared fact in one plain sentence, without a percentage.
- "first": the id of the item that says the most about it.
- "others": each further item, with what it still adds once the first is known: "nothing" (the same news again), "a little" (a detail) or "half" (partly news of its own); and "why" in one \
plain sentence for a reader who has never seen this project: what the two share. No item ids in a sentence. Write "we", never "I".
Items of a group stand in the same part and push the same way. An item belongs to one group at most. If nothing is counted twice, answer with an empty list: that is a common and good answer.
Everything is as of {as_of}. Answer with one JSON object and nothing else:
{{"groups": [{{"fact": "<one sentence>", "first": "<id>", "others": [{{"id": "<id>", "adds": "<nothing, a little or half>", "why": "<one sentence>"}}]}}]}}"""


def prompt(pack: dict, record: dict) -> str:
    q = pack["question"]
    view = {"question": q["text"], "rules": q["resolution_criteria"], "parts": [{"id": p["id"], "question": p["question"], "start": p["start"]["sentence"]} for p in pack["parts"]],
            "counted": [{"id": e["id"], "part": e["part"], "pushes": "up" if e["log_lr"] > 0 else "down", "date": str(e["published_at"])[:10], "source": e["source_label"], "name": e["name"],
                         "claim": e["claim"], "learned": e["learned"], "why it counts": e["why"]} for e in counted(pack, record)]}
    return PROMPT.format(view=json.dumps(view, ensure_ascii=False, indent=1), as_of=pack["as_of"])


def errors(raw, pack: dict, record: dict) -> list:
    """What is wrong with an answer (empty = fine)."""
    if not isinstance(raw, dict) or not isinstance(raw.get("groups"), list):
        return ["the reply is not one JSON object with 'groups'"]
    known, errs, used = {e["id"]: e for e in counted(pack, record)}, [], set()
    q = pack["question"]
    base = [q["text"], q["resolution_criteria"], *[p["question"] for p in pack["parts"]], *[e["claim"] for e in known.values()]]

    def sentence(who: str, s) -> None:
        s = s.strip() if isinstance(s, str) else ""
        if ids := [i for i in known if re.search(rf"\b{re.escape(i)}\b", s)]:
            errs.append(f"{who} names {', '.join(ids)}; say it in words")
        if not s or left_over(s):
            errs.append(f"{who} is empty")
        elif len(s) > MAX_SENTENCE:
            errs.append(f"{who} is too long (one sentence)")
        errs.extend(number_errors(who, s, base) + timing_errors(who, s) + voice_errors(who, s))

    for n, g in enumerate(raw["groups"], 1):
        if not isinstance(g, dict) or not isinstance(g.get("others"), list) or not g["others"] or not all(isinstance(x, dict) for x in g["others"]):
            errs.append(f"group {n}: needs 'first' and at least one item in 'others'")
            continue
        sentence(f"group {n}: 'fact'", g.get("fact"))
        ids = [str(g.get("first")), *[str(x.get("id")) for x in g["others"]]]
        for i in ids:
            if i not in known:
                errs.append(f"group {n}: {i} is not in the list of counted items")
            elif i in used:
                errs.append(f"{i} stands in the answer twice")
            used.add(i)
        if len({(known[i]["part"], known[i]["log_lr"] > 0) for i in ids if i in known}) > 1:
            errs.append(f"group {n}: its items must stand in one part and push the same way")
        for x in g["others"]:
            if str(x.get("adds")) not in ADDS:
                errs.append(f"{x.get('id')}: 'adds' must be one of: {', '.join(ADDS)}")
            sentence(f"{x.get('id')}: 'why'", x.get("why"))
            if str(x.get("id")) in known and (odd := item_conflict({"why": x.get("why")}, known[str(x["id"])]["log_lr"], q["text"])):
                errs.append(f"{x['id']}: {odd}")
    return errs


# ------------------------------------------------------------------ the sums
def apply(pack: dict, judgement: dict, record: dict, answer: dict, finish: Callable[[dict, dict], dict]) -> dict:
    """The forecast in which repeats of a fact count less, in the shape of ``finish_parts``. The item with the largest push keeps it, whichever one the model named first: otherwise a small
    item put first would take most of the fact away."""
    if errs := errors(answer, pack, record):
        raise OneFactError("; ".join(errs))
    ev = {e["id"]: e for e in record["evidence"]}
    size = {i: abs(e["log_lr"]) for i, e in ev.items()}
    want = {i: e["log_lr"] if e["enabled"] else 0.0 for i, e in ev.items()}      # what each item may count in the end: what it counted, times its share
    pk, j, said = json.loads(json.dumps(pack)), json.loads(json.dumps(judgement)), []
    pk["record_id"] = f"{pk['record_id']}-one-fact"
    items = {it["id"]: it for it in j["items"]} | {f"w{k}": w for k, w in enumerate(j.get("web_items") or [], 1)}
    for g in answer["groups"]:
        # first: nothing taken away. If another item is stronger, the two change places: the weaker one keeps what the stronger would have kept
        adds = {x["id"]: x for x in g["others"]}
        top = max([g["first"], *adds], key=lambda i: (size[i], i == g["first"]))
        swapped = top != g["first"]
        if swapped:
            adds[g["first"]] = {**adds.pop(top), "id": g["first"]}
        for i, x in adds.items():
            share = ADDS[x["adds"]]
            want[i] *= share
            items[i]["log_lr"] = float(items[i]["log_lr"]) * share
            # after a change of places the model's sentence was written about another pair, so the shared fact itself stands there
            items[i]["why"] = f"{_sentence(g['fact'] if swapped else x['why'])} That fact is counted under “{ev[top]['name']}”, {LEFT[x['adds']]}."
            said.append(f"one-fact: {i} shares a fact with {top}, {LEFT[x['adds']]}")
    # The sums have rules of their own (a cap on a thin price, "the same story as another item"). They may not turn "a quarter" into something else, or bring back an item that
    # did not count before.
    for _ in range(6):
        res = finish(pk, j)
        if res.get("record") is None:
            raise OneFactError("the sums do not work out with these groups")
        off = {e["id"]: e["log_lr"] if e["enabled"] else 0.0 for e in res["record"]["evidence"]}
        off = {i: v for i, v in off.items() if abs(v - want.get(i, 0.0)) > 1e-9}
        if not off:
            break
        for i, v in off.items():
            if i not in items or not v:
                raise OneFactError(f"{i} would count {v:+.2f} instead of {want.get(i, 0.0):+.2f}")
            if want.get(i, 0.0):
                items[i]["log_lr"] = float(items[i]["log_lr"]) * want[i] / v
            else:
                items[i]["use"] = False
    else:
        raise OneFactError(f"the sums do not give {', '.join(off)} the share that was meant")
    res["judgement"], res["flags"] = j, [*res["flags"], *said]
    return res


def run(folder, answer: dict, label: str = "EXPERIMENT: repeats of one fact count less (accuracy not tested)") -> dict:
    """Writes ``<folder>/one_fact`` (record, pack, judgement, result, report) and -> the result. The stored forecast is read only."""
    from . import agree as A
    from .assemble import write_outputs
    from .link_market import _fresh
    from .report import report_html
    folder = Path(folder)
    pack, j, rec, old = (_read(folder / n) for n in ("pack.json", "judgement.json", "record.json", "result.json"))
    if old.get("valid") is not True:
        raise OneFactError("the stored forecast failed our own checks, and doing its sums again would hide that")
    finish = stored_finish(pack, rec)
    again = finish(pack, j)
    if again["q"] is None or abs(again["q"] - rec["q"]) > 1e-9:
        raise OneFactError("this code does not reproduce the stored forecast: made by an older version, so nothing was changed")
    res = apply(pack, j, rec, answer, finish)
    if (old.get("harness") or {}).get("answer_hidden"):
        res["harness"]["answer_hidden"] = old["harness"]["answer_hidden"]  # what the web search had shown is a fact of the first run
    if old.get("price_seen"):
        res["price_seen"] = old["price_seen"]                              # and so are the odds it had read: the new report must say so too
    new, pk, j2 = res["record"], res.pop("pack"), res.pop("judgement")
    if A.because_conflict(new["story"]["because"], new["q"], new["question"]["text"]):
        new["story"]["because"] = j2["because"] = A.code_because(new)
    out = _fresh(folder, "one_fact")
    (out / "answer.json").write_text(json.dumps(answer, ensure_ascii=False, indent=1), encoding="utf-8")
    write_outputs(out, pk, res, j2, {"one_fact": {"was": rec["q"], "now": new["q"], "prompt_version": PROMPT_VERSION}})
    (out / "report.html").write_text(report_html(new, _read(out / "result.json"), pk, j2, label=f"{label}. It was {_round(rec['q'])} before"), encoding="utf-8")
    return {"was": rec["q"], "now": new["q"], "groups": len(answer["groups"]), "valid": res["valid"], "failed": res["failed"], "flags": res["flags"], "folder": str(out)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("ask", "apply"))
    ap.add_argument("folder")
    ap.add_argument("--answer")
    ap.add_argument("--model")
    a = ap.parse_args(argv)
    folder = Path(a.folder)
    if a.what == "apply":
        answer = _read(Path(a.answer))
    else:
        from .cli import judge_backend
        from .link_market import _fresh
        from .run4 import _Asker
        pack, rec = _read(folder / "pack.json"), _read(folder / "record.json")
        if not groupable(pack, rec):
            print("nothing to do: no two items push the same way")
            return 0
        p = prompt(pack, rec)
        if not may_ask(pack, _read(folder / "result.json"), p):
            print("the forecast stays as it was: its reasons may hold the price of the hidden market, so no model is asked")
            return 2
        kind, be = judge_backend(a.model)
        asker = _Asker(kind, be, _fresh(folder, "one_fact"), pack["as_of"], None)
        answer = asker.ask("one-fact", p, schema())
        if errs := errors(answer, pack, rec):
            answer = asker.repair(p, errs, schema(), "repair-one-fact")
    try:
        got = run(folder, answer)
    except OneFactError as e:
        print(f"the forecast stays as it was: {e}")
        return 2
    print(json.dumps(got, ensure_ascii=False, indent=1))
    return 0 if got["valid"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
