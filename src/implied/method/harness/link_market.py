"""A link of a chain that starts from a market which ignores the links before it (item A14; opt-in, implemented and unit-tested, NOT tested on real questions).

A chain multiplies P(A) x P(B given A). If link B starts from a market that asks "will B happen?" without the condition, that price is P(B), and it is used as if it
were P(B given A). The product is right; the number put into it is not. The repair keeps the market's price as the average of the two worlds:

    P(B) = P(A) x P(B given A) + (1 - P(A)) x P(B given not A)

The model says one thing only, in words: how much A changes B, which way, and why. A word stands for a distance in log-odds between the two worlds (``SIZES``), and
code solves for P(B given A). P(A) is the finished chance of all links before B. A distance in log-odds keeps both worlds between 0 and 100% by itself. The one answer that can fail is
"cannot happen without it" (P(B given not A) = 0): then P(B given A) = P(B) / P(A), and if that is not below 100% the answer is refused and nothing changes.

It works on a finished forecast and writes a second one beside it (``<folder>/link_market``); the first stays as it is. Never used in the big comparison.

    py -m implied.method.harness.link_market scan <folder> [<folder> ...]          which finished forecasts have such a link (no model)
    py -m implied.method.harness.link_market apply <folder> --answer answer.json   the sums and a new report, from a given answer (no model)
    py -m implied.method.harness.link_market ask <folder> --model ollama:<name>    the model answers, then the same
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Callable, Optional

from ..arithmetic import logit
from .agree import left_over
from .reason import MAX_SENTENCE, _is_num, _obj, _pct, _suggested, finish_parts
from .find import names_ticker
from .sentences import number_errors, timing_errors, voice_errors

__all__ = ["LinkMarketError", "SIZES", "links", "solve", "split", "prompt", "schema", "errors", "apply", "scan"]

PROMPT_VERSION = "link-market-v2"
SIZES = {"slightly": 0.2, "somewhat": 0.5, "much": 1.0, "very much": 1.75}   # log-odds between the two worlds
NO, ONLY = "no difference", "cannot happen without it"
TOWARDS = ("more likely", "less likely", NO, ONLY)
ANSWERS = [(NO, None), *[(d, k) for d in TOWARDS[:2] for k in SIZES]]
TOP = 0.99                                                                    # a link that has to be almost certain to fit the price is refused


class LinkMarketError(ValueError):
    """The answer does not fit the market's price or the stored forecast; the forecast stays as it was."""


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def links(pack: dict) -> list:
    """The parts with this fault: in a chain, not the first, under a condition, started from a market. A market on the whole question is none."""
    if pack.get("structure") != "chain":
        return []
    return [p for k, p in enumerate(pack["parts"]) if k and p.get("given") and p["start"]["kind"] == "market" and p["id"] not in (pack.get("link_market") or {})]


def solve(price: float, before: float, gap: float) -> float:
    """P(B given A): the x with before * x + (1 - before) * y = price, where y lies ``gap`` in log-odds below x. One solution, found by halving."""
    if not (0 < price < 1 and 0 < before <= 1) or not math.isfinite(gap):
        raise LinkMarketError("a price and a chance must lie between 0 and 1")
    lo, hi = logit(price) - abs(gap) - 1e-9, logit(price) + abs(gap) + 1e-9
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if before * _sig(mid) + (1 - before) * _sig(mid - gap) < price else (lo, mid)
    return _sig((lo + hi) / 2)


def split(price: float, before: float, towards: str, size: Optional[str] = None) -> tuple:
    """(P(B given A), P(B given not A)) for an answer in words."""
    if towards == NO:
        return price, price
    if towards == ONLY:
        x = price / before
        if x > TOP:
            raise LinkMarketError(f"if this could not happen without the earlier step, the market's {_pct(price)} would not fit with our {_pct(before)} for that step")
        return x, 0.0
    if towards not in TOWARDS or size not in SIZES:
        raise LinkMarketError(f"unknown answer: {towards!r}, {size!r}")
    gap = SIZES[size] * (1 if towards == "more likely" else -1)
    x = solve(price, before, gap)
    return x, _sig(logit(x) - gap)


# ------------------------------------------------------------------ the question to the model
def schema() -> dict:
    s = {"type": "string"}
    return _obj({"links": {"type": "array", "items": _obj({"part": s, "why": s, "towards": {"type": "string", "enum": list(TOWARDS)}, "size": {"type": "string", "enum": [*SIZES, ""]}})}})


PROMPT = """A forecast is a chain of steps that are multiplied. Some steps start from the price of a prediction market that asks about the step WITHOUT the steps before it. \
We need to know how much the earlier steps change such a step. A program does the sums.

{links}

For each of these steps, compare two worlds: one in which everything before it happened, and one in which it did not. In which world is the step more likely, and by how much?
- "towards": "more likely" if the step is more likely in the world where the earlier steps happened, "less likely" if it is less likely there, "{no}" if you see no good reason either way, \
"{only}" if the step is impossible in the other world.
- "size": slightly, somewhat, much or very much; empty for "{no}" and "{only}".
- The direction is often not obvious: a new leader can lift a party, and an unpopular one can hold on. Argue it, and choose "{no}" if you can't.
- The evidence under "already counted" is in the forecast already. Do not use it as your reason again.
- "why": one plain sentence for a reader who has never seen this project, without any number or percentage. Write "we", never "I".
Everything is as of {as_of}. Answer with one JSON object and nothing else:
{{"links": [{{"part": "<part id>", "why": "<one sentence>", "towards": "<one of the four>", "size": "<a size, or empty>"}}]}}"""


def prompt(pack: dict, record: dict) -> str:
    out = []
    for p in links(pack):
        k = [x["id"] for x in pack["parts"]].index(p["id"])
        out.append({"part": p["id"], "step": p["question"], "comes after": [x["question"] for x in pack["parts"][:k]], "market": p["start"]["source_label"],
                    "already counted": [e["reason"] for e in record["evidence"] if e["enabled"] and e.get("reason")]})
    return PROMPT.format(links=json.dumps(out, ensure_ascii=False, indent=1), no=NO, only=ONLY, as_of=pack["as_of"])


def may_ask(pack: dict, result: dict, text: str) -> bool:
    """False when the first run or its count of past cases had seen odds on the question, or the prompt names a market that was hidden from it: its reasons are part of the prompt."""
    seen = ((result.get("harness") or {}).get("answer_hidden") or {}).get("ok") is False or (result.get("price_seen") or {}).get("where") == "count"
    return not seen and not any(names_ticker(t, text, pack.get("sisters")) for t in (pack.get("denied") or {}).get("tickers") or [])


def errors(raw, pack: dict) -> list:
    """What is wrong with an answer (empty = fine)."""
    if not isinstance(raw, dict) or not isinstance(raw.get("links"), list) or not all(isinstance(x, dict) for x in raw["links"]):
        return ["the reply is not one JSON object with 'links'"]
    want, got, errs = [p["id"] for p in links(pack)], [x.get("part") for x in raw["links"]], []
    if sorted(map(str, got)) != sorted(want):
        errs.append(f"'links' must hold exactly these parts, once each: {', '.join(want)}")
    q = pack["question"]
    base = [q["text"], q["resolution_criteria"], *[p["question"] for p in pack["parts"]]]
    for x in raw["links"]:
        who, why = str(x.get("part")), str(x.get("why") or "").strip()
        if x.get("towards") not in TOWARDS:
            errs.append(f"{who}: 'towards' must be one of: {'; '.join(TOWARDS)}")
        elif x["towards"] in (NO, ONLY):
            x["size"] = ""
        elif x.get("size") not in SIZES:
            errs.append(f"{who}: 'size' must be one of: {', '.join(SIZES)}")
        if not why or left_over(why):
            errs.append(f"{who}: 'why' is empty")
        elif len(why) > MAX_SENTENCE:
            errs.append(f"{who}: 'why' is too long (one sentence)")
        other = {"more likely": "less likely", "less likely": "more likely"}.get(x.get("towards"))
        if other and re.search(rf"\b{other}\b", why, re.I) and not re.search(rf"\b{x['towards']}\b", why, re.I):
            errs.append(f"{who}: 'towards' is \"{x['towards']}\", but 'why' only speaks of \"{other}\". Say in 'why' what makes the step {x['towards']}, or change 'towards'")
        errs += number_errors(f"{who}, why", why, base) + timing_errors(f"{who}, why", why) + voice_errors(f"{who}, why", why)
    return errs


# ------------------------------------------------------------------ the sums
def _words(towards: str, size: str) -> str:
    return {NO: "We see no difference", ONLY: "We take it that this cannot happen unless what comes before happens"}.get(towards) or f"We take it to be {size} {towards} if what comes before happens"


def _round(p: float) -> str:
    return f"{p:.0%}" if 0.01 <= p <= 0.99 else _pct(p)


def _sentence(why: str) -> str:
    why = why.strip()
    return why if why[-1:] in ".!?" else why + "."


def _new_start(p: dict, before: float, ans: dict) -> tuple:
    """(the start, what is kept about it in ``pack["link_market"]``: the record's own format does not change)."""
    s, t, z = p["start"], ans["towards"], ans.get("size") or None
    x, y = split(s["p"], before, t, z)
    ends = []
    for v in (s["lo"], s["hi"]):
        try:
            ends.append(split(v, before, t, z)[0])
        except LinkMarketError:                       # only at the far end of a wide "cannot happen without it"
            ends.append(TOP)
    note, first = str(s.get("note") or ""), s["sentence"]
    for old in ("The market does not assume our condition.", "The market asks this without our condition."):  # the second: harness-v0.4.5 and older
        note = note.replace(old, "").strip()
    first = first.replace(" It does not assume what comes before in the chain.", "").replace(", but does not assume what comes before in the chain", "")
    if t == NO:
        tail = f"It does not ask about what comes before in our chain. {_words(t, '')}, so we use its price as it is. {_sentence(ans['why'])}"
    else:
        tail = (f"That price covers both worlds: the one where what comes before happens and the one where it does not. {_words(t, z or '')}. {_sentence(ans['why'])} "
                f"So we start at {_pct(x)}, against {_pct(y) if y else '0%'} in the other world. Weighted by our {_pct(before)} for what comes before, the two give the market's price.")
    others = {f"{u} {w}" if u else w: [round(v, 6) for v in split(s["p"], before, w, u)] for w, u in ANSWERS}
    all_x = [v[0] for v in others.values()] + [x]
    tail += f" Another answer would let the step start anywhere from {_pct(min(all_x))} to {_pct(max(all_x))}. How much each word counts is our own choice; we have not measured it."
    return {**s, "p": x, "lo": min(ends[0], x), "hi": max(ends[1], x), "sentence": f"{first} {tail}", "note": note or None, "weak": True}, {
            "price": s["p"], "before": before, "towards": t, "size": z, "why": ans["why"].strip(), "if_not": y, "range": others, "prompt_version": PROMPT_VERSION}


def _shorten(items: list, known: dict, part: str, old: float, new: float) -> tuple:
    """Prices were weighed against the old start (log-odds ``old``). From the new one, each still pushes as hard as it did, but not past the point it says (or the point it had
    reached, if that is further). They are taken one after the other, so that together they stop at the furthest of them. Every step only rises with the start, so a higher start can
    never end in a lower chance. Changes ``items``; -> (ids that count less, ids that count no longer)."""
    less, gone, a, b = [], [], old, new
    for it in items:
        x = known.get(it.get("id"))
        if not (x and it.get("use") and it.get("part") == part and x["kind"] == "market_context" and not it.get("same_fact_as") and _is_num(it.get("log_lr")) and it["log_lr"]):
            continue
        s, push = _suggested(it, x), float(it["log_lr"])
        if s is None or not 0 < s < 1:
            continue
        far = max if push > 0 else min
        a += push
        aim = far(logit(s), a)
        now = max(0.0, min(push, aim - b)) if push > 0 else min(0.0, max(push, aim - b))
        b += now
        if abs(now) < 1e-9:
            it["use"], it["log_lr"] = False, 0
            it["why"] = "It was weighed against the old starting point. The new one is already at or past what this price says, so it does not count here."
            gone.append(it["id"])
        elif abs(now - push) > 1e-9:
            it["log_lr"] = now
            it["why"] = f"{_sentence(str(it.get('why') or 'This price still counts'))} It counts less than before, because the new starting point is closer to what this price says."
            less.append(it["id"])
    return less, gone


def apply(pack: dict, judgement: dict, answer: dict, finish: Callable[[dict, dict], dict]) -> dict:
    """The forecast with repaired starts, in the shape of ``finish_parts``. ``finish(pack, judgement)`` does the sums of the harness. Links are repaired in their order, because the
    chance of all links before one has to be finished first. Raises ``LinkMarketError`` when an answer does not fit; the caller then keeps the old forecast."""
    if errs := errors(answer, pack):
        raise LinkMarketError("; ".join(errs))
    todo = [p["id"] for p in links(pack)]
    if not todo:
        raise LinkMarketError("this forecast has no link that starts from a market without its condition")
    ans = {x["part"]: x for x in answer["links"]}
    pk, j = json.loads(json.dumps(pack)), json.loads(json.dumps(judgement))
    pk["record_id"] = f"{pk['record_id']}-link-market"
    known, said = {x["id"]: x for x in pk["market"]["items"]}, []
    for i in todo:
        res = finish(pk, j)
        if res["record"] is None:
            raise LinkMarketError("the sums of the stored forecast do not work out")
        done = {s["id"]: s["p"] for s in res["record"]["decomposition"]["sub_questions"]}
        k = [p["id"] for p in pk["parts"]].index(i)
        before = math.prod(done[p["id"]] for p in pk["parts"][:k])
        pk["parts"][k]["start"], kept = _new_start(pk["parts"][k], before, ans[i])
        pk["link_market"] = {**(pk.get("link_market") or {}), i: kept}
        if ans[i]["towards"] != NO:
            less, gone = _shorten(j["items"], known, i, logit(kept["price"]), logit(pk["parts"][k]["start"]["p"]))
            said += [f"link-market: {x} counts less" for x in less] + [f"link-market: {x} no longer counts" for x in gone]
    res = finish(pk, j)
    was, now = ({s["id"]: s["p"] for s in x["record"]["decomposition"]["sub_questions"]} for x in (finish(pack, judgement), res))
    for i in todo:  # prices share their say by how close each is to the start; with two or more that could turn the answer round
        if (now[i] - was[i]) * {"more likely": 1, "less likely": -1}.get(ans[i]["towards"], 0) < -1e-9:
            raise LinkMarketError(f"with the other prices of step {i} the answer would move the forecast the wrong way")
    res["judgement"] = j
    res["flags"] = [*res["flags"], *[f"link-market: {p['id']} starts at {_pct(p['start']['p'])} instead of the market's {_pct(pk['link_market'][p['id']]['price'])}" for p in pk["parts"]
                                     if p["id"] in todo and ans[p["id"]]["towards"] != NO], *said]
    return res


def spread(pack: dict, judgement: dict, answer: dict, finish: Callable[[dict, dict], dict]) -> tuple:
    """The lowest and the highest forecast that any answer about one of the links would give, the other links as answered."""
    qs = []
    for k, x in enumerate(answer["links"]):
        for w, u in [(x["towards"], x.get("size")), *ANSWERS]:
            try:
                qs.append(apply(pack, judgement, {"links": [*answer["links"][:k], {**x, "why": "An example.", "towards": w, "size": u or ""}, *answer["links"][k + 1:]]}, finish)["q"])
            except LinkMarketError:
                pass
    return min(qs), max(qs)


# ------------------------------------------------------------------ on a finished forecast
def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def stored_finish(pack: dict, record: dict) -> Callable[[dict, dict], dict]:
    """``finish_parts`` with the log of a stored record: the same model, tool calls and pages."""
    log = record["log"]
    own = 2 + len(pack["base_rate_outputs"]) + len(pack["news"]["calls"])  # what finish_parts writes itself, in front of the model's own calls
    seen_pages = log["retrieval_log"][len(pack["retrieval_log"]):]
    return lambda pk, j: finish_parts(pk, j, runner_id=log["runner_id"], model=log["model"], model_tool_log=log["tool_calls"][own:], model_retrieved=seen_pages,
                                      transcript_path=log.get("transcript_path"), started_at=log.get("started_at"))


def scan(folder) -> list:
    """Finished forecasts under ``folder`` with such a link: [{"folder", "part", "price", "given"}]. Reads pack.json only."""
    out = []
    for f in sorted(Path(folder).rglob("pack.json")):
        try:
            pack = _read(f)
        except (OSError, ValueError):
            continue
        if isinstance(pack, dict):
            out += [{"folder": str(f.parent), "part": p["id"], "price": p["start"]["p"], "given": p["given"]} for p in links(pack)]
    return out


def _fresh(folder: Path, name: str = "link_market") -> Path:
    """The folder of the new forecast. An earlier one is kept under another name."""
    out = folder / name
    if (out / "report.html").is_file():
        n = 1
        while (folder / f"{name}-{n}").exists():
            n += 1
        out.rename(folder / f"{name}-{n}")
    out.mkdir(exist_ok=True)
    return out


def run(folder, answer: dict, label: str = "EXPERIMENT: a link's market price split by the step before it (not tested)") -> dict:
    """Writes ``<folder>/link_market`` (record, pack, judgement, result, report) and -> the result. The stored forecast is read only."""
    from .assemble import write_outputs
    from .report import report_html
    from . import agree as A
    folder = Path(folder)
    pack, j, rec, old = (_read(folder / n) for n in ("pack.json", "judgement.json", "record.json", "result.json"))
    if old.get("valid") is not True:
        raise LinkMarketError("the stored forecast failed our own checks, and doing its sums again would hide that")
    finish = stored_finish(pack, rec)
    again = finish(pack, j)
    if again["q"] is None or abs(again["q"] - rec["q"]) > 1e-9:
        raise LinkMarketError(f"this code does not reproduce the stored forecast ({rec['q']:.4f} against {again['q'] if again['q'] is None else round(again['q'], 4)}): made by an older version, so nothing was changed")
    res = apply(pack, j, answer, finish)
    if (old.get("harness") or {}).get("answer_hidden"):
        res["harness"]["answer_hidden"] = old["harness"]["answer_hidden"]  # what the web search had shown is a fact of the first run
    if old.get("price_seen"):
        res["price_seen"] = old["price_seen"]
    lo, hi = spread(pack, j, answer, finish)
    new, pk, j2 = res["record"], res.pop("pack"), res.pop("judgement")
    if A.because_conflict(new["story"]["because"], new["q"], new["question"]["text"]):
        new["story"]["because"] = j2["because"] = A.code_because(new)
    label += f". Depending on this one judgement, the forecast would be anywhere from {_round(lo)} to {_round(hi)}; it was {_round(rec['q'])} before"
    out = _fresh(folder)
    (out / "answer.json").write_text(json.dumps(answer, ensure_ascii=False, indent=1), encoding="utf-8")
    write_outputs(out, pk, res, j2, {"link_market": {"was": rec["q"], "now": new["q"], "lowest": lo, "highest": hi, "prompt_version": PROMPT_VERSION}})
    result = _read(out / "result.json")
    (out / "report.html").write_text(report_html(new, result, pk, j2, label=label), encoding="utf-8")
    return {"was": rec["q"], "now": new["q"], "lowest": lo, "highest": hi, "valid": res["valid"], "failed": res["failed"], "flags": res["flags"], "folder": str(out)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("scan")
    s.add_argument("folders", nargs="+")
    s = sub.add_parser("apply")
    s.add_argument("folder")
    s.add_argument("--answer", required=True)
    s = sub.add_parser("ask")
    s.add_argument("folder")
    s.add_argument("--model", required=True)
    a = ap.parse_args(argv)
    if a.what == "scan":
        for x in (y for f in a.folders for y in scan(f)):
            print(f"{x['folder']}: link {x['part']} starts at {_pct(x['price'])} from a market that ignores: {x['given']}")
        return 0
    if a.what == "apply":
        answer = _read(Path(a.answer))
    else:
        from .cli import judge_backend
        from .run4 import _Asker
        folder = Path(a.folder)
        pack, rec = _read(folder / "pack.json"), _read(folder / "record.json")
        if not links(pack):
            print("nothing to repair: no link starts from a market without its condition")
            return 0
        p = prompt(pack, rec)
        if _read(folder / "result.json").get("valid") is not True:
            print("the forecast stays as it was: it failed our own checks")
            return 2
        if not may_ask(pack, _read(folder / "result.json"), p):
            print("the forecast stays as it was: its reasons may hold the price of the hidden market, so no model is asked")
            return 2
        kind, be = judge_backend(a.model)
        asker = _Asker(kind, be, _fresh(folder), pack["as_of"], None)
        answer = asker.ask("link-market", p, schema())
        if errs := errors(answer, pack):
            answer = asker.repair(p, errs, schema(), "repair-link-market")
    try:
        got = run(a.folder, answer)
        print(json.dumps(got, ensure_ascii=False, indent=1))
        if not got["valid"]:
            print(f"the new forecast does not pass our checks ({', '.join(map(str, got['failed']))}): do not use it. The first one is unchanged")
            return 3
    except LinkMarketError as e:
        print(f"the forecast stays as it was: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
