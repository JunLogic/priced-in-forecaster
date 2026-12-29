"""P(X) = P(X|A) P(A) + P(X|B) P(B): a question split by one big unknown (item A13, step 4; opt-in, implemented and unit-tested, NOT tested on real questions).

The unknown is always ONE event on Kalshi of which at most one outcome can happen ("who wins the next Australian election?"). That is what keeps the scenarios apart:

* **They cannot overlap.** Every scenario is a group of outcomes of that one event, and an outcome may stand in one group only.
* **They add up to 100%.** Code takes the outcomes' prices. What is not named, has no usable price, is not listed, or "none of them" goes into a last scenario, "anything else". If the prices
  add up to more than 100%, each is scaled down; then nothing is left for the outcomes without a usable price, and the page names them. If the sum is too far from 100% (``TOTAL``), or outcomes
  without a usable price carry much (``MOST_UNPRICED``), the event is not used.

The model picks the event and the groups from the titles, without a price. Then it says, three times, how likely Yes is IF a scenario happens, with a reason; the middle answer counts. Code
multiplies and adds. The model never sees our forecast, the chances of the scenarios, or the price of the question's own market. An event that holds that market is not offered: code looks for it again
in the snapshot at hand, also when the first forecast was allowed to see it. News that quotes betting prices is left out of the judge's prompt.

It works on a finished forecast and writes beside it (``<folder>/scenarios``); the first stays as it is. Never used in the big comparison.

A stored answer names the question, the snapshot and the market behind every id, and is refused for any other.

    py -m implied.method.harness.scenarios offer <folder> --snapshot DIR                       which events could be the unknown (no model)
    py -m implied.method.harness.scenarios ask <folder> --snapshot DIR --model claude          the model answers (1 + 3 calls), then the sums and a page
    py -m implied.method.harness.scenarios apply <folder> --snapshot DIR --answer answer.json  the same from a given answer (no model)
"""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
from pathlib import Path
from typing import Optional, Sequence

from .agree import left_over
from .explain import day, pct_text
from .find import offer as shown_to_model, queries_of, same_question, search_events
from .link_market import may_ask
from .market import market_url
from .odds_seen import _BETTING, _PAYS
from .reason import MAX_SENTENCE, MAX_START_SPREAD, _has_money, _is_num, _obj
from .sentences import number_errors, timing_errors, voice_errors

__all__ = ["ScenarioError", "events", "choose_prompt", "choose_errors", "judge_prompt", "judge_errors", "chances", "combine", "run", "page"]

PROMPT_VERSION = "scenarios-v2"  # v2: the judge sees the date and rule of the unknown; the chooser declines an event that only asks the question again
TOTAL = (0.85, 1.25)        # the prices of one event's outcomes must add up to about 100%; the middle half of our snapshot's events lies between 91 and 104%
MOST, VOTES = 3, 3          # named scenarios; judge calls
MAX_EVENTS = 12
REST = "rest"
FLOOR = 0.005
MOST_UNPRICED = 0.10        # listed outcomes without a usable price may together stand at 10% at most, by their last quotes
ELSE = "anything else"
NOBODY = "none of these, or something that the market does not list"


class ScenarioError(ValueError):
    """The question cannot be split this way; the forecast stays as it was."""


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def _pct(p: float) -> str:
    """As everywhere else, but a scenario may also make the answer certain: 0% and 100% are real here."""
    return pct_text(p) if 0 < p < 1 else f"{p:.0%}"


def _whole(x: float) -> int:
    """Whole points, halves up, exactly as ``pct_text`` does it."""
    return math.floor(100 * x + 0.5)


def _stop(s: str) -> str:
    s = str(s).strip()
    return s if s[-1:] in ".!?" else s + "."


# ------------------------------------------------------------------ the unknown
def usable(rows: Sequence[dict], as_of: int = 0) -> bool:
    """An open event with one winner at most, a real price for at least two outcomes, a sum near 100%, and little on the outcomes without a real price."""
    ok = [r for r in rows if _priced(r)]
    lost = sum(float(r["price"]) for r in rows if not _priced(r) and _is_num(r.get("price")) and r["price"] > 0)
    return len(ok) >= 2 and bool(rows[0].get("mutually_exclusive")) and TOTAL[0] <= sum(r["price"] for r in ok) <= TOTAL[1] and lost <= MOST_UNPRICED \
        and all(r["close_time"] > as_of for r in ok if r.get("close_time"))


def hidden(snap, pack: dict) -> set:
    """Every market that asks the question: what the first run hid, and what code finds in THIS snapshot (the first run hides nothing when it was allowed to see the price)."""
    q = pack["question"]
    target = snap.by_ticker.get((pack.get("_target") or {}).get("ticker") or q.get("market_ticker") or "")
    return {*((pack.get("denied") or {}).get("tickers") or []), *same_question(snap, q, target)["tickers"], *([target["ticker"]] if target else []),
            *(same_question(snap, q, None)["tickers"] if target and not q.get("event_ticker") else [])}


def unpriced(snap, event: str) -> list:
    """The names of the listed outcomes that have no usable price, or are listed without any row."""
    rows = snap.by_event[event]
    have = {r["ticker"] for r in rows if _priced(r)}
    names = {r["ticker"]: _outcome(r) for r in rows}
    for m in (snap.events.get(event) or {}).get("markets") or []:
        names.setdefault(m["ticker"], (m.get("yes_sub_title") or m.get("title") or "").strip())
    return [n for t, n in names.items() if t not in have and n]


def _priced(r: dict) -> bool:
    p, bid, ask = r.get("price"), r.get("bid"), r.get("ask")
    return _is_num(p) and 0 < p < 1 and _is_num(bid) and _is_num(ask) and bid <= p <= ask and ask - bid <= MAX_START_SPREAD and _has_money(r)


def events(snap, pack: dict) -> tuple:
    """(what the model may choose from, {event id: its rows}). No price is shown. An event with a hidden market is left out whole: its other outcomes give the hidden price away."""
    denied = hidden(snap, pack)
    target = pack["question"].get("event_ticker")
    found = search_events(snap, queries_of(pack["question"]["text"], pack["plan"]["parts"]), denied, max_events=60)
    keep = []
    for e in found:
        rows = snap.by_event[e["event"]]
        if e["event"] != target and not any(r["ticker"] in denied for r in rows) and usable(rows, snap.as_of):
            keep.append({"event": e["event"], "rows": [r for r in rows if _priced(r)]})
    out, by = [], {}
    for k, e in enumerate(keep[:MAX_EVENTS], 1):
        d = shown_to_model([e], ())[0][0]
        outs = [{"id": f"e{k}.{i}", "outcome": _outcome(r)} for i, r in enumerate(e["rows"], 1)]
        by[f"e{k}"] = {x["id"]: r for x, r in zip(outs, e["rows"])}
        out.append({"id": f"e{k}", "event": d["event"], "closes": d["closes"], "rule_of_first": d["rule_of_first"], "outcomes": outs,
                    **({"also_listed": u} if (u := unpriced(snap, e["event"])) else {})})
    return out, by


S = {"type": "string"}
CHOOSE_SCHEMA = _obj({"event": S, "why": S, "scenarios": {"type": "array", "items": _obj({"name": S, "outcomes": {"type": "array", "items": S}})}})
JUDGE_SCHEMA = _obj({"scenarios": {"type": "array", "items": _obj({"id": S, "why": S, "chance_of_yes": {"type": "number"}})}})

CHOOSE = """We want to answer a yes/no question by splitting it into scenarios: how likely is each scenario, and how likely is Yes if it happens? A program does the sums.

Question: {question}
What counts as Yes: {rules}
Last day: {deadline}

These events are traded on a prediction market. In each, at most one outcome can happen. You see no prices on purpose.
{events}

Is there ONE event whose outcome decides most of the question? If so, choose it and group its outcomes into one to {most} scenarios.
- "event": the id of the event, or "" if none of them decides much. An empty answer is a good answer: a split that does not matter only adds noise.
- Do not choose an event that only asks our question again in other words. It would hand us somebody else's answer instead of a split.
- "why": one plain sentence on why the question hangs on this event (or why none fits). No numbers.
- "scenarios": each with a short "name" a newspaper reader understands ("Labor wins the election") and "outcomes": the ids that belong to it. An id may stand in one scenario only.
- Put outcomes together when Yes is about equally likely in them. What you do not name goes into one more scenario, "anything else", so do not use that name. Outcomes under "also_listed" have no id and always go there.
Answer with one JSON object and nothing else."""

JUDGE = """We answer a yes/no question by scenarios. For each scenario below, take it as given that it happens. How likely is Yes then?

Question: {question}
What counts as Yes: {rules}
Last day: {deadline}
Everything is as of {as_of}.

The unknown: {event}
It is settled by {closes} at the latest. Rule, for its first outcome: {rule}
Scenarios:
{scenarios}

What earlier work on this question found:
{facts}

- "chance_of_yes": from 0 to 100, the chance of Yes IF the scenario happens. Use 0 or 100 only if the scenario makes the answer certain by the rules above.
- Do not say how likely the scenario itself is. That comes from elsewhere.
- Think of what still has to happen after the scenario, and of what must be true besides it.
- "It happens" means at any time until the unknown is settled. If that can be after our last day, count the cases in which it comes too late for a Yes.
- "why": one or two plain sentences for a reader who has never seen this project: what makes Yes likely or unlikely in this scenario. No number or percentage in it. Write "we", never "I".
Answer with one JSON object that holds every scenario id once, and nothing else:
{{"scenarios": [{{"id": "<id>", "why": "<reason>", "chance_of_yes": <0 to 100>}}]}}"""


def choose_prompt(pack: dict, shown: list) -> str:
    q = pack["question"]
    return CHOOSE.format(question=q["text"], rules=q["resolution_criteria"], deadline=q["deadline"], events=json.dumps(shown, ensure_ascii=False, indent=1), most=MOST)


def choose_errors(raw, by: dict) -> list:
    """What is wrong with a choice (empty = fine; an empty event is fine too)."""
    if not isinstance(raw, dict) or not isinstance(raw.get("event"), str) or not isinstance(raw.get("why", ""), str) or not isinstance(raw.get("scenarios"), list) or not all(
            isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("outcomes"), list) and all(isinstance(o, str) for o in x["outcomes"]) for x in raw["scenarios"]):
        return ["the reply is not one JSON object with 'event', 'why' and 'scenarios' (names and ids as text)"]
    if raw.get("event") == "":
        return []
    if raw.get("event") not in by:
        return [f"'event' must be one of: {', '.join(by)}, or empty"]
    known, errs, seen = by[raw["event"]], [], []
    if not 1 <= len(raw["scenarios"]) <= MOST:
        errs.append(f"give one to {MOST} scenarios")
    for x in raw["scenarios"]:
        name = str(x.get("name") or "").strip()
        if not name or left_over(name) or len(name) > 80:
            errs.append("every scenario needs a short name")
        elif name.lower().strip(" .") in (ELSE, REST):
            errs.append(f"'{name}' is added by the program: leave those outcomes out")
        errs += number_errors("name", name, [q for q in (r.get("event_title") for r in known.values()) if q] + [_outcome(r) for r in known.values()])
        if not x["outcomes"] or any(o not in known for o in x["outcomes"]):
            errs.append(f"'{name}': outcomes must be ids of {raw['event']}")
        seen += x["outcomes"]
    if len(seen) != len(set(seen)):
        errs.append("an outcome stands in two scenarios, so they would overlap")
    if len({str(x.get("name")).strip().lower() for x in raw["scenarios"]}) != len(raw["scenarios"]):
        errs.append("two scenarios have the same name")
    why = raw.get("why", "").strip()
    if not why or left_over(why):
        errs.append("'why' is empty")
    return errs + number_errors("why", why, [r.get("event_title") or "" for r in known.values()]) + voice_errors("why", why)


def chances(choice: dict, by: dict, others: Sequence[str] = ()) -> dict:
    """{"rows": [{"id", "name", "outcomes", "p"}], "sum": what the prices added up to, "no_room": [names]}. The p add up to 1. The last row is "anything else" if a priced outcome was not named or
    the prices leave room; ``others`` (listed, but without a usable price) belong to it. If the prices leave no room for them, they are in "no_room", so that the page can say it."""
    known = by[choice["event"]]
    total = sum(r["price"] for r in known.values())
    if not TOTAL[0] <= total <= TOTAL[1]:
        raise ScenarioError(f"the prices of the outcomes add up to {total:.0%}, too far from 100%")
    scale, rows, used = max(1.0, total), [], set()
    for k, x in enumerate(choice["scenarios"], 1):
        if used & set(x["outcomes"]):
            raise ScenarioError("the scenarios overlap")
        used |= set(x["outcomes"])
        rows.append({"id": f"s{k}", "name": x["name"].strip(), "outcomes": [_outcome(known[o]) for o in x["outcomes"]], "tickers": [known[o]["ticker"] for o in x["outcomes"]],
                     "p": sum(known[o]["price"] for o in x["outcomes"]) / scale})
    other = [r for o, r in known.items() if o not in used]
    room = max(0.0, 1.0 - total)
    if other or room > 1e-9:
        rows.append({"id": REST, "name": "Anything else", "outcomes": [*[_outcome(r) for r in other], *([*others, NOBODY] if room > 1e-9 else [])],
                     "tickers": [r["ticker"] for r in other], "p": sum(r["price"] for r in other) / scale + room})
    return {"rows": rows, "sum": total, "no_room": [] if room > 1e-9 else [*others, NOBODY]}


def _outcome(r: dict) -> str:
    return (r.get("yes_sub_title") or r.get("market_title") or r.get("title") or "").strip()


def facts(record: dict) -> list:
    """The dated news that the finished forecast used. No price, no strength, no direction: they would give our number away."""
    return [{"what": e["claim"], "when": e["published_at"][:10]} for e in record["evidence"] if e.get("kind") == "news" and e.get("enabled") and not _BETTING.search(e["claim"]) and not _PAYS.search(e["claim"])]


def judge_prompt(pack: dict, record: dict, ev: dict, rows: list) -> str:
    """``ev``: the chosen event as ``events`` shows it."""
    q, known = pack["question"], facts(record)
    return JUDGE.format(question=q["text"], rules=q["resolution_criteria"], deadline=q["deadline"], as_of=pack["as_of"], event=ev["event"], closes=ev["closes"] or "an unknown date", rule=ev["rule_of_first"] or "not given",
                        scenarios=json.dumps([{"id": r["id"], "name": r["name"], "outcomes": r["outcomes"]} for r in rows], ensure_ascii=False, indent=1),
                        facts=json.dumps(known, ensure_ascii=False, indent=1) if known else "nothing that we can show here")


def judge_errors(raw, rows: list, texts: Sequence[str] = ()) -> list:
    if not isinstance(raw, dict) or not isinstance(raw.get("scenarios"), list) or not all(isinstance(x, dict) for x in raw["scenarios"]):
        return ["the reply is not one JSON object with 'scenarios'"]
    want, errs = [r["id"] for r in rows], []
    if sorted(str(x.get("id")) for x in raw["scenarios"]) != sorted(want):
        return [f"'scenarios' must hold exactly these ids, once each: {', '.join(want)}"]
    for x in raw["scenarios"]:
        if not isinstance(x.get("why"), str):
            errs.append(f"{x['id']}: 'why' must be text")
            continue
        c, why, who = x.get("chance_of_yes"), x["why"].strip(), x["id"]
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0 <= c <= 100:
            errs.append(f"{who}: 'chance_of_yes' must be a number from 0 to 100")
        elif 0 < c < 1:
            errs.append(f"{who}: 'chance_of_yes' is in percent: {c} would be less than one percent. Write 1 or more, or 0 if it is impossible")
        if not why or left_over(why):
            errs.append(f"{who}: 'why' is empty")
        elif len(why) > 2 * MAX_SENTENCE:
            errs.append(f"{who}: 'why' is too long")
        errs += number_errors(f"{who}, why", why, texts) + timing_errors(f"{who}, why", why) + voice_errors(f"{who}, why", why)
    return errs


# ------------------------------------------------------------------ the sums
def combine(rows: list, answers: Sequence[dict]) -> dict:
    """The middle answer per scenario, its reason from the answer that gave it, and the sum. ``lowest`` and ``highest``: with every scenario's lowest or highest answer.
    An even number of answers has no middle one, so it is refused."""
    if len(answers) % 2 == 0:
        raise ScenarioError(f"{len(answers)} usable answers: the middle one needs an odd number")
    if abs(sum(r["p"] for r in rows) - 1) > 1e-9:
        raise ScenarioError("the scenarios do not add up to 100%")
    out = []
    for r in rows:
        got = sorted(((next(x for x in a["scenarios"] if x["id"] == r["id"])) for a in answers), key=lambda x: x["chance_of_yes"])
        mid = got[len(got) // 2]
        out.append({**r, "yes_if": mid["chance_of_yes"] / 100, "why": mid["why"].strip(), "answers": [x["chance_of_yes"] / 100 for x in got]})
    total = lambda f: min(1 - FLOOR, max(FLOOR, sum(r["p"] * f(r) for r in out)))  # noqa: E731
    return {"rows": out, "q": total(lambda r: r["yes_if"]), "lowest": total(lambda r: r["answers"][0]), "highest": total(lambda r: r["answers"][-1])}


# ------------------------------------------------------------------ the page
def page(record: dict, got: dict) -> str:
    from ..brief import _doc
    from .report import _op, _term
    rows, q = got["rows"], record["question"]
    cells = _op("+").join(_term(f'{pct_text(r["p"])} × {_pct(r["yes_if"])}', _e(r["name"]), _e(_stop(r["why"]))) for r in rows)
    printed = _whole(sum(_whole(r["p"]) * _whole(r["yes_if"]) for r in rows) / 10000)
    note = f' The printed numbers are rounded. As printed they give {printed}%; with the exact numbers it is {pct_text(got["q"])}.' if printed != _whole(got["q"]) else ""
    li = "".join(f'<li><b>{_e(r["name"])}.</b> {pct_text(r["p"])} of all futures. If it happens, Yes comes in {_whole(r["yes_if"])} of 100, so this scenario gives '
                 f'about {_whole(r["p"] * r["yes_if"])} of the {_whole(got["q"])} points. Asked {len(r["answers"])} times: {", ".join(map(_pct, r["answers"]))}. '
                 f'<span class="dim">Counted here: {_e(", ".join(r["outcomes"]))}.</span></li>' for r in rows)
    total = got["price_sum"]
    scaled = f'The usable prices of its outcomes add up to {_whole(total)}%' + (
        ", so we scaled each down until they give 100%." if total > 1 + 1e-9 else "; what is missing to 100% is in “Anything else”." if total < 1 - 1e-9 else ".")
    if got.get("no_room"):
        scaled += f' That leaves no room for anything without a usable price, so we count it as 0%: {_e("; ".join(got["no_room"]))}.'
    other = "" if (got.get("first_as_of") or got["as_of"])[:10] == got["as_of"][:10] else f' The two use prices of different days: {day(got["first_as_of"])} for our forecast, {day(got["as_of"])} here.'
    late = "" if not got.get("closes") or got["closes"] == q["deadline"] else \
        f'<p>The two dates differ. Trading on that market ends by {day(got["closes"])}, and our question ends on {day(q["deadline"])}. ' + (
            "A scenario could come true too late for our question. The AI model was asked to count that.</p>" if got["closes"] > q["deadline"] else "What happens in between is left to the AI model’s judgement.</p>")
    who = f'the judgement of an AI model ({_e(got["model"])}). It was shown neither these prices nor our forecast.' if got.get("asked") else \
        "given by hand. We do not know what the person or program that gave it had seen."
    lost = f' {got["thrown_away"]} more answer{"s were" if got["thrown_away"] > 1 else " was"} thrown away because of faults.' if got.get("thrown_away") else ""
    body = (f'<header class="top"><p class="dateline"><span>By scenarios</span> <span>Prices of {day(got["as_of"])}</span></p>'
            '<p class="warn"><b>Experiment.</b> This way of forecasting has not been tested. The number does not replace our forecast.</p>'
            f'<h1>{_e(q["text"])}</h1><p class="lead">Most of it hangs on one unknown, which people bet on: “{_e(got["event"])}” {_e(_stop(got["why"]))}</p></header>'
            f'<div class="eq many"><ol class="terms">{cells}{_op("=")}{_term(pct_text(got["q"]), "Chance of Yes, by scenarios", cls=" total")}</ol>'
            f'<p class="eqnote">In each pair, the first number is how likely the scenario is, the second how likely Yes is if it happens.{note}</p></div>'
            f'<section class="sec"><h2>Scenario by scenario</h2><ul class="plain">{li}</ul></section>'
            '<section class="sec"><h2>Beside our forecast</h2><div class="plain">'
            f'<p>Step by step, we had {pct_text(record["q"])}. By scenarios it is {pct_text(got["q"])}. With the lowest answer for every scenario it would be {pct_text(got["lowest"])}, with the highest {pct_text(got["highest"])}. '
            f'We do not know which way is better.{other}</p>'
            f'<p>The chances of the scenarios are prices from <a href="{_e(got["url"])}">Kalshi, a prediction market</a>. {scaled} The chance of Yes inside each scenario is {who}{lost}</p>{late}'
            '<p>At most one of these scenarios can happen, so no future is counted twice.</p></div></section>'
            '<footer class="end"><p>Experimental forecast by a student project. Not advice.</p></footer>')
    css = (".warn{font-family:var(--ui);font-size:15px;padding:12px 0;border-bottom:1px solid var(--ink)} main{max-width:1120px} .plain{padding-left:0;max-width:44em} .plain li,.plain p{padding:.5em 0} .dim{color:var(--dim)} "
           ".eq.many .terms{flex-wrap:wrap} .eq.many .term{min-width:210px} .eq.many .term .n{font-size:44px} .eq.many .op{font-size:36px;line-height:44px} .eq{margin-left:0!important} .lead{font-size:1.12em;max-width:36em} .end{border-top:1px solid var(--ink);margin-top:50px;padding-top:10px;font-size:14px}"
           "@media(max-width:720px){.eq.many .terms{flex-direction:column;gap:14px}}")
    return _doc(f"{pct_text(got['q'])} by scenarios: {q['text']}", body, css, "scen")


# ------------------------------------------------------------------ on a finished forecast
def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _swap(tmp: Path, folder: Path) -> Path:
    """Puts the finished new folder in place. An earlier one is kept under another name; a try that failed never gets here."""
    out = folder / "scenarios"
    if out.exists():
        n = 1
        while (folder / f"scenarios-{n}").exists():
            n += 1
        out.rename(folder / f"scenarios-{n}")
    tmp.rename(out)
    return out


def belongs_to(rec: dict, snapshot: str, by: dict, event: str) -> dict:
    """What an answer was given for: the ids in it mean something only together with this."""
    return {"question": rec["question"]["text"], "rules": rec["question"]["resolution_criteria"], "deadline": rec["question"]["deadline"], "snapshot": snapshot, "markets": {i: r["ticker"] for i, r in by.get(event, {}).items()}}


def _texts(rec: dict) -> list:
    return [rec["question"]["text"], rec["question"]["resolution_criteria"], *[f["what"] for f in facts(rec)]]


def run(folder, out: Path, shown: list, by: dict, answer: dict, model: str, snapshot: str, as_of: str, asked: bool = False) -> dict:
    """``answer``: {"for": ``belongs_to``, "choice", "answers"}. Writes ``answer.json``, ``scenarios.json`` and ``report.html`` into ``out`` and -> the result. The finished forecast is only read."""
    rec, choice, answers = _read(Path(folder) / "record.json"), answer["choice"], answer["answers"]
    if errs := choose_errors(choice, by):
        raise ScenarioError("; ".join(errs))
    if not choice["event"]:
        raise ScenarioError(f"no event decides much of this question: {choice.get('why')}")
    want, have = belongs_to(rec, snapshot, by, choice["event"]), answer.get("for") if isinstance(answer.get("for"), dict) else {}
    if have != want:
        wrong = [k for k in want if have.get(k) != want[k]] or ["more than is expected"]
        raise ScenarioError(f"this answer was given for something else (different: {', '.join(wrong)}); `offer --event` prints what 'for' must hold")
    ev = next(e for e in shown if e["id"] == choice["event"])
    ch = chances(choice, by, ev.get("also_listed", ()))
    good = [a for a in answers if not judge_errors(a, ch["rows"], _texts(rec))]
    if asked and len(good) < VOTES:
        raise ScenarioError(f"only {len(good)} of {VOTES} answers of the model are usable")
    got = {**combine(ch["rows"], good), "event": ev["event"], "closes": ev["closes"], "rule_of_first": ev["rule_of_first"], "why": choice["why"], "price_sum": ch["sum"], "no_room": ch["no_room"],
           "url": market_url(next(iter(by[choice["event"]].values()))["ticker"]), "model": model, "asked": asked, "thrown_away": len(answers) - len(good),
           "snapshot": snapshot, "as_of": as_of, "first_as_of": rec.get("as_of"), "votes": len(good), "direct": rec["q"], "prompt_version": PROMPT_VERSION, "label": "EXPERIMENT: not tested"}
    (out / "answer.json").write_text(json.dumps(answer, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "scenarios.json").write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "report.html").write_text(page(rec, got), encoding="utf-8")
    return got


def ask(folder: Path, out: Path, pack: dict, rec: dict, shown: list, by: dict, model: str, counter=None, backend=None) -> tuple:
    """(choice, answers, the model that answered): one call to choose, three to judge, at most one correction of each. Asks nobody unless the first run is known not to have seen odds."""
    from .cli import judge_backend
    from .run4 import _Asker
    kind, be = ("claude" if model.startswith("claude") else "ollama", backend) if backend is not None else judge_backend(model)
    asker = _Asker(kind, be, out, pack["as_of"], counter)

    def one(step, prompt, schema, errors):
        res = _read(folder / "result.json")
        if ((res.get("harness") or {}).get("answer_hidden") or {}).get("ok") is not True or not may_ask(pack, res, prompt):
            raise ScenarioError("the question's own market or its odds may be in the prompt, so no model is asked")
        raw = asker.ask(step, prompt, schema)
        if errs := errors(raw):
            raw = asker.repair(prompt, errs, schema, f"repair-{step}")
        return raw
    choice = one("choose", choose_prompt(pack, shown), CHOOSE_SCHEMA, lambda x: choose_errors(x, by))
    if choose_errors(choice, by) or not choice["event"]:
        return choice, [], asker.model or model
    ev = next(e for e in shown if e["id"] == choice["event"])
    rows = chances(choice, by, ev.get("also_listed", ()))["rows"]
    p = judge_prompt(pack, rec, ev, rows)
    answers = [one("judge" + (str(k + 1) if k else ""), p, JUDGE_SCHEMA, lambda x: judge_errors(x, rows, _texts(rec))) for k in range(VOTES)]
    return choice, answers, asker.model or model


def main(argv: Optional[Sequence[str]] = None) -> int:
    from . import snapshot as snaps
    from .run4 import _Stop
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("offer", "ask", "apply"):
        s = sub.add_parser(name)
        s.add_argument("folder", type=Path)
        s.add_argument("--snapshot", required=True, help="the price snapshot of the finished forecast (pack.json names it)")
        s.add_argument("--other-snapshot", action="store_true", help="allow prices of another day than those of the forecast")
        if name == "offer":
            s.add_argument("--event", help="print what the answer file must hold under 'for' for this event id")
        if name == "ask":
            s.add_argument("--model", required=True)
        if name == "apply":
            s.add_argument("--answer", required=True, type=Path)
    a = ap.parse_args(argv)
    pack, rec, snap = _read(a.folder / "pack.json"), _read(a.folder / "record.json"), snaps.load(a.snapshot)
    if snap.snapshot_id != pack["snapshot"]["id"] and not a.other_snapshot:
        print(f"the forecast used the prices of {pack['snapshot']['as_of'][:10]}, these are of {snap.as_of_utc[:10]}. Give the same snapshot, or --other-snapshot")
        return 2
    shown, by = events(snap, pack)
    if a.what == "offer":
        if a.event:
            print(json.dumps(belongs_to(rec, snap.snapshot_id, by, a.event), ensure_ascii=False, indent=1))
            return 0
        for e in shown:
            print(f"{e['id']}: {e['event']} [{'; '.join(o['outcome'] for o in e['outcomes'])[:160]}]")
        print(f"{len(shown)} events could be the unknown")
        return 0
    if not shown:
        print("no traded event with one winner fits this question; the forecast stays as it is")
        return 2
    n = 1
    while (tmp := a.folder / f"scenarios-try-{n}").exists():
        n += 1
    tmp.mkdir()
    try:
        if a.what == "apply":
            try:
                answer, model = _read(a.answer), "given by hand"
            except (OSError, ValueError) as e:
                raise ScenarioError(f"the answer file cannot be read ({type(e).__name__})") from e
            if not isinstance(answer, dict) or not {"choice", "answers"} <= set(answer) or not isinstance(answer["answers"], list):
                raise ScenarioError("the answer file needs 'for', 'choice' and 'answers'")
        else:
            choice, answers, model = ask(a.folder, tmp, pack, rec, shown, by, a.model)
            answer = {"for": belongs_to(rec, snap.snapshot_id, by, choice["event"] if isinstance(choice, dict) and isinstance(choice.get("event"), str) else ""), "choice": choice, "answers": answers}
        got = run(a.folder, tmp, shown, by, answer, model, snap.snapshot_id, snap.as_of_utc, asked=a.what == "ask")
    except (ScenarioError, _Stop) as e:
        if a.what == "apply":
            shutil.rmtree(tmp)
            kept = ""
        else:
            kept = f" What the model said is in {tmp.name}."
        print(f"no split: {e}. The forecast and any earlier page stay as they are.{kept}")
        return 2
    _swap(tmp, a.folder)
    print(json.dumps({k: got[k] for k in ("q", "lowest", "highest", "direct", "votes", "event")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
