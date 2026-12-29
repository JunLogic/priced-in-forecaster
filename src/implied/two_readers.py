"""Two readers, two sets of evidence: does a gap come from finding evidence or from reading it? Plan: ``docs/method/TWO_READERS_PLAN.md``. Exploratory.

``build``  packets for the 41 finished questions of ``compare-20261224``: P from our index and related prices, S from the facts in Sonnet's stored runs. No model.
``ask``    one reader (``sonnet`` or ``qwen3:8b``) answers every packet once. Finished answers are never asked again.
``score``  once, when all four cells are there. The only step that opens the hidden prices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from .local30b import packets as P
from .outcomes import rules as R

VERSION, SEED = "two-readers-v1", 20261226
ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "eval" / "method_v1" / "two_readers"
BANK = Path("E:/priced-in-pc/priced-in-compare")
RUNS = BANK / "runs" / "harness" / "bench" / "compare-20261224"
OUT = Path("E:/priced-in-pc/_two_readers")
READERS, PACKS, MOST_FACTS = ("sonnet", "qwen3:8b"), ("P", "S"), 15
MAX_CALLS = 95                                                   # Sonnet; the session may make 100

INSTRUCTIONS = """You forecast a yes/no question. Use only what is written below and what you know in general. You have no tools.

You get the question, its rules, its deadline, a starting number from a simple formula, and a list of dated items. Everything was known on the date shown at the top; today is that date.

- The starting number comes from counting past questions and a few simple facts. It has not read the items. Keep it, or move it as far as the items and the rules justify.
- Many items may have nothing to do with the question. Ignore those.
- A market price is what people paid for a DIFFERENT question.
- If two items report the same fact, count it once.

Answer with one JSON object and nothing else: "reason", one or two short sentences, and "probability", the chance in percent that the answer is Yes, a number from 1 to 99."""
FORM = {"type": "object", "additionalProperties": False, "required": ["reason", "probability"],
        "properties": {"reason": {"type": "string"}, "probability": {"type": "number", "minimum": 1, "maximum": 99}}}
_FORECAST = re.compile(r"\b(?:probabilit\w+|likelihood|chances?|forecasters?|percent likely|% likely)\b", re.I)


# ------------------------------------------------------------------ packets
def _read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _write(p: Path, x) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(x, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    p.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def tells_the_answer(text: str, q: dict, price: float) -> bool:
    """Odds, a market, a published chance, or a number at the hidden price beside the question's words. In doubt yes."""
    return bool(_FORECAST.search(text)) or P.shows_a_price(text, q, price)


def facts_of(replies: Sequence[dict], q: dict, price: float) -> tuple[list, dict]:
    """(items, why others were left out) from the answers of Sonnet's judges. Only the fact, its date and its site: never the weight, the direction or a reason.
    A fact must be dated before the snapshot's day, because the runs happened later and a date has no hour."""
    today, items, seen, out = R.day_of(q["as_of"]).isoformat(), [], set(), {"date": 0, "odds or a chance": 0, "same source again": 0, "over the limit": 0}
    for r in replies:
        for x in r.get("web_items") or []:
            text, url, day = R.clean(str(x.get("claim") or "")), str(x.get("source_url") or ""), str(x.get("published_at") or "")[:10]
            if not re.fullmatch(r"\d{4}-\d\d-\d\d", day) or day >= today:
                out["date"] += 1
            elif tells_the_answer(text, q, price) or P.BETTING.search(url):
                out["odds or a chance"] += 1
            elif url in seen:
                out["same source again"] += 1
            elif len(items) == MOST_FACTS:
                out["over the limit"] += 1
            else:
                seen.add(url)
                site = re.sub(r"^www\.", "", url.split("/")[2].lower()) if url.count("/") >= 2 else "unknown"
                items.append({"id": f"F{len(items) + 1}", "kind": "fact", "text": text, "source": site, "date": day, "known_at": R.ts(day), "ref": url})
    return items, out


def problems(p: dict, denied: set, price: float) -> list[str]:
    """The reviewed checks of the 30B packets, and the same two for facts: nothing later, nothing that gives the answer away."""
    rest = {k: v for k, v in p.items() if k not in ("start", "start_from", "sha256")}
    plain = {**rest, "items": [x for x in p["items"] if x["kind"] != "fact"]}
    out = [] if P.intact(p) else ["the packet is not the one that was hashed"]
    out += P.problems({**plain, "sha256": P.sha(plain)}, denied, price)
    for x in p["items"]:
        if x["kind"] == "fact":
            if x["known_at"] >= R.ts(R.day_of(p["as_of"]).isoformat()) or x["known_at"] != R.ts(x["date"]):
                out.append(f"{x['id']} is later than the snapshot, or its date is wrong")
            if tells_the_answer(x["text"], p, price) or P.BETTING.search(x["ref"]):
                out.append(f"{x['id']} shows odds, a chance or the hidden price")
            if set(x) != {"id", "kind", "text", "source", "date", "known_at", "ref"}:
                out.append(f"{x['id']} carries something besides the fact")
    return out


def packet(q: dict, name: str, items: Sequence[dict]) -> dict:
    p = {k: v for k, v in P.packet(q, name, items).items() if k != "sha256"}
    p.update(start=q["start"], start_from=q["start_from"])
    return {**p, "sha256": P.sha(p)}


def prompt(p: dict) -> str:
    """The same words for both readers and both packets."""
    line = lambda x: f"[{x['id']}] {x['date']}, {x['source']}, " + (f"price {x['price']:.0%} for Yes on another question: " if x["kind"] == "market price" else "") + x["text"]
    return "\n".join([INSTRUCTIONS, "", f"DATE: {R.day_of(p['as_of']).isoformat()}", f"QUESTION: {p['question']}", f"RULES: {p['rules']}", f"QUESTION OPENED: {p['opened']}",
                      f"DEADLINE: {p['deadline']}", f"STARTING NUMBER: {p['start']:.1%}", "", "ITEMS:", *(map(line, p["items"]) if p["items"] else ["none were found"])])


def build(out: Path = OUT, say: Callable = print) -> dict:
    """Order as in ``local30b.build``: today's file, the formula's world, prices, headlines; then the stored facts."""
    from .local30b import build as L30, live as L, news as H, draw as W
    from .method.bank.question import iso_utc
    from .method.harness import snapshot as S
    from .method.harness.market import denied_for
    from .outcome_model.baselines import topic_rate
    from .outcomes.links import clusters
    if (out / "HIDDEN").exists() or (FROZEN / "packets.json").exists():
        raise SystemExit("the packets are there already: they are built once")
    bank = _read(BANK / "eval/method_v1/compare/tasks.json")["tasks"]
    groups, frozen = _read(BANK / "eval/method_v1/compare/clusters.json"), _read(BANK / "eval/method_v1/compare/frozen.json")
    snap = S.load(frozen["snapshot_path"])
    tasks = [t for t in bank if (RUNS / "V4pM" / t["ticker"] / "result.json").is_file()]
    rows, t = [snap.by_ticker[x["ticker"]] for x in tasks], snap.as_of
    settled = L.fetch_settled({r["series_ticker"] for r in rows}, L30.HISTORY_ENDS, L30.fetcher(), say)
    today = out / "HIDDEN" / "today.db"
    today.parent.mkdir(parents=True)
    L.write_today(today, snap, Path(frozen["snapshot_path"]) / "raw", settled, L30.HISTORY)
    _, _, live = W.exclusions()
    qs, packets, left, prices = [], [], {}, {}
    with L.known_until(t + 1):
        w, links = L.load_world(L30.HISTORY, today, L30.PM, L.banned_with(live), None, say)
        picks = {r["ticker"]: L.pick(w, r["market_id"], t) for r in rows}
        no = {k: "no deadline that the formula can read" if p is None else str(w.events[p.event].dropped) for k, p in picks.items() if p is None or w.events[p.event].dropped}
        by_event = {p.event: p for k, p in picks.items() if p and k not in no}
        cluster = clusters(w, {k: [p.market] for k, p in by_event.items()}, {k: p.deadline for k, p in by_event.items()}, {k: w.events[k].topic for k in by_event})
        related = L.OpenRelated(w, links.index, L.frozen_words())
        denied = {r["ticker"]: {f"kalshi:{x['ticker']}" for x in snap.by_event[r["event_ticker"]]} | {f"kalshi:{x}" for x in denied_for(snap, r)["tickers"]} | {r["market_id"]} for r in rows}
        related.denied = {picks[k].market: v for k, v in denied.items() if picks[k]}
        builder, news = L.LiveBuilder(w, related, cluster), H.News(H.newest_parts(snap), t)
        topic = {}
        for x, r in zip(tasks, rows):
            k, p = x["ticker"], picks[x["ticker"]]
            q = {"ticker": k, "question": L30.wording(r), "rules": L30.rules_of(r), "opened": (iso_utc(r.get("open_time")) or "unknown")[:10], "deadline": x["deadline"], "as_of": t,
                 "topic": x["topic"], "group": groups.get(k, x["cluster"])}
            prices[k] = price = float(r["price"])
            row = builder.row_at(p, t) if k not in no else None
            if row:
                q.update(start=row["formula"], start_from="formula")
                topic.setdefault(x["topic"], []).append(topic_rate(row))
            q["row"] = row
            found, thrown = news.headlines(q["question"], lambda title: tells_the_answer(title, q, price))
            text = {f"kalshi:{y['ticker']}": y for y in snap.rows}
            q["P"] = P.items_of([{**y, "question": L30.wording(text[y["market_id"]]) if y["market_id"] in text else y["question"]} for y in (row["facts"]["related"] if row else [])], found)
            steps = RUNS / "V4pM" / k / "steps"                  # a judge that met odds was asked again: then the second answer is the one that counted
            files = [next((f for f in (steps / f"{n}-again" / "reply.json", steps / n / "reply.json") if f.is_file()), None) for n in ("judge", "judge2", "judge3")]
            replies = [json.loads(_read(f)["reply"]) for f in files if f]
            q["S"], why = facts_of(replies, q, price)
            left[k] = {"headlines with odds or a chance": thrown, "judges read": len(replies), **why}
            qs.append(q)
    for q in qs:
        if "start" not in q:                                     # the topic's rate, as the formula's own table gives it for this topic today
            rate = topic.get(q["topic"])
            q.update(start=sum(rate) / len(rate), start_from="topic rate: " + no[q["ticker"]])
        for name in PACKS:
            packets.append(packet(q, name, q[name]))
    wrong = {f"{p['arm']} {p['ticker']}": e for p in packets if (e := problems(p, denied[p["ticker"]], prices[p["ticker"]]))}
    if wrong:
        raise SystemExit("packets fail their checks: " + json.dumps(wrong)[:3000])
    prices_sha = _write(out / "HIDDEN" / "prices.json", prices)
    sha = _write(FROZEN / "packets.json", packets)
    m = {"version": VERSION, "snapshot": snap.snapshot_id, "questions": len(qs), "groups": len({q["group"] for q in qs}), "group of": {q["ticker"]: q["group"] for q in qs},
         "topic of": {q["ticker"]: q["topic"] for q in qs}, "start from": {q["ticker"]: q["start_from"] for q in qs}, "packets_sha256": sha, "hidden_prices_sha256": prices_sha,
         "instructions_sha256": hashlib.sha256((INSTRUCTIONS + json.dumps(FORM, sort_keys=True)).encode()).hexdigest(), "left out": left, "headline indexes": [{k: str(v) for k, v in u.items()} for u in news.used],
         "items": {n: {q["ticker"]: len(q[n]) for q in qs} for n in PACKS}}
    _write(FROZEN / "manifest.json", m)
    return m


# ------------------------------------------------------------------ answers
def check_frozen(out: Path = OUT) -> tuple[dict, list]:
    m = _read(FROZEN / "manifest.json")
    if hashlib.sha256((FROZEN / "packets.json").read_bytes()).hexdigest() != m["packets_sha256"]:
        raise SystemExit("the packets are not the frozen ones")
    if hashlib.sha256((INSTRUCTIONS + json.dumps(FORM, sort_keys=True)).encode()).hexdigest() != m["instructions_sha256"]:
        raise SystemExit("the instructions are not the frozen ones")
    if (out / "score.json").exists():
        raise SystemExit("scored already: nothing is asked and nothing is scored again")
    return m, _read(FROZEN / "packets.json")


def usable(reply: Optional[str]) -> Optional[float]:
    """The probability, or None. Nothing is repaired or guessed."""
    try:
        d = json.loads((reply or "").strip())
    except ValueError:
        return None
    v = d.get("probability") if isinstance(d, dict) else None
    return float(v) / 100 if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 1 <= v <= 99 else None


def ask_sonnet(text: str, where: Path) -> dict:
    from .method.harness.judge import ClaudeJudge
    r = ClaudeJudge("sonnet", max_turns=4, timeout_s=300).run(text, where, news="none", mode="live", as_of="2026-12-23", schema=FORM)
    return {"reply": r["reply"], "fault": None if r["status"] == "ok" else r["status"], "model": r["model"], "turns": r["num_turns"], "tools": [x for x in r["tool_log"]], "usage": r["usage"],
            "week": (((r.get("rate_limit") or {}).get("unifiedWindows") or {}).get("seven_day") or {}).get("utilization")}


def ask_local(text: str, where: Path) -> dict:
    from .local30b.run import Ollama
    m = Ollama("qwen3:8b")
    try:
        digest = m.about()["digest"]
        r = m.ask(text, FORM, 1)
    except (OSError, urllib.error.URLError, ValueError) as e:
        return {"reply": "", "fault": f"{type(e).__name__}: {e}"[:200], "model": m.model}
    return {"reply": r["reply"], "fault": None, "model": m.model, "ended": r["ended"], "tokens": r["tokens"], "read": r["read"], "digest": digest, "thinking": r["thinking"]}


def name_of(p: dict) -> str:
    return f"{p['arm']} {p['ticker']}"


def ask(reader: str, out: Path = OUT, how: Optional[Callable] = None, only: int = 0, week_stop: float = 0.34, say: Callable = print) -> str:
    """One answer a packet. After two technical faults (no answer came back) the run stops; if the same packet fails that way in a later start too, it
    counts as unusable. An answer that came back is never asked again."""
    _, packets = check_frozen(out)
    how = how or {"sonnet": ask_sonnet, "qwen3:8b": ask_local}[reader]
    stop = os.environ.get("GPUQ_STOP_FILE")
    folder, n = out / "answers" / reader.replace(":", "-"), 0
    for p in sorted(packets, key=lambda p: P.sha([SEED, p["ticker"], p["arm"]])):
        f = folder / p["arm"] / f"{p['ticker']}.json"
        if f.exists():
            continue
        if stop and Path(stop).exists():
            sys.exit(75)
        if only and n >= only:
            return f"stopped after {n}"
        counter, tries = folder / "calls.json", []
        for attempt in (1, 2):
            calls = _read(counter)["calls"] if counter.exists() else 0
            if reader == "sonnet" and calls >= MAX_CALLS:
                return "the limit of calls is reached"
            _write(counter, {"calls": calls + 1})
            t0 = time.time()
            r = how(prompt(p), out / "runs" / reader.replace(":", "-") / p["arm"] / p["ticker"] / str(attempt))
            tries.append({**r, "seconds": round(time.time() - t0, 1)})
            if r["fault"] == "limit":
                return "the account's limit: the same command goes on later"
            if not r["fault"]:
                break
        if tries[-1]["fault"]:                                   # twice no answer: the line or the server is down, unless it is this packet again in a later start
            faults = _read(folder / "faults.json") if (folder / "faults.json").exists() else []
            _write(folder / "faults.json", [*faults, name_of(p)])
            if name_of(p) not in faults:
                return f"no answer came back twice ({tries[-1]['fault']}): nothing stored, look first, then the same command"
        _write(f, {"ticker": p["ticker"], "packet": p["arm"], "packet_sha256": p["sha256"], "p": usable(tries[-1]["reply"]), "tries": tries, "at": datetime.now(timezone.utc).isoformat()[:19]})
        n += 1
        say(f"{reader}: {len(list(folder.glob('*/*.json')))} of {len(packets)} answers")     # never a number of a forecast
        if (tries[-1].get("week") or 0) >= week_stop:
            return f"the week is at {tries[-1]['week']:.0%}"
    _write(folder / "done.json", {"done": True})
    return "all answered"


# ------------------------------------------------------------------ the score
def interval(d, at, draws) -> dict:
    import numpy as np
    n = np.bincount(at, minlength=draws.shape[1])
    s = np.bincount(at, np.asarray(d, float), draws.shape[1])
    lo, hi = np.percentile(s[draws].sum(1) / n[draws].sum(1), [2.5, 97.5])
    return {"mean": round(float(np.mean(d)), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def score(out: Path = OUT, say: Callable = print) -> dict:
    """The comparisons of the plan, all of them and no others. KL and Brier distance to the hidden price; whole groups drawn 10,000 times."""
    import numpy as np
    from .local30b.score import brier, kl
    m, packets = check_frozen(out)
    got, start, names = {}, {}, sorted(m["group of"])
    for r in READERS:
        for p in packets:
            f = out / "answers" / r.replace(":", "-") / p["arm"] / f"{p['ticker']}.json"
            if not f.exists():
                raise SystemExit(f"{r} has not answered every packet: finish first")
            a = _read(f)
            if a["packet_sha256"] != p["sha256"]:
                raise SystemExit(f"{f} answers another packet")
            got[r, p["arm"], p["ticker"]], start[p["ticker"]] = a["p"], p["start"]
    hidden = out / "HIDDEN" / "prices.json"
    if hashlib.sha256(hidden.read_bytes()).hexdigest() != m["hidden_prices_sha256"]:
        raise SystemExit("the prices are not the frozen ones")
    y = _read(hidden)
    groups = sorted(set(m["group of"].values()))
    at = np.array([groups.index(m["group of"][k]) for k in names])
    draws = np.random.default_rng(SEED).integers(0, len(groups), (10_000, len(groups)))
    q = {(r, e): [start[k] if got[r, e, k] is None else got[r, e, k] for k in names] for r in READERS for e in PACKS}
    q["formula"] = [start[k] for k in names]
    rep = {"version": VERSION, "label": "EXPLORATORY: distance to a hidden market price, not accuracy; questions used before", "questions": len(names), "groups": len(groups),
           "usable": {f"{r} on {e}": sum(got[r, e, k] is not None for k in names) for r in READERS for e in PACKS},
           "start from the formula": sum(v == "formula" for v in m["start from"].values())}
    s, l = READERS
    pairs = {"reader gap on P: 8B minus Sonnet": ((l, "P"), (s, "P")), "reader gap on S: 8B minus Sonnet": ((l, "S"), (s, "S")),
             "evidence gap, Sonnet: P minus S": ((s, "P"), (s, "S")), "evidence gap, 8B: P minus S": ((l, "P"), (l, "S")),
             **{f"{r} on {e} minus the formula": ((r, e), "formula") for r in READERS for e in PACKS}}
    for name, dist in (("KL", kl), ("Brier", brier)):
        d = {c: np.array([dist(y[k], v) for k, v in zip(names, x)]) for c, x in q.items()}
        rep[name] = {"cells": {(c if c == "formula" else f"{c[0]} on {c[1]}"): interval(v, at, draws) for c, v in d.items()}, "comparisons": {n: interval(d[a] - d[b], at, draws) for n, (a, b) in pairs.items()}}
    _write(out / "score.json", rep)
    say(json.dumps(rep, indent=1))
    return rep


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.two_readers", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("build", "ask", "score"))
    ap.add_argument("--reader", choices=READERS)
    ap.add_argument("--only", type=int, default=0, help="stop after this many new answers")
    ap.add_argument("--week-stop", type=float, default=0.34, help="Sonnet stops when this share of the week's allowance is used (a limit of the session, not of the plan)")
    a = ap.parse_args(argv)
    if a.step == "build":
        m = build()
        print(json.dumps({k: m[k] for k in ("questions", "groups", "start from", "items", "left out")}, indent=1))
    elif a.step == "ask":
        print(ask(a.reader or ap.error("--reader is needed"), only=a.only, week_stop=a.week_stop))
    else:
        score()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
