"""Questions for the room, from finished v0.4 forecasts (a folder with record.json), from a frozen bank whose arm folders hold such records, or from a
frozen bank alone (``from_snapshot``: the evidence is gathered by code, no model is asked).

``tasks.json`` holds only what the two sides may see. The market's own price goes to ``hidden.json``, which only ``score`` and ``page`` open.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Optional

from ...forecaster.world import LeakError
from ..harness.explain import combine
from .split import grouped, split

__all__ = ["from_folder", "from_bank", "from_snapshot", "in_turn", "touches", "write_tasks", "load_tasks", "MIN_ITEMS"]

MIN_ITEMS = 4   # fewer used items than this: unused ones are added, except repeats of a fact
KINDS = {"product": "chain", "sum_exclusive": "routes"}


def _read(p: Path) -> Optional[dict]:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _start(rec: dict) -> dict:
    """The whole question's starting point: the starts of its parts, combined as the record combines them."""
    dec = rec["decomposition"]
    subs = dec["sub_questions"]
    kind = KINDS.get(dec["formula"], "single") if len(subs) > 1 else "single"
    p = float(combine(kind, [s["start"]["p"] for s in subs]))
    if kind == "single":
        return {"p": p, "why": [subs[0]["start"]["sentence"]], "kind": kind}
    how = "All of these must happen, so the chances are multiplied." if kind == "chain" else "These are separate ways to a Yes, so the chances are added."
    return {"p": p, "why": [f"{s['name']}: {s['start']['sentence']}" for s in subs] + [how], "kind": kind}


def _items(rec: dict, judgement: Optional[dict], pack: Optional[dict]) -> list:
    same = {}
    for x in [*((judgement or {}).get("items") or []), *((judgement or {}).get("web_items") or [])]:
        if x.get("same_fact_as"):
            same[x.get("id") or x.get("source_url")] = x["same_fact_as"]
    events = {x["id"]: (x.get("detail") or {}).get("event_ticker") for x in ((pack or {}).get("market") or {}).get("items") or []}
    ev = rec["evidence"]
    used = [e for e in ev if e["enabled"]]
    if len(used) < MIN_ITEMS:
        spare = [e for e in ev if not e["enabled"] and not same.get(e["id"]) and "same fact" not in (e.get("note") or "").lower()
                 and e.get("source_url") not in {u.get("source_url") for u in used}]
        used += spare[:MIN_ITEMS - len(used)]
    out = []
    for e in used:
        fact = same.get(e["id"]) or same.get(e.get("source_url"))
        keys = [f"id:{e['id']}", f"url:{e.get('source_url')}"] + ([f"id:{fact}"] if fact else []) + ([f"event:{events[e['id']]}"] if events.get(e["id"]) else [])
        out.append({"id": e["id"], "kind": "market" if e.get("kind") == "market" or e["id"].startswith("m") else "news", "claim": " ".join(e["claim"].split()),
                    "source": e.get("source_label") if e.get("kind") != "market" else "Kalshi prediction market", "date": str(e.get("published_at") or "")[:10], "keys": keys,
                    "url": e.get("source_url"), "name": e.get("name")})
    return out


def from_folder(d, qid: Optional[str] = None, cluster: Optional[str] = None) -> tuple[Optional[dict], Optional[dict], str]:
    """(task, hidden, why not). ``hidden`` = {"price", ...} or None if no market asks the question."""
    d = Path(d)
    rec, pack, judged, res = (_read(d / f"{n}.json") for n in ("record", "pack", "judgement", "result"))
    if rec is None:
        return None, None, "no finished record"
    if not rec.get("decomposition") or not all(s.get("start") for s in rec["decomposition"]["sub_questions"]):
        return None, None, "an old record without a starting point for each part"
    q = rec["question"]
    qid = qid or d.name
    items = _items(rec, judged, pack)
    if len(grouped(items)) < 2:
        return None, None, "fewer than two separate pieces of evidence"
    task = {"id": qid, "cluster": cluster or q.get("event_ticker") or qid, "question": q["text"], "yes_if": q["resolution_criteria"], "deadline": q["deadline"],
            "as_of": rec["as_of"], "start": _start(rec), "items": items, "halves": split(qid, items)}
    tgt = (res or {}).get("target") or (pack or {}).get("_target") or {}
    deny = set(((pack or {}).get("denied") or {}).get("tickers") or []) | ({tgt["ticker"]} if tgt.get("ticker") else set())
    text = json.dumps({k: v for k, v in task.items() if k not in ("id", "cluster")}, ensure_ascii=False)  # everything a prompt is made from
    bad = [t for t in deny if t and t in text]
    if bad:
        raise LeakError(f"{qid}: a market that asks the question is in the evidence: {bad}")
    return task, ({"price": float(tgt["price"]), "ticker": tgt.get("ticker")} if tgt.get("price") is not None else None), ""


def from_bank(bank: str, arm: str) -> tuple[list, dict, dict]:
    """(tasks, hidden, skipped) of a frozen benchmark bank, using the finished records of one of its v0.4 arms."""
    from ..harness import bench as B, snapshot as S
    tasks, frozen = B._load_bank(bank)
    snap = S.load(frozen["snapshot_path"])
    root = B._bank_dir(bank) / arm.replace("+", "p")
    out, hidden, skipped = [], {}, {}
    for t in tasks["tasks"]:
        qid = "q" + hashlib.sha256(t["ticker"].encode()).hexdigest()[:8]  # the ticker is the question's own market, so it stays out of tasks.json
        task, _, why = from_folder(root / t["ticker"], qid=qid, cluster=t["cluster"])
        if task is None:
            skipped[t["ticker"]] = why
            continue
        out.append(task)
        hidden[qid] = {"price": float(snap.by_ticker[t["ticker"]]["price"]), "ticker": t["ticker"]}
    return out, hidden, skipped


# ------------------------------------------------------------------ evidence gathered by code
MAX_MARKETS, MAX_NEWS, MIN_SIDE, MIN_MONEY = 3, 7, 2, 100
_PLAIN = frozenset("""the and will with from for that this have has been any other than its into least above below before after between more less most
january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec
reported source agencies market outcome yes end year years week month new who what when which first another issue announce""".split())


def _words(text: str) -> set:
    w = {x.lower().replace("\u2019", "'").removesuffix("'s") for x in re.findall(r"[^\W\d_][\w'\u2019-]+", text)}
    return {x[:-1] if len(x) > 4 and x.endswith("s") and not x.endswith("ss") else x for x in w if len(x) > 2 and x not in _PLAIN}


def touches(question: str, claim: str) -> bool:
    """At least two of the question's own content words are in the claim: a muffin with bran in it says nothing about Neto Bran."""
    return len(_words(question) & _words(claim)) >= 2


def in_turn(tasks: list) -> list:
    """The bank's questions, one topic after the other, each topic in the bank's own (seeded) order."""
    by: dict = {}
    for t in tasks:
        by.setdefault(t.get("topic") or t.get("category"), []).append(t)
    out = []
    while any(by.values()):
        out += [v.pop(0) for v in by.values() if v]
    return out


def from_snapshot(tasks: list, snap, n: int, search=None, say=lambda *_: None) -> tuple[list, dict, dict]:
    """(tasks, hidden, skipped): the first ``n`` questions in turn that have at least ``MIN_SIDE`` pieces for each side.

    The starting point is the base rate. Evidence: the best-matching markets of OTHER events (one outcome of each, with money in it) and headlines from before the snapshot, both only
    if they touch the question. The other outcomes of the question's own event stay out: they all but state the answer, and whoever got them would simply copy it.
    """
    from ..harness.pack import question_for_ticker
    from ..harness.plan import single_plan
    from ..harness.reason import open_candidates, reveal
    out, hidden, skipped = [], {}, {}
    for t in in_turn(tasks):
        if len(out) == n:
            break
        q, row = question_for_ticker(snap, t["ticker"])
        words = [w for w in re.findall(r"[^\W\d_][\w'\u2019-]+", q["text"]) if _words(w)]
        plan = single_plan(q, "", terms=[q["text"], " ".join(words[:5]), " ".join(words[:3])], category=row.get("category"))
        cand, hide = open_candidates(snap, q, plan, row)
        pick = []
        for e in cand["markets"]:  # wording and money only; no price is looked at
            fit = [o for o in e["outcomes"] if touches(q["text"], f"{e['event']} {o['outcome']} {o.get('asks') or ''}")
                   and float(snap.by_ticker[cand["market_ids"][o["id"]]].get("open_interest") or 0) >= MIN_MONEY]
            pick += [{"id": fit[0]["id"], "part": "A", "relation": "bears_on"}] if fit else []
        pack = reveal(snap, q, plan, cand, hide, {"markets": pick[:MAX_MARKETS]}, target_row=row, category=row.get("category"), search=search)
        items = [{"id": x["id"], "kind": "market", "claim": x["claim"], "source": "Kalshi prediction market", "date": pack["as_of"][:10],
                  "keys": [f"event:{x['detail']['event_ticker']}"], "url": x["source_url"], "name": x["detail"]["title"][:80]}
                 for x in pack["market"]["items"] if x["kind"] == "market_context"]
        news = [x for x in pack["news"]["items"] if touches(q["text"], x["claim"])][:MAX_NEWS]
        items += [{"id": x["id"], "kind": "news", "claim": "Headline: " + " ".join(x["claim"].split()), "source": re.sub(r"^https?://(www\.)?([^/]+).*", r"\2", x["source_url"]),
                   "date": x["published_at"][:10], "keys": [f"url:{x['source_url']}"], "url": x["source_url"], "name": None} for x in news]
        qid = "q" + hashlib.sha256(t["ticker"].encode()).hexdigest()[:8]
        halves = split(qid, items) if items else {"A": [], "B": []}
        say(t["ticker"], {s: len(v) for s, v in halves.items()})
        if min(map(len, halves.values())) < MIN_SIDE:
            skipped[t["ticker"]] = f"too little evidence that touches the question: {len(items)} pieces"
            continue
        start = pack["parts"][0]["start"]
        task = {"id": qid, "cluster": t["cluster"], "topic": t.get("topic"), "question": q["text"], "yes_if": q["resolution_criteria"], "deadline": q["deadline"], "as_of": pack["as_of"],
                "start": {"p": float(start["p"]), "why": [start["sentence"]], "kind": "single"}, "items": items, "halves": halves}
        text = json.dumps({k: v for k, v in task.items() if k not in ("id", "cluster")}, ensure_ascii=False)
        bad = [x for x in {*pack["denied"]["tickers"], t["ticker"]} if x in text]
        if bad:
            raise LeakError(f"{qid}: a market that asks the question is in the evidence: {bad}")
        out.append(task)
        hidden[qid] = {"price": float(snap.by_ticker[t["ticker"]]["price"]), "ticker": t["ticker"]}
    return out, hidden, skipped


def write_tasks(out, tasks: list, hidden: dict, skipped: Optional[dict] = None, source: str = "") -> str:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("two questions have the same id")
    p = out / "tasks.json"
    text = json.dumps({"source": source, "n": len(tasks), "skipped": skipped or {}, "tasks": tasks}, indent=1, ensure_ascii=False)
    if p.exists() and p.read_text(encoding="utf-8") != text and any(out.glob("games/*/A0.json")):
        raise SystemExit(f"{p} is different and answers exist already: use a new folder")
    p.write_text(text, encoding="utf-8")
    (out / "hidden.json").write_text(json.dumps(hidden, indent=1), encoding="utf-8")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_tasks(out) -> list:
    return json.loads((Path(out) / "tasks.json").read_text(encoding="utf-8"))["tasks"]
