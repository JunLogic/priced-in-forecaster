"""One fixed evidence packet a question, built by code before any model call (plan, "Evidence packet").

An item is a related market's price (by the formula's own rule, at most 5) or a dated headline (at most 10). The question's own price, and any market
that asks the same, is never in it; ``problems`` proves that for every packet and arm, and the build refuses to finish otherwise. The hidden prices go
to a file of their own.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Callable, Optional, Sequence

from ..outcomes import rules as R
from . import digest

ARMS = ("B", "C")
SHOWN = ("id", "kind", "text", "price", "source", "date")       # what the model sees of an item; ``ref`` and ``known_at`` are for the checks


def sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def items_of(related: Sequence[dict], headlines: Sequence[dict]) -> list[dict]:
    day = lambda t: R.day_of(t).isoformat()
    out = [{"id": f"M{i}", "kind": "market price", "text": x["question"], "price": x["price"], "source": "Kalshi", "date": day(x["known_at"]),
            "known_at": x["known_at"], "ref": x["market_id"], "event": x["event_id"]} for i, x in enumerate(related, 1)]
    return out + [{"id": f"H{i}", "kind": "headline", "text": x["title"], "source": x["site"], "date": day(x["known_at"]), "known_at": x["known_at"],
                   "ref": x["url"]} for i, x in enumerate(headlines, 1)]


def packet(q: dict, arm: str, items: Sequence[dict], donor: Optional[str] = None) -> dict:
    p = {"ticker": q["ticker"], "arm": arm, "as_of": q["as_of"], "question": q["question"], "rules": q["rules"], "opened": q["opened"], "deadline": q["deadline"],
         "items": [dict(x) for x in items], "evidence_of": donor or q["ticker"]}
    return {**p, "sha256": sha(p)}


def intact(p: dict) -> bool:
    return p.get("sha256") == sha({k: v for k, v in p.items() if k != "sha256"})


BETTING = re.compile(r"\b(?:kalshi|polymarket|predictit|metaculus|manifold markets|prediction markets?|betting|bettors|bookmakers?|bookies|oddsmakers?|(?<!at )odds|at odds of)\b", re.I)


def shows_a_price(title: str, q: dict, price: float) -> bool:
    """Does a headline show odds or a published chance on this question, or a number at its hidden price? In doubt yes: a lost headline is cheap."""
    from ..method.harness.odds_seen import odds_in
    from ..method.leak import key_terms, scan_text
    ask = {"text": q["question"], "resolution_criteria": q["rules"]}
    hits, other = odds_in(title, ask)
    return bool(BETTING.search(title) or hits or other or scan_text(title, key_terms(q["question"]), target=price)[0])


def problems(p: dict, denied: set, price: float) -> list[str]:
    """Why this packet may not be used. ``denied``: market ids of the question, its event and its twins. ``price``: the hidden one."""
    out = [] if intact(p) else ["the packet is not the one that was hashed"]
    if len({x["id"] for x in p["items"]}) != len(p["items"]):
        out.append("an item id is used twice")
    if sum(x["kind"] == "market price" for x in p["items"]) > 5 or sum(x["kind"] == "headline" for x in p["items"]) > 10:
        out.append("too many items")
    for x in p["items"]:
        late = x["known_at"] > p["as_of"] or (x["kind"] == "headline" and x["known_at"] == p["as_of"])
        if late or x["date"] > R.day_of(p["as_of"]).isoformat() or x["date"] != R.day_of(x["known_at"]).isoformat():
            out.append(f"{x['id']} is later than the snapshot, or its date is wrong")
        if x["kind"] == "market price" and x["ref"] in denied:
            out.append(f"{x['id']} is the question's own market, one of its event, or a twin: its price would give the answer away")
        if x["kind"] == "headline" and shows_a_price(x["text"], p, price):
            out.append(f"{x['id']} shows odds or the hidden price")
    if set(p) != {"ticker", "arm", "as_of", "question", "rules", "opened", "deadline", "items", "evidence_of", "sha256"}:
        out.append("the packet has a field that does not belong there")
    return out


def swap(questions: Sequence[dict], items: dict, bad: Callable[[dict, dict], bool]) -> dict:
    """{ticker: the ticker whose evidence arm C shows}. Same topic, another series, fixed shuffle. A question with evidence gets a packet with evidence, one
    without gets an empty one, so that C has as much to read as B. ``bad(question, item)``: the item would give the question away; then the next donor is
    taken. None: no clean donor in the topic, C then has nothing to read."""
    out = {}
    for g in sorted({q["topic"] for q in questions}):
        for full in (True, False):
            ring = sorted((q for q in questions if q["topic"] == g and bool(items[q["ticker"]]) == full), key=lambda q: digest("swap", q["ticker"]))
            for i, q in enumerate(ring):
                around = ring[i + 1:] + ring[:i]
                out[q["ticker"]] = next((d["ticker"] for d in around if d["series"] != q["series"] and not any(bad(q, x) for x in items[d["ticker"]])), None)
    return out
