"""Steps A, C and D, and the evidence pack that Step E (the model) sees.

A **pack** is everything code computed before the judgement: the question block, the base rate (with the tool answer
that L1 compares), the market inputs (Step B), the news hits, the denied tickers, the retrieval log of every URL code
read, and (kept apart, never shown to the model) the target's own price for the end-of-report comparison.

``model_view(pack)`` is the only part a model is shown: it has no target price, no twin price and no field that could
hold one (``check_model_view`` refuses a view in which the target's price appears in any common written form).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Optional

from ..bank.question import build_question
from ..signals.base_rate import BaseRateError, canonical_category, query as br_query
from ..provenance import BR_TAG
from ..runners.local_tools import NEWS_SEARCH_RULE
from . import HARNESS_VERSION
from .find import names_ticker, sisters_of
from .market import market_inputs, denied_for, KALSHI_API

__all__ = ["question_for_ticker", "question_for_text", "base_rate_for", "news_for", "build_pack", "model_view",
           "check_model_view", "QUESTION_SCHEMA", "NEWS_INDEX"]

_AUTHOR_INDEX = r"E:\priced-in-pc\ccnews\snapshots\refresh-20261217T1130Z\index.sqlite"  # exists only on the author's PC
NEWS_INDEX = os.environ.get("IMPLIED_NEWS_INDEX") or (_AUTHOR_INDEX if os.path.isfile(_AUTHOR_INDEX) else "none")
NO_NEWS = "none"  # IMPLIED_NEWS_INDEX=none: this computer has no news index (the travel kit); every page then says that no news was read
NEWS_SNAPSHOT = "refresh-20261217T1130Z"
NEWS_COVERED_UNTIL = "2026-12-17T11:30:00Z"


def news_source(snap) -> dict:
    """{"index", "snapshot", "covered_until"}: the snapshot's own news index (daily skill data), else the frozen one (every
    benchmark snapshot)."""
    n = getattr(snap, "news", None)
    if n:
        return {"index": n["index"], "snapshot": f"skill:{snap.snapshot_id}", "covered_until": n["covered_until"]}
    if NEWS_INDEX == NO_NEWS:
        return {"index": None, "snapshot": None, "covered_until": None}
    return {"index": NEWS_INDEX, "snapshot": NEWS_SNAPSHOT, "covered_until": NEWS_COVERED_UNTIL}


def snapshot_info(snap) -> dict:
    """{"id", "as_of", "age_hours"} of the prices, shown in every report and command output."""
    return {"id": snap.snapshot_id, "as_of": snap.as_of_utc, "age_hours": round((time.time() - snap.as_of) / 3600, 1)}


_SEEN = re.compile(r"first seen (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)")

# Step A for free text: the model writes this (a small model through ollama's ``format``; Claude by hand).
QUESTION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["text", "resolution_criteria", "deadline", "category", "search_terms"],
    "properties": {
        "text": {"type": "string", "minLength": 8},
        "resolution_criteria": {"type": "string", "minLength": 8},
        "deadline": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "category": {"type": "string", "enum": ["elections", "politics", "geopolitics", "economics", "financials",
                                                 "commodities", "companies", "science", "climate", "world",
                                                 "entertainment", "other"]},
        "edge_cases": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "search_terms": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3}}}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _days(as_of_iso: str, deadline: str) -> float:
    a = datetime.fromisoformat(as_of_iso.replace("Z", "+00:00"))
    d = datetime.fromisoformat(deadline[:10] + "T23:59:59+00:00")
    return max(0.0, round((d - a).total_seconds() / 86400, 2))


# ------------------------------------------------------------------ Step A
def question_for_ticker(snap, ticker: str) -> tuple[dict, dict]:
    """(question block, target row) from the snapshot's market row (wording fixed at listing; never a price)."""
    row = snap.by_ticker.get(ticker)
    if row is None:
        raise KeyError(f"{ticker} is not a priced, open, in-scope market in snapshot {snap.snapshot_id}")
    q = build_question(row)
    block = {"question_id": f"kalshi:{ticker}", "text": q["text"], "resolution_criteria": q["resolution_criteria"] or q["text"],
             "deadline": q["deadline"], "edge_cases": q["edge_cases"][:8], "venue": "kalshi", "market_ticker": ticker,
             "event_ticker": row["event_ticker"], "family_id": None, "family_relation": None}
    return block, row


def question_for_text(spec: dict, qid: Optional[str] = None) -> dict:
    """The question block from a Step-A JSON (``QUESTION_SCHEMA``)."""
    for k in ("text", "resolution_criteria", "deadline"):
        if not str(spec.get(k) or "").strip():
            raise ValueError(f"question spec lacks {k}")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(spec["deadline"])):
        raise ValueError(f"deadline {spec['deadline']!r} is not YYYY-MM-DD")
    h = hashlib.sha256(spec["text"].encode("utf-8")).hexdigest()[:10]
    return {"question_id": qid or f"text:{h}", "text": spec["text"].strip(),
            "resolution_criteria": spec["resolution_criteria"].strip(), "deadline": spec["deadline"],
            "edge_cases": [str(x) for x in spec.get("edge_cases") or []][:5], "venue": None, "market_ticker": None,
            "event_ticker": None, "family_id": None, "family_relation": None}


# ------------------------------------------------------------------ Step C
def base_rate_for(question: dict, as_of: str, category: Optional[str], series: Optional[str]) -> dict:
    """The base-rate answer (``signals.base_rate.query``), own event excluded; falls back series -> category -> all."""
    horizon = _days(as_of, question["deadline"])
    excl = [question["event_ticker"]] if question.get("event_ticker") else []
    cat = canonical_category(category) if category else None
    tried, last = [], None
    for s, c in ((series, cat), (None, cat), (None, None)):
        if (s, c) in tried:
            continue
        tried.append((s, c))
        try:
            return br_query(question["text"], category=c, horizon_days=horizon, series=s, exclude_events=excl, as_of=as_of)
        except BaseRateError as e:
            last = e
    raise RuntimeError(f"no base rate: {last}")


# ------------------------------------------------------------------ Step D (comparison news: GKG)
def news_for(terms: list, as_of: str, k_total: int = 10, search=None, index: Optional[str] = NEWS_INDEX) -> tuple[list, list]:
    """(items, calls): GKG news-search hits, dated (first seen < as_of), deduplicated by URL. No index: no items, and each call says why."""
    if search is None and index in (None, NO_NEWS):
        return [], [{"tool": "news_search", "input": t, "error": "no news index on this computer", "at": _utc_now()} for t in terms[:3]]
    from ..runners.local_tools import skill_news_search
    from ..runners.denylist import denied_by
    search = search or skill_news_search(index)
    items, calls, seen = [], [], set()
    for term in terms[:3]:
        try:
            hits = search(term, as_of=as_of)
            calls.append({"tool": "news_search", "input": term, "n": len(hits), "at": _utc_now()})
        except Exception as e:  # noqa: BLE001 - a failed search is logged, not fatal
            calls.append({"tool": "news_search", "input": term, "error": str(e)[:200], "at": _utc_now()})
            continue
        for h in hits:
            m = _SEEN.search(h.get("snippet") or "")
            if not m or h["url"] in seen or denied_by(h["url"], "hidden_price"):
                continue
            seen.add(h["url"])
            items.append({"id": f"n{len(items) + 1}", "kind": "news", "claim": (h.get("title") or h["url"])[:300],
                          "source_url": h["url"], "published_at": m.group(1), "query": term, "snippet_only": True})
            if len(items) >= k_total:
                return items, calls
    return items, calls


# ------------------------------------------------------------------ the pack
def build_pack(snap, *, ticker: Optional[str] = None, question_spec: Optional[dict] = None, use_market: bool = True,
               news: str = "gkg", use_target_price: bool = False, news_terms: Optional[list] = None,
               search=None, record_id: Optional[str] = None) -> dict:
    """Steps A-D. ``news``: "gkg" (code searches the frozen GKG index), "web" (the model searches; no hits here),
    "none". ``use_market``: False drops Step B (the S arm)."""
    as_of = snap.as_of_utc
    target_row, cat, series = None, None, None
    if ticker:
        question, target_row = question_for_ticker(snap, ticker)
        cat, series = target_row.get("category"), target_row.get("series_ticker")
        mode = "forecast" if use_target_price else "hidden_price"
    else:
        if question_spec is None:
            raise ValueError("free text needs a question spec (Step A JSON)")
        question = question_for_text(question_spec)
        cat = question_spec.get("category")
        mode = "no_market"
    deny = denied_for(snap, target_row) if (target_row is not None and not use_target_price) else \
        {"tickers": [], "twins": {}}
    view = snap.view(deny["tickers"])
    br = base_rate_for(question, as_of, cat, series)
    p0 = float(br["p0"])
    mk = market_inputs(view, target_row, question["text"], p0) if use_market else {"related": [], "items": [], "bounds": []}
    terms = news_terms or (question_spec or {}).get("search_terms") or [question["text"]]
    src = news_source(snap)
    if news == "gkg":
        nitems, ncalls = news_for(list(terms), as_of, search=search, index=src["index"])
    else:
        nitems, ncalls = [], []
    at = _utc_now()
    retrieval = [{"url": f"{KALSHI_API}/events?status=open&with_nested_markets=true", "retrieved_at": as_of,
                  "how": "snapshot pull"}]
    retrieval += [{"url": x["source_url"], "retrieved_at": as_of, "how": "snapshot row"} for x in mk["items"]]
    retrieval += [{"url": x["source_url"], "retrieved_at": at, "how": "news_search listing", "listed": True}
                  for x in nitems]
    target = None
    if target_row is not None:
        target = {"ticker": target_row["ticker"], "price": target_row["price"], "bid": target_row.get("bid"),
                  "ask": target_row.get("ask"), "spread": target_row.get("spread"),
                  "volume_24h": target_row.get("volume_24h"), "open_interest": target_row.get("open_interest"),
                  "price_source": target_row.get("price_source"), "category": target_row.get("category")}
    rid = record_id or f"harness:{question['question_id']}:{snap.snapshot_id}"
    return {"harness_version": HARNESS_VERSION, "record_id": rid, "mode": mode, "as_of": as_of,
            "snapshot_id": snap.snapshot_id, "snapshot": snapshot_info(snap), "question": question, "category": canonical_category(cat) if cat else None,
            "base_rate": br, "p0": p0, "market": mk, "news": {"source": news, "snapshot": src["snapshot"] if news == "gkg" else None,
                                                             "search_rule": NEWS_SEARCH_RULE if news == "gkg" else None,
                                                             "index": src["index"], "covered_until": src["covered_until"],
                                                             "items": nitems, "calls": ncalls},
            "sisters": sisters_of(deny["tickers"], view.snap.by_ticker), "denied": deny, "use_target_price": use_target_price, "retrieval_log": retrieval,
            "_target": target}


def model_view(pack: dict) -> dict:
    """What Step E is shown: no target price, no twin price, no raw rows."""
    q = pack["question"]
    br = pack["base_rate"]
    items = []
    for x in pack["market"]["items"]:
        items.append({"id": x["id"], "kind": x["kind"], "claim": x["claim"], "default_log_lr": x["default_log_lr"],
                      "liquidity_weight": x["weight"]})
    for x in pack["news"]["items"]:
        items.append({"id": x["id"], "kind": "news", "claim": x["claim"], "published_at": x["published_at"],
                      "url": x["source_url"]})
    view = {"question": q["text"], "resolution_criteria": q["resolution_criteria"], "deadline": q["deadline"],
            "edge_cases": q["edge_cases"], "as_of": pack["as_of"],
            "prior": {"p0": pack["p0"], "n": br["n"], "k": br["n_yes"], "class": br["matched"]["class"]},
            "evidence": items}
    if pack.get("use_target_price") and pack.get("_target"):
        view["market_price_of_this_question"] = pack["_target"]["price"]
    check_model_view(view, pack)
    return view


def check_model_view(view: dict, pack: dict) -> None:
    """Refuse a hidden-price view in which the target's price appears (0.63, .63, 63c, 63%, 63 cents)."""
    from ...forecaster.world import LeakError
    if pack.get("use_target_price") or not pack.get("_target"):
        return
    from ..bank.tasks import find_prices
    text = json.dumps(view, ensure_ascii=False)
    hits = find_prices(text, [pack["_target"]["price"]]) if pack["_target"].get("price") is not None else []
    if hits:
        # a sibling can share the price by chance; only a claim that names the target ticker is a leak
        if names_ticker(pack["_target"]["ticker"], text, pack.get("sisters")):
            raise LeakError(f"the model view shows the target {pack['_target']['ticker']}'s price")
        pack.setdefault("notes", []).append(f"target price value also appears in the view by coincidence: {hits[:3]}")


def br_output_text(pack: dict) -> str:
    """The logged base-rate tool output, in the form L1 (``provenance.base_rate_outputs``) reads."""
    return BR_TAG + json.dumps(pack["base_rate"], ensure_ascii=False)
