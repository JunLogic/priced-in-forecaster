"""harness-v0.4, from the choice to the record: REVEAL (prices and counts of what was chosen), the JUDGE's brief, and the sums.

**Starting points** (``_start``), the first that fits:

1. ``market``: a chosen market asks this part, quoted on both sides with a spread of at most ``MAX_START_SPREAD``. lo/hi = bid, ask. Weak if
   the part has a condition that the market does not have;
2. ``same_kind``: at least 4 past events of the same kind, chosen without their outcomes. One event, one vote. If those questions ran for a very
   different time (``SPAN_LIMIT``), the start is weak, its sentence says so and its range is wider: three months say little about two years, and
   compounding is no way out, because such questions are asked mostly about people already in trouble;
3. ``category``: how often questions of this broad category ended in YES (the base-rate table, one event one vote). Always weak, unless
   it is the question's own series. It describes whole questions, so the parts of a breakdown share it (``arithmetic.share_rate``);
4. ``history`` replaces a WEAK 2 or 3 in live mode: a count of past cases from a cited page, checked by code, made before the judgement (``counts``).

A weak start says why in ``note``. The report widens it by 0.7 in log-odds each way (``docs/method/EXPLAIN_SPEC.md``).

**What code does to an evidence item** (it says so in the item's ``note``): an aggregator or a headline that its own text does not support
counts half; news that was out before people were last active in the market a part starts from is not counted again, nor is the second report
of one fact; a page this run never saw, a page dated after the snapshot and a denied site do not count.

**Which way a price may push** (``price_errors``). The judge says what chance of its part a price alone suggests. The push has to go from the start
towards that chance and not past it; a price that suggests no number stays small; a "needed" price above the start cannot push down.

**Limits.** A "needed" market caps its part at its ask, and in a chain the whole. The bounds of the question's own event (ladder,
exclusive outcomes) cap the whole. Going past one fails the record unless a counted item says why with the words "outside the bound".
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from statistics import median
from typing import Optional, Sequence

from ..arithmetic import MethodArithmeticError, logit, parts_arithmetic, share_rate
from ..l1 import ARITH_TOL, check_records, normalise_url, source_domain
from ..provenance import BR_TAG, SETUP_TOOL
from ..runners.denylist import denied_by
from ..schema import parse_utc, parse_when
from ..version import METHOD_VERSION_PARTS
from . import HARNESS_VERSION_PARTS
from .agree import item_conflict, left_over, wording_near
from .assemble import BOUND_REASON, BOUND_TOL, _direction, _utc_now
from .find import direction_unclear, names_ticker, near_deadline, sisters_of, other_side, same_question, words
from .market import (KALSHI_API, _claim, _floored, _strike_value, _wording, default_log_lrs, denied_for, implied_items, liquidity_weight, market_url,
                     related_markets)
from .pack import _days, base_rate_for, news_for, news_source, snapshot_info
from .odds_seen import odds_in
from .plan import candidates, clean_choice, commitment
from .quality import WEAK_FACTOR, in_price, is_aggregator, same_story, source_name
from .sentences import number_errors, timing_errors, voice_errors

__all__ = ["PROMPT_VERSION_PARTS", "open_candidates", "reveal", "view_of", "judge_prompt", "judge_schema", "validate_parts", "finish_parts"]

# v10 (harness-v0.4.7): no template holds a number or an id; every chosen market comes with a reason; the judge says "towards" and writes its reason before its number.
PROMPT_VERSION_PARTS = "judge-v11"  # v11 (harness-v0.4.8): a ladder without a number of its own shows its other steps. v9 (harness-v0.4.5): the choice step also asks for the opposite question; the judge's own text is that of v8, plus one paragraph when a try is repeated
MAX_START_SPREAD = 0.20
FIRM_SPREAD, FIRM_WEIGHT = 0.08, 0.15
MAX_LR, MAX_WEB, MAX_NEWS = 3.0, 6, 10
SPAN_LIMIT = 3.0       # past questions that ran more than 3 times shorter or longer than this one has left
SPAN_WIDEN = 1.4       # log-odds each way for such a start: twice what any weak start gets
VAGUE_PRICE = 0.4      # the most a price may push when the judge cannot say what chance it suggests
PRICE_SLACK = 0.1
MAX_SENTENCE = 260
SHARED = "Counts for less: we already start from another market price on this, so the two share the say, and the one with more money in it has more."


def _pct(p: float) -> str:
    v = 100 * float(p)
    return f"{v:.0f}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"


# ------------------------------------------------------------------ hide, then offer
def open_candidates(snap, question: dict, plan: dict, target_row: Optional[dict], *, use_market: bool = True,
                    use_target_price: bool = False, same_kind=None) -> tuple[dict, dict]:
    """(candidates, hidden): code hides the markets that ask the question BEFORE the model sees the list."""
    hidden = {"tickers": [], "twins": {}, "best": None, "opposite": []} if use_target_price or not use_market and target_row is None else \
        same_question(snap, question, target_row)
    own = (target_row or {}).get("event_ticker")
    skip = [own] if own and plan["structure"] == "single" and _has_family(snap, own) else []  # its neighbours come in as computed items
    return candidates(snap, question, plan, hidden["tickers"], use_market=use_market, skip_events=skip, same_kind=same_kind,
                      own_event=own, aside=hidden["tickers"] if target_row is None else ()), hidden


def _has_family(snap, event: str) -> bool:
    from .market import _event_family, LADDER_ABOVE, LADDER_BELOW, MUTUALLY_EXCLUSIVE
    f = _event_family(snap, event)
    return f is not None and f["relation"] in (LADDER_ABOVE, LADDER_BELOW, MUTUALLY_EXCLUSIVE)


# ------------------------------------------------------------------ starting points
def _market_start(row: dict, as_of: int, given: Optional[str] = None, alive: Optional[tuple] = None, exact: bool = False) -> Optional[dict]:
    bid, ask = row.get("bid"), row.get("ask")
    if not bid or not ask or not 0 < row["price"] < 1 or ask - bid > MAX_START_SPREAD or not bid <= row["price"] <= ask:
        return None
    w = liquidity_weight(row, as_of)
    why = []
    if not _has_money(row):
        return None
    if ask - bid > FIRM_SPREAD:
        why.append("buyers and sellers are far apart")
    if w < FIRM_WEIGHT:
        why.append("very little money is in this market")
    note = f"This is a thin market: {' and '.join(why)}." if why else ""
    if given:
        note = (note + " The market does not assume our condition.").strip()
    return {"kind": "market", "p": row["price"], "lo": bid, "hi": ask, "weak": bool(note),
            "sentence": f"The prediction market {_market_label(row).removeprefix('Kalshi, a prediction market: ')} stands at {_pct(row['price'])}. "
            + ("It asks exactly this." if exact else "The AI model chose it as a question close to this step." + (" It does not assume what comes before in the chain." if given else "")) + (
                "" if alive is None else " People traded in it during the day before we took this price." if alive[1] == "traded" else
                f" Its price has changed since {_day(datetime.fromtimestamp(alive[0], timezone.utc).strftime('%Y-%m-%d'))}."),
            "source_label": _market_label(row), "source_url": market_url(row["ticker"]), "ticker": row["ticker"],
            "note": note or None}


def _market_label(row: dict) -> str:
    m = re.fullmatch(r"(.*?) \[(.*)\]", _wording(row))
    return f"Kalshi, a prediction market: “{m[1]}” ({m[2]})"[:220] if m else f"Kalshi, a prediction market: “{_wording(row)}”"[:220]


def _depth_weight(d: dict) -> float:
    """How much a price can carry: a narrow spread and a lot of money. ``market.liquidity_weight`` without its age rule, because Kalshi's ``updated_time`` does
    not say when a price moved."""
    return liquidity_weight({k: d.get(k) for k in ("spread", "open_interest", "volume_24h")}, 0)


def _share(it: dict, x: dict, part: dict) -> float:
    """The factor on a price's push when its part STARTS from a market price: two prices on one contest share the say by how much each can carry. So a market
    with 169 contracts cannot overrule one with 5,509."""
    lr, s, w0 = float(it.get("log_lr") or 0.0), _suggested(it, x), part.get("price_weight")
    if not w0 or s is None or lr == 0.0 or not 0 < s < 1:
        return 1.0
    w = _depth_weight(x["detail"])
    most = abs(logit(s) - logit(part["start"]["p"])) * w / (w + w0)
    return min(1.0, most / abs(lr))


def _has_money(row: dict) -> bool:
    return float(row.get("open_interest") or 0) >= 1 or float(row.get("volume_24h") or 0) >= 1


def _count_start(c: dict, kind: str, days: float, ages: Sequence[int]) -> dict:
    share = c["event_votes"] / c["n_events"]
    typical, why = median(ages), []
    if c["weak"]:
        why.append(f"there are only {c['n_events']} past cases")
    far = bool(days) and not 1 / SPAN_LIMIT <= (typical + 7) / (days + 7) <= SPAN_LIMIT
    if far:
        why.append(f"those questions ran for about {_span(typical)}, this one has {_span(days)} left")
    return {"kind": "same_kind", "p": c["p"], "lo": c["lo"], "hi": c["hi"], "weak": bool(why),
            "sentence": f"Among {c['n_events']} past questions of the same kind, {_pct(round(share, 2))} ended this way." + _pulled(share, c["p"], c["n_events"])
            + (f" But they ran for only about {_span(typical)} and this one has {_span(days)} to go, so this is a rough guide." if far and typical < days else
               f" But they ran for about {_span(typical)} and this one has only {_span(days)} to go, so this is a rough guide." if far else ""),
            "widen": SPAN_WIDEN if far else None,
            "source_label": f"Settled prediction markets of the same kind{': ' + kind if kind else ''}"[:200], "source_url": None,
            "n": c["n"], "k": c["k"], "n_events": c["n_events"], "event_votes": c["event_votes"],
            "note": _sentence(why)}


def _pulled(share: float, p: float, n: int = 0) -> str:
    """Why the start is not the plain share (Laplace's rule: two imagined cases, one of each)."""
    return f" With {'so few' if n < 20 else 'only ' + str(n)} cases we start a little closer to the middle, at {_pct(round(p, 2))}." if _pct(round(share, 2)) != _pct(round(p, 2)) else ""


def _sentence(why: Sequence[str]) -> Optional[str]:
    s = "; ".join(why)
    return f"{s[0].upper()}{s[1:]}." if s else None


def _span(days: float) -> str:
    if days < 60:
        return f"{max(1, round(days))} days"
    return f"{round(days / 30.4)} months" if days < 700 else f"{days / 365:.0f} years"


def _category_start(br: dict, formula: str = "product", parts: int = 1) -> dict:
    """``parts`` > 1: the rate is one of whole questions, so the parts share it (``arithmetic.share_rate``)."""
    ci = br["ci95_event_weighted"]
    p, lo, hi = (share_rate(formula, x, parts) for x in (br["p0_event_weighted"], *ci))
    own_series = br["matched"]["class"].startswith("series ")
    what = "earlier questions of the same series" if own_series else \
        f"past questions about {br['matched']['category']}" if br["matched"]["class"].startswith("category") else "past questions of all kinds"
    return {"kind": "category", "p": p, "lo": min(p, lo), "hi": max(p, hi), "weak": not own_series or parts > 1,
            "sentence": f"Of {br['n_events']} {what}, {_pct(round(br['frequency_event_weighted'], 2))} ended in Yes."
            + (_pulled(br["frequency_event_weighted"], br["p0_event_weighted"], br["n_events"]) if parts == 1 else "")
            + (f" That is for whole questions; shared equally over our {parts} {'routes' if formula == 'sum_exclusive' else 'steps'}, each starts at {_pct(round(p, 2))}."
               if parts > 1 else ""),
            "source_label": "Settled prediction markets: " + br["matched"]["class"], "source_url": None, "n": br["n"], "k": br["n_yes"],
            "n_events": br["n_events"], "query_hash": br["query_hash"], "shared_by": parts if parts > 1 else None,
            "note": None if own_series and parts == 1 else "These questions share the topic, not the situation."}


# ------------------------------------------------------------------ reveal
def reveal(snap, question: dict, plan: dict, cand: dict, hidden: dict, choice_raw, *, target_row: Optional[dict] = None, news: str = "gkg",
           use_market: bool = True, use_target_price: bool = False, same_kind=None, category: Optional[str] = None, search=None,
           record_id: Optional[str] = None, compare_with: Optional[str] = None) -> dict:
    """The pack. ``compare_with``: a market that the USER says asks the question; it is hidden and shown at the end, and nothing else. The choice is cleaned and hashed first (``pack["choice"]["sha256"]``); prices and outcomes are read after that."""
    if compare_with and compare_with not in snap.by_ticker:
        raise ValueError(f"no market {compare_with} in this snapshot")
    choice, dropped = clean_choice(choice_raw, plan, cand)
    sha, chosen_at = commitment(plan, cand, choice), _utc_now()
    as_of, ids = snap.as_of_utc, cand["market_ids"]
    # ---- the model's price-blind check adds to what code hid; it never takes anything away
    asks = {**ids, **(cand.get("aside_ids") or {})}
    named, reverse = [asks[i] for i in choice["same_question"]], [asks[i] for i in choice.get("opposite_question") or []]
    deny = set(hidden["tickers"])
    for t in [*named, *reverse, *([compare_with] if compare_with else [])]:
        deny |= {t, *denied_for(snap, snap.by_ticker[t])["tickers"], *other_side(snap, t)}
    twins = {**hidden["twins"], **{t: "named by the model, without its price" for t in named + reverse if t not in hidden["twins"]}}
    if use_target_price:
        deny, named, reverse, compare_with = set(), [], [], None
    # ---- the market that asks the question: the ticker, else what the user or the model's check names. A likeness of words alone names nothing (review A6, M2)
    # ---- and only if its own words are near the question's (harness-v0.4.7); it stays hidden either way. An opposite question often names somebody else, so its words prove nothing
    far = [t for t in named if t not in hidden["tickers"] and not wording_near(question["text"], _wording(snap.by_ticker[t]))]
    if far:
        dropped.append(f"{len(far)} market(s) that the model called the same question: hidden, but not shown as a comparison, because the wording is about something else")
    named = [t for t in named if t not in far]
    pick = lambda ts: max(ts, key=lambda t: (near_deadline(snap, t, question), liquidity_weight(snap.by_ticker[t], snap.as_of), t)) if ts else None  # noqa: E731
    best = compare_with or pick(named) or pick(reverse)
    if best in named and best not in reverse and best != compare_with and (best in (hidden.get("opposite") or []) or direction_unclear(question["text"], snap.by_ticker[best])):
        dropped.append("the market that asks the question: the model calls it the same question, the wording says the opposite or leaves it open; no price is shown rather than a guess")
        best = None
    answer = target_row or (snap.by_ticker[best] if best else None)
    flipped = target_row is None and best is not None and (best in reverse or best in (hidden.get("opposite") or []))  # code found it by taking the negation out of the question, and the market's own title has none
    view = snap.view(deny)
    # ---- prices, from here on
    single, days = plan["structure"] == "single", _days(as_of, question["deadline"])
    series = (target_row or {}).get("series_ticker")
    br = base_rate_for(question, as_of, category or (target_row or {}).get("category"), series)
    not_used, rows = [], []
    for m in choice["markets"]:
        t = ids[m["id"]]
        if t in deny:
            dropped.append(f"{m['id']}: hidden, it asks the question itself")
            continue
        rows.append({**m, "row": view.row(t)})
    parts, outputs = [], [br]
    for p in plan["parts"]:
        pbr = br if single else base_rate_for({**question, "text": p["question"]}, as_of, p.get("category") or category, None)
        if not single:
            outputs.append(pbr)
        asks = sorted((r for r in rows if r["part"] == p["id"] and r["relation"] == "asks_part"),
                      key=lambda r: (-liquidity_weight(r["row"], snap.as_of), r["row"]["ticker"]))
        start = None
        if single and use_target_price and target_row is not None:
            start = _market_start(target_row, snap.as_of, None, snap.alive_at(target_row["ticker"]), exact=True)
        for r in asks:
            if r.get("if_yes") == "less likely":  # "Will the leader be out", 5%, is not the chance that the leader stays (harness-v0.4.10)
                r["relation"] = "bears_on"
                continue
            s = _market_start(r["row"], snap.as_of, p["given"], snap.alive_at(r["row"]["ticker"])) if start is None else None
            if s is not None:
                start, r["is_start"] = s, True
            else:
                r["relation"], r["asked"] = "bears_on", True  # it asks the part, but is too thin or wide to start from
        c = choice["same_kind"].get(p["id"])
        if start is None and c and same_kind is not None:
            hits = [cand["past_ids"][i] for i in c["same_way"]], [cand["past_ids"][i] for i in c["reverse"]]
            n = same_kind.count(*hits)
            if n["enough"]:
                start = _count_start(n, c["kind"], days, [h["days_open"] for x in hits for h in x])
        start = start or _category_start(pbr, "sum_exclusive" if plan["structure"] == "routes" else "product", len(plan["parts"]))
        same_event = {r["row"]["event_ticker"] for r in rows if r.get("is_start") and r["part"] == p["id"]}
        for r in rows:
            if r["part"] == p["id"] and not r.get("is_start") and r["row"]["event_ticker"] in same_event:
                r["same_event"] = True
        thin = start["kind"] == "market" and _market_start(snap.by_ticker[start["ticker"]], snap.as_of)["weak"]  # weak for want of money, not of a condition
        depth = _depth_weight(snap.by_ticker[start["ticker"]]) if start["kind"] == "market" else None
        alive = snap.alive_at(start["ticker"]) if start["kind"] == "market" and not thin else None
        parts.append({**{k: p[k] for k in ("id", "name", "question", "given")}, "start": start, "price_alive_at": alive[0] if alive else None,
                      "price_weight": depth})
    if plan["structure"] == "routes" and sum(p["start"]["p"] for p in parts) >= 1.0:
        dropped.append("the starting points of the routes add up to more than 100%, so the breakdown was dropped")
        plan = {**plan, "structure": "single", "note": "The routes could not be told apart well enough, so the question is taken as a whole."}
        parts = [{"id": "A", "name": "The whole question", "question": question["text"], "given": None, "start": _category_start(br),
                  "price_alive_at": None}]
        for r in rows:
            r.update(part="A", relation="bears_on" if r["relation"] != "bears_on" else "bears_on", is_start=False)
        single = True
    # ---- market items: first what the question's own event implies (only if the check names it and its last date is ours), then the chosen markets
    items, bounds, k = [], [], 0
    sure = answer is not None and use_market and not use_target_price and not flipped and (target_row is not None or best in named and near_deadline(snap, best, question))
    imp = implied_items(view, answer, related_markets(view, answer, question["text"])) if sure else []
    for it, d in zip(imp, default_log_lrs(imp, parts[0]["start"]["p"]) if single else [0.0] * len(imp)):
        k += 1
        if single:
            items.append({"id": f"m{k}", "kind": "market_implied", "subkind": it["kind"], "part": "A", "relation": "implied", "claim": _claim(it) + _steps_of(it),
                          "implied_p": it["implied_p"], "bound": it["bound"], "weight": it["weight"], "default_log_lr": d,
                          "sources": it["sources"], "detail": it, "source_url": market_url(it["sources"][0]),
                          "source_label": "Kalshi: the other outcomes of the same event"})
        bounds.append({"item": f"m{k}", "part": None, "lo": it["bound"][0], "hi": it["bound"][1], "why": "the other prices of the same event"})
    in_implied = {s for it in imp for s in it["sources"]} if single else set()
    for r in rows:
        row = r["row"]
        if r.get("is_start"):
            continue
        if row["ticker"] in in_implied:
            continue
        name = _wording(row)
        if r.get("same_event"):
            not_used.append({"part": r["part"], "name": name[:200], "why": "It belongs to the same market as the starting point, so its price says the same thing twice.",
                             "source_url": market_url(row["ticker"])})
            continue
        k += 1
        sp = "" if row.get("bid") is None or row.get("ask") is None else f", bid {_pct(row['bid'])}, ask {_pct(row['ask'])}"
        it = {"id": f"m{k}", "kind": "market_context", "subkind": r["relation"], "part": r["part"], "relation": r["relation"],
              **{x: r[x] for x in ("if_yes", "link") if r.get(x)},
              "claim": f"Prediction market: \"{name}\" stands at {_pct(row['price'])} ({'last trade' if row.get('price_source') == 'last' else 'mid price'}{sp}; "
                       f"open interest {float(row.get('open_interest') or 0):.0f} contracts).",
              "asked": bool(r.get("asked")), "implied_p": None, "bound": None, "weight": liquidity_weight(row, snap.as_of), "default_log_lr": 0.0, "sources": [row["ticker"]],
              "detail": {"ticker": row["ticker"], "event_ticker": row["event_ticker"], "title": name, "price": row["price"], "bid": row.get("bid"),
                         "ask": row.get("ask"), "volume_24h": row.get("volume_24h"), "open_interest": row.get("open_interest"), "spread": row.get("spread"), "money": _has_money(row)},
              "source_url": market_url(row["ticker"]), "source_label": _market_label(row)}
        if r["relation"] == "needed" and row.get("ask"):
            it["bound"] = [0.0, round(_floored(0.0, float(row["ask"]))[1], 6)]
            bounds.append({"item": it["id"], "part": r["part"], "lo": 0.0, "hi": it["bound"][1], "why": "this has to happen first"})
        items.append(it)
    # ---- news from our own index, originals first
    src = news_source(snap)
    nitems, ncalls = news_for(plan["news_searches"], as_of, k_total=60, search=search, index=src["index"]) if news in ("gkg", "web") else ([], [])
    if not use_target_price:  # a headline can hold the answer too: "Traders give X a 70% chance"
        priced = [x for x in nitems if odds_in(x["claim"], question)[0]]
        nitems = [x for x in nitems if x not in priced]
        if priced:
            dropped.append(f"{len(priced)} headline(s) with odds on the question")
    nitems = _rank_news(_about(nitems, question, plan))
    retrieval = [{"url": f"{KALSHI_API}/events?status=open&with_nested_markets=true", "retrieved_at": as_of, "how": "snapshot pull"}]
    urls = [p["start"]["source_url"] for p in parts if p["start"].get("source_url")] + [x["source_url"] for x in items + not_used]
    retrieval += [{"url": u, "retrieved_at": as_of, "how": "snapshot row"} for u in dict.fromkeys(urls)]
    retrieval += [{"url": x["source_url"], "retrieved_at": _utc_now(), "how": "news_search listing", "listed": True} for x in nitems]
    return {"harness_version": HARNESS_VERSION_PARTS, "prompt_version": PROMPT_VERSION_PARTS,
            "record_id": record_id or f"harness4:{question['question_id']}:{snap.snapshot_id}",
            "mode": ("forecast" if use_target_price else "hidden_price") if target_row is not None else "no_market", "as_of": as_of,
            "snapshot_id": snap.snapshot_id, "snapshot": snapshot_info(snap), "question": question, "category": br["matched"]["category"],
            "base_rate": br, "base_rate_outputs": outputs, "p0": float(br["p0"]), "structure": plan["structure"], "note": plan["note"], "parts": parts,
            "plan": plan, "market": {"related": [], "items": items, "bounds": bounds, "not_used": not_used,
                                     "n_offered": len(ids), "n_chosen": len(choice["markets"])},
            "news": {"source": news, "snapshot": src["snapshot"], "index": src["index"], "covered_until": src["covered_until"], "items": nitems,
                     "calls": ncalls},
            "sisters": sisters_of(deny, snap.by_ticker),
            "denied": {"tickers": sorted(deny), "twins": twins, "hidden_by_code": hidden["tickers"], "hidden_by_model": named + reverse + far},
            "use_target_price": use_target_price, "retrieval_log": retrieval,
            "choice": {"sha256": sha, "chosen_at": chosen_at, "prices_read_at": _utc_now(), "order": "plan, choice, hash, then prices and outcomes",
                       "choice": choice, "dropped": dropped, "offered_markets": ids},
            "_target": _target(answer, question, target_row, target_row is not None or (best is not None and near_deadline(snap, best, question)), flipped,
                               "all" if imp else "some" if answer is not None and any(r["row"]["event_ticker"] == answer["event_ticker"] for r in rows) else None)}


_COMMON = frozenset("""will would can could should does did has have who what when where which how the and for from with after before between during under over this that its his her
their new next first last january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday
sunday yes government party parliament congress committee minister prime president united states ministry department group company port state national court
member members standing formal""".split())


def _about(items: list, question: dict, plan: dict) -> list:
    """Headlines that name somebody or something the question is about, those with the most shared words first. A word search alone also brings "Port City Java
    cites expiring lease" for a question about the lease of Darwin Port."""
    texts = [question["text"], *[e for p in plan["parts"] for e in p["entities"]]]
    names = {w for t in texts for m in re.findall(r"\b[^\W\d_a-z][\w-]{1,}", t) for w in words(m) if w not in _COMMON}
    if not names:
        return items
    want = names | {w for t in [question["text"], *plan["news_searches"]] for w in words(t)}
    kept = [x for x in items if words(x["claim"]) & names]
    return sorted(kept, key=lambda x: -min(3, len(words(x["claim"]) & want)))


def _rank_news(items: list) -> list:
    """Original reports before aggregators, one per story, the search's order otherwise; at most ``MAX_NEWS``."""
    for x in items:
        x["aggregator"] = is_aggregator(x["source_url"])
    out = []
    for x in sorted(items, key=lambda x: x["aggregator"]):
        if not any(same_story(x["claim"], y["claim"]) for y in out):
            out.append(x)
    out = out[:MAX_NEWS]
    for i, x in enumerate(out, 1):
        x["id"] = f"n{i}"
    return out


def _day(iso: str) -> str:
    d = datetime.strptime(iso[:10], "%Y-%m-%d")
    return f"{d.day} {d:%B %Y}"


def _target(row: Optional[dict], question: dict, target_row: Optional[dict], exact: bool, flipped: bool = False, siblings: Optional[str] = None) -> Optional[dict]:
    """The hidden market. ``flipped``: it asks the opposite, so its price is turned round. ``siblings``: whether the judge saw prices of the same event's other
    outcomes: "all" (what they imply together), "some" or None."""
    if row is None:
        return None
    keep = {k: row.get(k) for k in ("ticker", "price", "bid", "ask", "spread", "volume_24h", "open_interest", "price_source", "category")}
    caveats = []
    if flipped:
        turn = lambda x: None if x is None else round(1.0 - float(x), 6)  # noqa: E731
        keep.update(price=turn(row["price"]), bid=turn(row.get("ask")), ask=turn(row.get("bid")))
        caveats.append(f"The market asks the opposite question and stands at {_pct(row['price'])}; we turned its price round.")
    if target_row is None:
        close = datetime.fromtimestamp(int(row["close_time"]), timezone.utc).strftime("%Y-%m-%d") if row.get("close_time") else None
        if close and close != question["deadline"]:
            caveats.append(f"Its last possible date is {_day(close)}, ours is {_day(question['deadline'])}.")
    if float(row.get("open_interest") or 0) < 100:
        caveats.append("Very little money is in this market, so its price is a weak guide.")
    return {**keep, "title": _wording(row), "url": market_url(row["ticker"]), "caveat": " ".join(caveats) or None, "exact": exact, "flipped": flipped, "siblings": siblings}


def target_reference(pack: dict) -> dict:
    """The pack as it may lie in a folder that the judging model can read: which market is hidden, without its price (review A6, S1)."""
    t = pack.get("_target")
    if not t or pack.get("use_target_price"):
        return pack
    return {**pack, "_target": None, "_target_ref": {k: t[k] for k in ("ticker", "exact", "flipped", "siblings")}}


def reveal_target(pack: dict, snap) -> dict:
    """The pack with the hidden price looked up again in its snapshot, for the finish."""
    r = pack.get("_target_ref")
    if not r or pack.get("_target"):
        return pack
    own = pack["question"].get("market_ticker") == r["ticker"]
    row = snap.by_ticker[r["ticker"]]
    return {**{k: v for k, v in pack.items() if k != "_target_ref"}, "_target": _target(row, pack["question"], row if own else None, r["exact"], r["flipped"], r["siblings"])}


# ------------------------------------------------------------------ what the judge sees
def view_of(pack: dict) -> dict:
    q = pack["question"]
    parts = []
    for p in pack["parts"]:
        s = p["start"]
        d = {"id": p["id"], "name": p["name"], "question": p["question"], **({"given": p["given"]} if p["given"] else {}),
             "start": round(s["p"], 4), "start_from": s["sentence"] + (f" {s['note']}" if s.get("note") else ""), "start_is_weak": s["weak"], **({"start_counts": s["rule"]} if s.get("rule") else {}),
             **({"already_in_start": f"The subject's own record: {s['counts'][0]['k']} of {s['counts'][0]['n']} periods. The acts (" + "; ".join(c["how"] for c in s["cases"] if c["yes"]) + ") and the quiet periods between and after them are in the start. They are no new evidence"} if s.get("without") else {})}
        if p.get("price_alive_at"):
            d["price_holds_news_until"] = datetime.fromtimestamp(int(p["price_alive_at"]), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        parts.append(d)
    ev = [{"id": x["id"], "kind": x["kind"], "part": x["part"], **({x_: x[x_] for x_ in ("relation", "if_yes", "link") if x.get(x_)} if x["kind"] == "market_context" else
                                                                  {"default_log_lr": x["default_log_lr"]}), "claim": x["claim"]}
          for x in pack["market"]["items"]]
    ev += [{"id": x["id"], "kind": "news", "claim": x["claim"], "published_at": x["published_at"], "url": x["source_url"],
            **({"aggregator": True} if x.get("aggregator") else {})} for x in pack["news"]["items"]]
    limits = [f"{'The whole answer' if b['part'] is None else 'Part ' + b['part']} cannot be above {_pct(b['hi'])}"
              + (f" or below {_pct(b['lo'])}" if b["lo"] > 0 else "") + f" ({b['why']}: {b['item']})" for b in pack["market"]["bounds"]
              if b["hi"] < 1 or b["lo"] > 0]
    view = {"question": q["text"], "yes_if": q["resolution_criteria"], "deadline": q["deadline"], "edge_cases": q["edge_cases"], "as_of": pack["as_of"],
            "structure": pack["structure"], "parts": parts, "evidence": ev, "limits": limits}
    _no_answer(view, pack)
    return view


def _no_answer(view: dict, pack: dict) -> None:
    """Raises ``LeakError`` if anything of a hidden market is in the view: its ticker, its page or an item made from it."""
    from ...forecaster.world import LeakError
    if pack.get("use_target_price"):
        return
    text, deny = json.dumps(view, ensure_ascii=False), set(pack["denied"]["tickers"])
    bad = [t for t in deny if names_ticker(t, text, pack.get("sisters"))] + [x["id"] for x in pack["market"]["items"] if deny & set(x["sources"])] + \
        [p["id"] for p in pack["parts"] if p["start"].get("ticker") in deny]
    if bad:
        raise LeakError(f"the model view shows a market that asks the question: {bad}")


_S = {"type": "string"}
_TOWARDS = {"type": "string", "enum": ["Yes", "No", "neither"]}
# the order is the order in which a model with a fixed answer format writes: what we learned, why it matters, which way, and only then the size
_ITEM = {"id": _S, "part": _S, "use": {"type": "boolean"}, "accept_default": {"type": "boolean"}, "name": _S,
         "learned": _S, "why": _S, "towards": _TOWARDS, "suggests": {"type": ["number", "null"]}, "log_lr": {"type": "number"}, "already_in_price": {"type": "boolean"}, "same_fact_as": _S}
_WEB = {"claim": _S, "source_url": _S, "published_at": _S, "part": _S, "name": _S, "learned": _S, "why": _S, "towards": _TOWARDS, "log_lr": {"type": "number"},
        "headline_matches_text": {"type": "boolean"}, "own_reporting": {"type": "boolean"}, "already_in_price": {"type": "boolean"}, "same_fact_as": _S}
_CHANGE = {"event": _S, "when": _S, "direction": {"type": "string", "enum": ["up", "down"]}, "why": _S}


def _obj(props: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def judge_schema(web: bool) -> dict:
    p = {"items": {"type": "array", "items": _obj(_ITEM)}, "because": _S,
         "would_change": {"type": "array", "items": _obj(_CHANGE), "minItems": 2, "maxItems": 4},
         "unknowns": {"type": "array", "items": _S, "maxItems": 4}}
    if web:
        p = {"web_items": {"type": "array", "items": _obj(_WEB), "maxItems": MAX_WEB}, **p}
    return _obj(p)


JUDGE_BODY = """You are the judge in a forecast. A program has done the counting and will do the sums; you say what the evidence means. A \
reader who has never seen this project will read your sentences, so write plain English.

{view}

How the sums work: each part starts at "start". Every item you use moves its part up or down by its log_lr, which is ln(P(this evidence if \
YES) / P(this evidence if NO)). {combine} Judge every strength from the point where its part starts: evidence that says no more than the start already does gets 0. Do not calculate the result.
Sizes: 0.15 slight, 0.4 fair, 0.7 strong, 1.1 very strong. One news report is rarely worth more than 0.3. A total move of more than 1 in a part needs \
two independent sources that push the same way.
{web}
Going through the evidence:
- Prediction markets are usually the best evidence here. For a "market_context" item ask how much that price should move its part, given \
where the part already starts, and set accept_default to false. "if_yes" and "link" say why it was chosen, before anybody saw its price; if you see now that it has nothing to do with \
the question, set use to false. In "suggests" give the chance of its part (0 to 1) that this price ALONE points to, or null if \
it gives no number. A price moves its part from the start TOWARDS that chance, never past it and never the other way: a price that suggests more than the start pushes UP, even if \
the chance it suggests sounds low. With null, stay within 0.4. \
If the part already STARTS from a market price, that price knows about the rivals in the same contest; another price then counts only with a number in "suggests", and the program \
lowers its push if less money is behind it. Rivals' prices that belong together count once: 1 minus their sum is the most that is left for the others. For every item that is not a market_context price, "suggests" is null. A "market_implied" item has a size worked out by the program: accept_default true takes \
it, and log_lr is then ignored.
- A price is only worth something if people have money in it: look at the open interest.
- A part whose start is a market price already contains the news that was public by "price_holds_news_until". Set already_in_price to true for such \
news; it is then shown but not counted. You cannot see when a price moved, so never write that a price moved, or did not move, before or after something.
- If two reports tell the same fact, use one and put its id in same_fact_as of the other ("" otherwise; web items are w1, w2, ... in your order).
- Signs that one plan or one decision is on its way (it was announced, a unit was named for it, staff were sent) are not independent of each other. Give the most telling one its size \
and the others little.
- "towards": which answer to its part the item makes more likely, Yes or No. Decide it from your "why", before the size. log_lr is above 0 for Yes and below 0 for No; the program checks \
that the two and the sentence agree, and an item that contradicts itself does not count.
- Judge each part under its condition ("given"), and do not use the same reason in two parts.
- List items that you looked at and left out, with use false, log_lr 0 and the reason in "why", if a reader might wonder about them.
{limits}
Writing, for every item: "name" is a label of at most 7 words ("The company is suing"); "learned" is one sentence on what we found \
out; "why" is one sentence on why that makes a Yes more likely or less likely. No jargon and no item ids in these sentences. Write "we", never "I".
A chance or percentage may appear in a sentence only if it stands in that item's own claim. Your estimate itself is worked out later, so do not state one.
"because": the main reason for the answer in one short, plain sentence (at most 35 words), without any percentage. It stands at the top of the page.
"would_change": 2 to 4 events that could still happen and would move the forecast: what, when (a date or "any time"), direction, why. One event, one direction: not "reports that he stays or that he goes", not "a ruling on whether ...".
"unknowns": 0 to 4 short sentences on what we do not know and would like to.

Everything is as of {as_of}. Answer with one JSON object and nothing else:
{shape}"""

WEB_BODY = """
Search the web first: 2 to 6 searches (and at most 8 pages) for the latest dated reports, published before {as_of}. Open a page (WebFetch) before you use it, and report what the page \
says, not what the search result hints at. Report what you use in "web_items", with the URL from the search results. Prefer the outlet that did the reporting (or the court, ministry or company itself) over a site that rewrites others; \
set own_reporting to false for a page that retells another outlet's report, and it counts half. Every item needs the date of its page; leave out pages that show none, and pages dated {day} or later: they do not count, however good they are. If such a page \
reports something older, cite the older report of it. If the headline says something else than the text, look for the original, otherwise set headline_matches_text to false. \
Do not look at prediction markets, betting odds or forecasting sites (Kalshi, Polymarket, Metaculus, Manifold, sportsbooks): the answer has \
to be ours. If a page you need for another reason mentions such odds, do not use them.
"""

# no value here could stand as an answer: with "log_lr": 0.3 and "suggests": 0.5 in the template, the local model gave exactly these in 9 of 10 runs
_SHAPE_WEB = """{"web_items": [{"claim": "<what the page says>", "source_url": "<address of the page>", "published_at": "<YYYY-MM-DD>", "part": "<part id>",
   "name": "<at most 7 words>", "learned": "<one sentence>", "why": "<one sentence>", "towards": "<Yes, No or neither>", "log_lr": <number from -1.5 to 1.5>,
   "headline_matches_text": <true or false>, "own_reporting": <true or false>, "already_in_price": <true or false>, "same_fact_as": "<an id, or empty>"}],
 """
_SHAPE_REST = """"items": [{"id": "<id from the evidence list>", "part": "<part id>", "use": <true or false>, "accept_default": <true or false>, "name": "<at most 7 words>",
   "learned": "<one sentence>", "why": "<one sentence>", "towards": "<Yes, No or neither>", "suggests": <number from 0 to 1, or null>, "log_lr": <number from -1.5 to 1.5>,
   "already_in_price": <true or false>, "same_fact_as": "<an id, or empty>"}],
 "because": "<one sentence>", "would_change": [{"event": "<what could happen>", "when": "<a date, or any time>", "direction": "<up or down>", "why": "<one sentence>"}],
 "unknowns": ["<one short sentence>"]}"""


def judge_prompt(view: dict, pack: dict, web: bool) -> str:
    combine = {"single": "There is one part, and its result is the answer.", "chain": "The parts are then multiplied.",
               "routes": "The parts are then added."}[pack["structure"]]
    w = WEB_BODY.format(as_of=pack["as_of"], day=pack["as_of"][:10]) if web else ""
    lim = ("- \"limits\" say how high or low the related prices allow a part or the answer to be. Stay inside them. If you have a good reason not to, say "
           "it in the \"why\" of an item that pushes that way and include the words \"outside the bound\".\n") if view["limits"] else ""
    shape = _SHAPE_WEB + _SHAPE_REST if web else "{" + _SHAPE_REST
    return JUDGE_BODY.format(view=json.dumps(view, ensure_ascii=False, indent=1), combine=combine, web=w, limits=lim, as_of=pack["as_of"], shape=shape)


# ------------------------------------------------------------------ checking the judgement
TWO_WAYS = re.compile(r"\bwhether\b|\bor (?:will|that|not)\b|\b(?:stays?|remains?|kept|wins?)\b[^.]*\bor\b[^.]*\b(?:retires?|leaves?|resigns?|goes|loses?|replaced)\b", re.I)
OTHER_WAY = re.compile(r"\b(?:push|lower|raise|move|cut|lift|drag)\w*\b[^.]*\binstead\b", re.I)


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) <= MAX_LR


def _place(pack: dict, part: Optional[str]) -> tuple[list, list]:
    """(numbers, counts) that code computed for a part's start."""
    nums, counts = [], []
    for p in pack["parts"]:
        if part is None or p["id"] == part:
            s = p["start"]
            nums += [s["p"]]
            if s["kind"] == "same_kind" and s.get("n_events"):
                nums.append(s["event_votes"] / s["n_events"])
            if s.get("k") is not None and s.get("n"):
                counts.append((s["k"], s["n"]))
            counts += [(c["k"], c["n"]) for c in s.get("counts") or []]
    return nums, counts


def _suggested(it: dict, x: dict) -> Optional[float]:
    """The chance of its part that a price points to: the price itself when the market asks the part, else what the judge says."""
    if x.get("asked"):
        return float(x["detail"]["price"])
    v = it.get("suggests")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 else None


def price_errors(it: dict, x: dict, start: float, from_market: bool = False) -> list:
    """A push by a price has to make sense against the start (docs/method/EXPLAIN_SPEC.md, "Which way a price may push")."""
    i, lr, price, s = it["id"], float(it["log_lr"]), float(x["detail"]["price"]), _suggested(it, x)
    if lr == 0.0:
        return []
    at = f"part {it['part']} starts at {_pct(start)}"
    if x["relation"] == "needed" and lr < 0 and price >= start:
        return [f"{i}: this has to happen for part {it['part']} to be YES, and at {_pct(price)} it is likelier than the start ({at}), so it cannot push down. It only "
                "limits how high the part can go: set log_lr to 0 or leave the item out"]
    if s is None and from_market:
        return [f"{i}: {at}, and that is a market price, which already knows about the rivals in the same contest. Say in 'suggests' what chance of the part this other "
                "price alone points to, or leave the item out"]
    if s is None:
        return [f"{i}: log_lr {lr:g} is a lot for a price that suggests no number for the part. Say in 'suggests' what chance of part {it['part']} this price alone points "
                f"to ({at}), or stay within {VAGUE_PRICE:g}"] if abs(lr) > VAGUE_PRICE + 1e-9 else []
    gap = logit(s) - logit(start)
    if lr * gap < 0 or abs(gap) < 0.02:
        return [f"{i}: this price suggests {_pct(s)} for the part and {at}, so it cannot push {'down' if lr < 0 else 'up'} (log_lr {lr:g}). A price moves the part from its "
                "start towards what it suggests"]
    if abs(lr) > abs(gap) + PRICE_SLACK:
        return [f"{i}: log_lr {lr:g} goes past what this price suggests ({_pct(s)}; {at}). At most {gap:+.2f}"]
    return []


def _overshoot(items: list, known: dict, pack: dict) -> list:
    """Several prices that point the same way take a part to the furthest of them together, not further."""
    out = []
    for p in pack["parts"]:
        for sign in (1.0, -1.0):
            got = [(float(it["log_lr"]), logit(s) - logit(p["start"]["p"])) for it in items if isinstance(it, dict) and it.get("use") and it.get("part") == p["id"]
                   and known.get(it.get("id"), {}).get("kind") == "market_context" and _is_num(it.get("log_lr")) and it["log_lr"] * sign > 0
                   and not it.get("same_fact_as") and (s := _suggested(it, known[it["id"]])) is not None]
            if len(got) > 1 and abs(sum(a for a, _ in got)) > max(abs(g) for _, g in got) + PRICE_SLACK:
                out.append(f"part {p['id']}: the prices that push {'up' if sign > 0 else 'down'} add up to {sum(a for a, _ in got):+.2f}, further than any of them suggests "
                           f"({max((g for _, g in got), key=abs):+.2f}). They tell much the same; share the push between them")
    return out


CONFLICT = "Not counted: the AI model's own answers about this do not fit together, so we cannot tell which way it should move the forecast."
BY_PROGRAM = "The program worked out this push from the other prices of the same event."


def _conflict(it: dict, x: Optional[dict], pack: dict) -> Optional[str]:
    """``agree.item_conflict`` with the size that will count: the program's own if the judge took it."""
    q = next((p["question"] for p in pack["parts"] if p["id"] == it.get("part")), pack["question"]["text"])
    if x is not None and x["kind"] == "market_implied" and it.get("accept_default") is not False:
        return item_conflict({k: v for k, v in it.items() if k != "towards"}, float(x["default_log_lr"]), q)
    return item_conflict(it, float(it.get("log_lr") or 0.0), q)


def validate_parts(j, pack: dict, web: bool, strict: bool = True) -> list:
    """Problems with a judgement (empty = fine). ``strict`` False (after the one repair): labels that are too long are cut instead."""
    if not isinstance(j, dict):
        return ["the reply is not one JSON object"]
    errs, ids = [], {p["id"] for p in pack["parts"]}
    single = len(ids) == 1
    known = {x["id"]: x for x in pack["market"]["items"] + pack["news"]["items"]}
    q = pack["question"]
    base = [q["text"], q["resolution_criteria"], *q["edge_cases"], pack.get("note") or "", *[p["question"] for p in pack["parts"]]]
    items, webs = j.get("items"), j.get("web_items") or []
    if not isinstance(items, list) or not isinstance(webs, list):
        return ["'items' and 'web_items' must be lists"]
    if webs and not web:
        errs.append("web_items are not possible in this run (no web search)")
    if len(webs) > MAX_WEB:
        errs.append(f"at most {MAX_WEB} web_items")
    seen, claims, refs = set(), [], set(known) | {f"w{k}" for k in range(1, len(webs) + 1)}

    def sentences(who: str, it: dict, claim: str) -> None:
        nums, counts = _place(pack, it.get("part"))
        for f in ("name", "learned", "why"):
            s = str(it.get(f) or "").strip()
            if not s:
                errs.append(f"{who}: '{f}' is empty")
            elif left_over(s):
                errs.append(f"{who}: '{f}' still holds text of the template: fill it in")
            elif len(s) > MAX_SENTENCE:
                errs.append(f"{who}: '{f}' is too long (one sentence)")
            errs.extend(number_errors(f"{who}, {f}", s, [claim, *base], nums, counts) + timing_errors(f"{who}, {f}", s) + (voice_errors(f"{who}, {f}", s) if strict else []))
        if len(str(it.get("name") or "").split()) > 7:
            if strict:
                errs.append(f"{who}: 'name' has more than 7 words: {it.get('name')!r}")
            else:
                it["name"] = " ".join(str(it["name"]).split()[:7])

    def common(who: str, it: dict, part: Optional[str]) -> None:
        if single:
            it["part"] = next(iter(ids))
        elif part is not None:
            it["part"] = part
        elif it.get("part") not in ids:
            errs.append(f"{who}: 'part' must be one of {', '.join(sorted(ids))}")
        if not _is_num(it.get("log_lr")):
            errs.append(f"{who}: 'log_lr' must be a number between -{MAX_LR:g} and {MAX_LR:g}")
        elif strict and (c := _conflict(it, known.get(who), pack)):  # after the one repair such an item stays in the record and does not count (``_evidence``)
            errs.append(f"{who}: {c}. Decide again which way it goes, then correct what is wrong: the sentence, 'towards' or the sign of log_lr")
        ref = str(it.get("same_fact_as") or "")
        if ref and (ref not in refs or ref == who):
            it["same_fact_as"] = ""

    for it in items:
        if not isinstance(it, dict) or it.get("id") not in known:
            errs.append(f"unknown item id {it.get('id') if isinstance(it, dict) else it!r} (use the ids of the evidence list)")
            continue
        i = it["id"]
        if i in seen:
            errs.append(f"item {i} is listed twice")
        seen.add(i)
        if not it.get("use"):
            it["use"] = False
            if number_errors(i, it.get("why"), [known[i]["claim"], *base]):
                it["why"] = ""
            continue
        if known[i]["kind"] != "market_context":
            it["suggests"] = None  # only a price suggests a chance
        common(i, it, known[i].get("part"))
        sentences(i, it, known[i]["claim"])
        claims.append(known[i]["claim"])
        if known[i]["kind"] == "market_context" and _is_num(it.get("log_lr")) and it.get("part") in ids:
            st = next(p["start"] for p in pack["parts"] if p["id"] == it["part"])
            errs.extend(price_errors(it, known[i], st["p"], st["kind"] == "market"))
    for k, w in enumerate(webs[:MAX_WEB], 1):
        who = f"w{k}"
        if not isinstance(w, dict):
            errs.append(f"{who} must be an object")
            continue
        if not re.match(r"^https?://", str(w.get("source_url") or "")):
            errs.append(f"{who}: source_url must be an http(s) URL")
        if not str(w.get("claim") or "").strip():
            errs.append(f"{who}: claim is empty")
        common(who, w, None)
        sentences(who, w, str(w.get("claim") or ""))
        claims.append(str(w.get("claim") or ""))
    errs.extend(_overshoot(items, known, pack))
    because = str(j.get("because") or "").strip()
    if not because or left_over(because):
        errs.append("'because' is empty")
    news_claims = [known[i]["claim"] for i in seen if i.startswith("n")] + claims[-len(webs):] if webs else [known[i]["claim"] for i in seen if i.startswith("n")]
    errs.extend(number_errors("because", because, [*base, *news_claims]) + timing_errors("because", because) + (voice_errors("because", because) if strict else []))
    wc = j.get("would_change")
    if not isinstance(wc, list) or not 2 <= len([x for x in wc if isinstance(x, dict)]) <= 4:
        errs.append("'would_change' needs 2 to 4 events")
        wc = []
    nums, counts = _place(pack, None)
    for x in wc:
        if not isinstance(x, dict):
            continue
        if x.get("direction") not in ("up", "down") or not str(x.get("event") or "").strip() or left_over(x.get("event")) or left_over(x.get("why")):
            errs.append("would_change: each entry needs an event and a direction (up or down)")
        if strict and (TWO_WAYS.search(str(x.get("event") or "")) or OTHER_WAY.search(str(x.get("why") or ""))):
            errs.append(f"would_change: \"{x.get('event')}\" could go either way, but the entry has one direction. Name the outcome that pushes it {x.get('direction')}")
        for f in ("event", "why"):
            errs.extend(number_errors(f"would_change, {f}", str(x.get(f) or ""), [*base, *claims], nums, counts))
    un = j.get("unknowns") or []
    if not isinstance(un, list) or len(un) > 4:
        errs.append("'unknowns' is a list of at most 4 short sentences")
        un = []
    un[:] = [s for s in un if not left_over(s)]
    for s in un:
        errs.extend(number_errors("unknowns", str(s), [*base, *claims], nums, counts) + timing_errors("unknowns", str(s)) + (voice_errors("unknowns", str(s)) if strict else []))
    return errs


# ------------------------------------------------------------------ the sums and the record
def _as_retrieved(url: str, retrieved: Sequence[dict]) -> str:
    """The address as this run's search gave it, when the model left out its tracking suffix ("?nk=...")."""
    seen = {normalise_url(r["url"]): r["url"] for r in retrieved if r.get("url")}
    if normalise_url(url) in seen or len(url) < 40:
        return url
    bare = lambda u: normalise_url(u).split("?")[0]  # noqa: E731
    same = [u for u in seen.values() if bare(u) == bare(url)]
    return same[0] if same else url


def _evidence(pack: dict, j: dict, retrieved: list, flags: list) -> list:
    as_of, price_at = pack["as_of"], {p["id"]: p.get("price_alive_at") for p in pack["parts"]}
    by = {it["id"]: it for it in j.get("items") or [] if isinstance(it, dict) and it.get("id")}
    seen = {normalise_url(r["url"]) for r in retrieved if r.get("url")}
    first, ev, parts = pack["parts"][0]["id"], [], {p["id"]: p for p in pack["parts"]}

    def add(i, x, it, *, kind, claim, url, pub, label, lr, why_off=None, factor=1.0, notes=()):
        use = bool(it.get("use", True)) and lr != 0.0 and why_off is None
        val = lr * factor
        ev.append({"id": i, "claim": claim, "source_url": url, "published_at": pub, "retrieved_at": as_of, "direction": _direction(val),
                   "log_lr": val, "reason": str(it.get("why") or "")[:500], "enabled": use, "part": it.get("part") or x.get("part") or first,
                   "kind": kind, "name": str(it.get("name") or "")[:90], "learned": str(it.get("learned") or "")[:400],
                   "why": str(it.get("why") or "")[:400], "note": " ".join([*notes, *([why_off] if why_off else [])]) or None,
                   "log_lr_model": lr if val != lr else None, "source_label": label})
        if why_off or factor != 1.0:
            flags.append(f"{i}: {ev[-1]['note']}")

    for x in pack["market"]["items"]:
        it = by.get(x["id"])
        if it is None:
            add(x["id"], x, {"use": False}, kind="market", claim=x["claim"], url=x["source_url"], pub=as_of, label=x["source_label"], lr=0.0)
            continue
        implied = x["kind"] == "market_implied"
        default = implied and it.get("accept_default") is not False
        lr = float(x["default_log_lr"]) if default else float(it.get("log_lr") or 0.0)
        odd = bool(it.get("use")) and _conflict(it, x, pack) is not None
        if odd and default:  # the program's number stands, the sentence goes
            it, odd = {**it, "why": BY_PROGRAM}, False
        empty = x["kind"] == "market_context" and x["detail"].get("money") is False
        share = _share(it, x, parts[it.get("part") or x["part"]]) if x["kind"] == "market_context" and it.get("use") else 1.0
        add(x["id"], x, it, kind="market", claim=x["claim"], url=x["source_url"], pub=as_of, label=x["source_label"], lr=lr, factor=share, notes=[SHARED] if share < 1.0 else (),
            why_off=None if not it.get("use") else CONFLICT if odd else "Already counted under another item." if it.get("same_fact_as") else
            "Not counted: nobody has money in this market, so its price is not an opinion of anyone." if empty else None)
        ev[-1]["reason"] = ("default: " if default else "override: " if implied else "") + ev[-1]["reason"]
    for k, x in enumerate(pack["market"]["not_used"], 1):
        add(f"x{k}", x, {"use": False, "name": "Another outcome of a market already used", "learned": x["name"], "why": x["why"]}, kind="market",
            claim=x["name"], url=x["source_url"], pub=as_of, label="Kalshi", lr=0.0)
    news = [(x["id"], x, by.get(x["id"]), x["claim"], x["source_url"], x["published_at"], True) for x in pack["news"]["items"]]
    news += [(f"w{k}", {}, w, str(w.get("claim") or "")[:300], _as_retrieved(str(w.get("source_url") or ""), retrieved), str(w.get("published_at") or ""), False)
             for k, w in enumerate(j.get("web_items") or [], 1) if isinstance(w, dict)]
    for i, x, it, claim, url, pub, ours in news:
        if it is None:  # a headline the model did not think worth a word stays in the pack only
            continue
        off, factor, notes = None, 1.0, []
        if not ours:
            if normalise_url(url) not in seen:
                off = "Not counted: this page was not in the search results of this run."
            elif denied_by(url, "hidden_price"):
                off = "Not counted: a prediction, betting or forecasting site."
            if off:
                flags.append(f"{i} left out: {off} {url[:120]}")
                continue
            try:
                if parse_when(pub) > parse_utc(as_of):  # nothing from after the snapshot is in the record
                    flags.append(f"{i} left out: published after the prices were taken ({pub}): {url[:120]}")
                    continue
            except (ValueError, TypeError):
                flags.append(f"{i} left out: the page has no clear date, so it may be from after the prices: {url[:120]}")
                continue
        part = it.get("part") or first
        if off is None and it.get("use", True):
            if _conflict(it, None, pack):
                off = CONFLICT
            elif it.get("same_fact_as"):
                off = "Not counted again: another item reports the same fact."
            elif any(same_story(claim, e["claim"]) for e in ev if e["enabled"] and e["kind"] == "news"):
                off = "Not counted again: another report tells the same story."
            elif in_price(pub, price_at.get(part)):
                off = "Not counted again: this was public before people last traded in the market we start from, so its price can already hold it."
            elif it.get("already_in_price"):
                off = "Not counted again: the market prices already contain it."
        if is_aggregator(url):
            factor *= WEAK_FACTOR
            notes.append("Counts half: this site rewrites or collects other outlets' reports.")
        elif it.get("own_reporting") is False:
            factor *= WEAK_FACTOR
            notes.append("Counts half: this page retells another outlet's report.")
        if it.get("headline_matches_text") is False:
            factor *= WEAK_FACTOR
            notes.append("Counts half: the headline does not match the text.")
        add(i, x, it, kind="news", claim=claim, url=url if url.startswith("http") else "https://invalid.example/", pub=pub, label=source_name(url),
            lr=float(it.get("log_lr") or 0.0), why_off=off, factor=factor, notes=notes)
    return ev


def _bounds(q: float, ps: dict, pack: dict, ev: list) -> tuple[list, dict]:
    """Every limit against its part or the answer. A chain's part limit holds for the whole answer as well."""
    out, bad, why = [], [], []
    for b in pack["market"]["bounds"]:
        x = q if b["part"] is None else ps[b["part"]]
        ok = b["lo"] - BOUND_TOL <= x <= b["hi"] + BOUND_TOL
        out.append({"item": b["item"], "part": b["part"], "lo": b["lo"], "hi": b["hi"], "q": x, "ok": ok})
        if ok:
            continue
        sign = 1.0 if x > b["hi"] else -1.0
        said = [e["id"] for e in ev if e["enabled"] and e["log_lr"] * sign > 0 and not e["reason"].startswith("default:")
                and (b["part"] is None or e["part"] == b["part"]) and BOUND_REASON.search(e["reason"])]
        where = "the answer" if b["part"] is None else f"part {b['part']}"
        (why if said else bad).append(f"{where} would be {_pct(x)}, but {b['why']} allows {_pct(b['lo'])} to {_pct(b['hi'])} ({b['item']})"
                                      + (f"; explained by {', '.join(said)}" if said else "; no item gives a reason"))
    return out, {"ok": not bad, "detail": "; ".join(bad + why) or f"inside {len(out)} limits"}


def _code_push_only(ev: list) -> bool:
    """The large-update rule's one exception, per part: code sized the push, and the model added at most 1 (D-92.5)."""
    s = sum(e["log_lr"] for e in ev)
    sign = 1.0 if s > 0 else -1.0
    code = sign * sum(e["log_lr"] for e in ev if e["reason"].startswith("default:"))
    return code > 0 and abs(s) - code <= 1.0 + ARITH_TOL


def _steps_of(it: dict) -> str:
    """The prices of the other steps of a ladder. When they all lie on one side, code can work out no number, and the judge has to see how fast they change."""
    if it.get("implied_p") is not None:
        return ""
    r = sorted((x for x in it.get("rungs") or [] if x.get("price") is not None and _strike_value(x.get("strike")) is not None), key=lambda x: _strike_value(x["strike"]))  # a strike can be a date
    return " Prices of the other steps: " + ", ".join(f"{x['strike']} at {_pct(x['price'])}" for x in r) + "." if r else ""


def implied_defaults(pack: dict) -> None:
    """The sizes that code works out from the question's own event follow the start, which a count may have replaced."""
    imp = [x for x in pack["market"]["items"] if x["kind"] == "market_implied"]
    for x, d in zip(imp, default_log_lrs([x["detail"] for x in imp], pack["parts"][0]["start"]["p"])):
        x["default_log_lr"] = d


def finish_parts(pack: dict, judgement: dict, *, runner_id: str, model: str, model_tool_log: Optional[list] = None,
                 model_retrieved: Optional[list] = None, transcript_path: Optional[str] = None, started_at: Optional[str] = None,
                 extra_notes: str = "", seen: Optional[dict] = None) -> dict:
    """``seen``: what ``odds_seen.scan`` found in this run's web searches (None: the run had no web search). -> {"record", "l1", "harness", "valid", "failed", "q", "bounds", "flags"}, the same shape as ``assemble.finish``."""
    retrieved, flags = list(model_retrieved or []), []
    pack = json.loads(json.dumps(pack))
    implied_defaults(pack)
    ev = _evidence(pack, judgement, retrieved, flags)
    formula = "sum_exclusive" if pack["structure"] == "routes" else "product"
    lrs = lambda i: [e["log_lr"] for e in ev if e["enabled"] and e["part"] == i]  # noqa: E731
    try:
        ar = parts_arithmetic(formula, [{"id": p["id"], "start": p["start"]["p"], "log_lrs": lrs(p["id"])} for p in pack["parts"]])
    except MethodArithmeticError as e:
        return {"record": None, "l1": {"checks": {}, "warnings": [], "pass_raw_l1": False}, "flags": flags, "bounds": [], "valid": False, "q": None,
                "harness": {"parts_sum": {"ok": False, "detail": f"the routes add up to more than 100% ({e}): lower the upward items"}},
                "failed": ["parts_sum"], "pack": pack}
    ps = {k: v["p"] for k, v in ar["parts"].items()}
    br = pack["base_rate"]
    blk = {**br["base_rate"], "n": br["n"], "p0": br["p0"],
           "tool": {"n": br["n"], "k": br["n_yes"], "rate": br["p0"], "query": br["query"], "query_hash": br["query_hash"],
                    "rate_event_weighted": br.get("p0_event_weighted"), "ci95": br.get("ci95"), "ci95_event_weighted": br.get("ci95_event_weighted"),
                    "n_model": None, "filled_by": "runner"}}
    ch = pack["choice"]
    calls = [{"tool": SETUP_TOOL, "input": {"harness": HARNESS_VERSION_PARTS, "prompt": PROMPT_VERSION_PARTS, "snapshot": pack["snapshot_id"],
                                             "news": pack["news"]["source"], "market_inputs": len(pack["market"]["items"])}},
             {"tool": "market-choice", "input": {"sha256": ch["sha256"], "order": ch["order"], "offered": len(ch["offered_markets"]),
                                                 "chosen": len(ch["choice"]["markets"]), "prices_read_at": ch["prices_read_at"]}, "at": ch["chosen_at"]}]
    calls += [{"tool": "base-rate", "input": o["query"], "at": pack["as_of"], "filled_by": "runner"} for o in pack["base_rate_outputs"]]
    calls += [{"tool": c["tool"], "input": c["input"], "at": c.get("at")} for c in pack["news"]["calls"]]
    calls += [{"tool": t.get("tool") or t.get("name") or "?", "input": t.get("input"), "at": t.get("at")} for t in model_tool_log or []]
    notes = [f"{HARNESS_VERSION_PARTS} / {PROMPT_VERSION_PARTS}; snapshot {pack['snapshot_id']}; judgement by {model}."]
    if flags:
        notes.append("Flags: " + "; ".join(flags))
    if extra_notes:
        notes.append(extra_notes)
    if seen and seen["hits"]:
        notes.append(f"A web search of this run showed betting odds or a published chance on the question: \"{seen['hits'][0]['quote']}\".")
    subs = [{"id": p["id"], "name": p["name"], "text": p["question"], "given": p["given"], "p": ps[p["id"]], "reason": p["start"]["sentence"],
             "start": {k: v for k, v in p["start"].items()}} for p in pack["parts"]]
    changes = [{k: str(x.get(k) or "") for k in ("event", "when", "direction", "why")} for x in judgement.get("would_change") or []
               if isinstance(x, dict) and x.get("event") and x.get("direction") in ("up", "down")]
    rec = {"record_id": pack["record_id"], "mode": pack["mode"], "as_of": pack["as_of"], "question": dict(pack["question"]), "base_rate": blk,
           "decomposition": {"sub_questions": subs, "formula": formula, "expression": None, "combined_p": ar["combined_p"], "note": pack.get("note") or None},
           "evidence": ev, "updates": {"prior_source": "parts", **{k: ar[k] for k in ("prior", "logit_prior", "sum_log_lr", "logit_q_raw", "q_raw")}},
           "calibration": {"method": "identity", "params": {}, "q": ar["q"]}, "q": ar["q"], "coherence": [],
           "log": {"runner_id": runner_id, "model": model, "method_version": METHOD_VERSION_PARTS, "tool_calls": calls,
                   "retrieval_log": list(pack["retrieval_log"]) + [{**r, "how": r.get("how") or "model"} for r in retrieved],
                   "market_price_seen": pack["_target"]["price"] if pack.get("use_target_price") and pack.get("_target") else None,
                   "anchor_price": None, "anchor_as_of": None, "transcript_path": transcript_path, "started_at": started_at, "finished_at": _utc_now()},
           "chain": {"prev_hash": None, "hash": None}, "change_log": [], "notes": " ".join(notes),
           "story": {"because": str(judgement.get("because") or ""), "would_change": changes[:4],
                     "unknowns": [str(s) for s in judgement.get("unknowns") or []][:4]}}
    rep = check_records([rec], outputs={rec["record_id"]: [BR_TAG + json.dumps(o, ensure_ascii=False) for o in pack["base_rate_outputs"]]})["records"][0]
    checks, warn = dict(rep["checks"]), list(rep.get("warnings") or [])
    lu = checks.get("large_update_sources")
    if lu and not lu["ok"]:
        from ..l1 import _large_update
        from ..schema import PartEvidence
        on = {p["id"]: [e for e in ev if e["enabled"] and e["part"] == p["id"]] for p in pack["parts"]}
        if all(_large_update([PartEvidence.model_validate(e) for e in v])["ok"] or _code_push_only(v) for v in on.values()):
            checks["large_update_sources"] = {"ok": True, "detail": "harness rule: " + str(lu["detail"])}
            warn.append(["market_large_update", "a large move that code worked out from market prices (D-92.5)"])
    bounds, verdict = _bounds(ar["q"], ps, pack, ev)
    hc = {"market_bounds": verdict, **_code_filled(rec, pack, seen)}
    failed = [k for k, v in checks.items() if not v.get("ok")] + [k for k, v in hc.items() if not v["ok"] and v.get("fatal", True)]
    return {"record": rec, "l1": {"checks": checks, "warnings": warn, "pass_raw_l1": rep["pass"]}, "harness": hc, "flags": flags, "bounds": bounds,
            "valid": not failed, "failed": failed, "q": rec["q"], "pack": pack}


def hidden_check(pack: dict, leak: list, seen: Optional[dict]) -> dict:
    """The check ``answer_hidden``. Odds that a web search showed do not make the record invalid (the run was asked again already), but the check is not
    "ok" then, and the page says so. What nobody could check is not called checked."""
    kept = f"{len(pack['denied']['tickers'])} market(s) that ask the question were kept from the model"
    if leak:
        return {"ok": False, "detail": f"a market that asks the question is named: {leak}"}
    if seen is None:
        return {"ok": True, "detail": kept + "; it had no web search"}
    if seen["hits"]:
        return {"ok": False, "fatal": False, "detail": f"{kept}, but a web search showed it odds or a published chance on the question: \"{seen['hits'][0]['quote']}\""}
    if not seen["scanned"]:
        return {"ok": True, "unchecked": True, "detail": kept + "; what its web searches showed was not logged, so nobody checked them for betting odds"}
    return {"ok": True, "detail": kept + "; its web searches were scanned for betting odds on the question: none found (unusual forms can be missed)"}


def _code_filled(rec: dict, pack: dict, seen: Optional[dict] = None) -> dict:
    """Numbers and texts that code wrote are the pack's, and nothing in the record names a hidden market."""
    bad, items, starts = [], {x["id"]: x for x in pack["market"]["items"]}, {p["id"]: p["start"] for p in pack["parts"]}
    for s in rec["decomposition"]["sub_questions"]:
        if s["start"]["p"] != starts[s["id"]]["p"]:
            bad.append(f"the start of {s['id']} is not the program's")
    for e in rec["evidence"]:
        x = items.get(e["id"])
        if x and (e["claim"] != x["claim"] or e["source_url"] != x["source_url"]):
            bad.append(f"{e['id']}: claim or page differs from the program's")
        if x and e["reason"].startswith("default:") and abs(e["log_lr"] - x["default_log_lr"]) > 1e-12:
            bad.append(f"{e['id']}: not the size the program worked out")
    out = {"code_numbers": {"ok": not bad, "detail": "; ".join(bad) or f"{len(starts)} starts and {len(items)} market items as computed"}}
    if not pack.get("use_target_price"):
        text = json.dumps([rec["evidence"], rec["decomposition"], rec["story"]], ensure_ascii=False)
        leak = [t for t in pack["denied"]["tickers"] if names_ticker(t, text, pack.get("sisters"))]
        out["answer_hidden"] = hidden_check(pack, leak, seen)
    return out
