"""Step B: market inputs. Related live Kalshi markets -> implied numbers, bounds and default log-LRs (code only).

Related markets, found with the existing structure code (no model):

* **siblings**: the other priced members of the target's event (``bank.families.family_of``: ladder_above,
  ladder_below (numeric or date caps), mutually_exclusive, other);
* **series**: priced markets of other events in the same series (same question, another date or level);
* **keyword**: the most similar priced markets anywhere in the snapshot (an IDF-weighted overlap of
  ``bank.twins.tokens``), for free-text questions and as extra context.

The target and its twins (``bank.twins.TwinIndex``: the same question in another event) are DENIED by default: their rows
raise ``LeakError`` (``snapshot.LiveView``) and they never appear in a listing (the M3 denied-mode rule, narrowed to the
target and its twins so that the siblings, the edge, stay in). The twin index is built on the WHOLE snapshot, because its
word weights need every priced market (about 20 s, once per snapshot); an index that cannot be built stops the forecast.

Implied numbers (each one candidate evidence item, kind ``market_implied``):

* ``ladder``: the target's strike between (or beyond) priced rungs. The rungs are made monotone with
  ``forecaster.ladder.isotonic`` and interpolated linearly in log-odds over the strike (dates as ordinal days); the two
  neighbours are a hard bound (P(X >= 4) lies between P(X >= 3) and P(X >= 5)). Beyond the last rung only the bound holds.
* ``partition``: a mutually exclusive set. 1 - sum(other members) is an upper bound, and the point value if the listed
  members are exhaustive (assumed when every member is priced; the weight is halved because Kalshi does not say).

**Hard bounds use quotes, not mids** (harness-v0.3): what the other prices allow without arbitrage is the easier rung's
ASK above and the harder rung's BID below, and 1 - the sum of the other members' BIDS. A missing ask counts as 1, a missing
bid as 0; two neighbours whose quotes contradict each other give no bound. An edge never goes past ``EDGE_FLOOR``.

Context items (kind ``market_context``): every other related market, with its price and liquidity, and no implied number
(default log_lr 0; the model may use one with a reason).

**Default log_lr** (the code-computed move from p0 towards the implied numbers, weighted by liquidity; proposed, SMOKE):
each implied item i has a weight w_i in [0, 0.9] (spread, depth, age: ``liquidity_weight``); the implied log-odds is the
w-weighted mean L of logit(implied_i); the total move is W * (L - logit p0), W = max w_i, split over the items in
proportion to w_i, so item i gets W * (w_i / sum w) * (logit(implied_i) - logit p0). A bound-only item implies the
nearest edge of its bound when p0 lies outside it, else p0 itself (no move). **Bound rule** (added after the first live
demo, before any benchmark run, because a weighted move left q outside the rungs' own 0.915-0.945 range): if p0 plus the
defaults lies outside the intersection of the hard bounds, the defaults are raised just enough to reach its nearest
edge. News items (the model's) can still move q past it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date
from typing import Optional, Sequence

import numpy as np

from ..arithmetic import clip, logit, expit
from ..bank.families import family_of, LADDER_ABOVE, LADDER_BELOW, MUTUALLY_EXCLUSIVE
from ..bank.twins import TwinIndex, tokens
from ...forecaster.ladder import isotonic

__all__ = ["liquidity_weight", "denied_for", "related_markets", "implied_items", "default_log_lrs", "market_inputs",
           "KALSHI_API"]

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
MAX_SIBLINGS = 10
MAX_SERIES = 4
MAX_KEYWORD = 5
MIN_KEYWORD_SIM = 0.25
MAX_WEIGHT = 0.9
PARTITION_DISCOUNT = 0.5
EDGE_FLOOR = 0.005  # a bound never forces q under this (or over 1 - this)


def market_url(ticker: str) -> str:
    return f"{KALSHI_API}/markets/{ticker}"


def liquidity_weight(row: dict, as_of: int) -> float:
    """w in [0, MAX_WEIGHT]: spread (tight = 1, 0.25 wide = 0.1), depth (log10 of OI + 24 h volume over 4), age (a quote
    updated more than 2 days before as_of counts half)."""
    sp = row.get("spread")
    s_spread = 0.4 if sp is None else min(1.0, max(0.1, 1.0 - float(sp) / 0.25))
    depth = float(row.get("open_interest") or 0) + float(row.get("volume_24h") or 0)
    s_depth = min(1.0, math.log10(1.0 + depth) / 4.0)
    upd = row.get("updated_time")
    s_age = 1.0 if not upd or as_of - int(upd) <= 2 * 86400 else 0.5
    return round(min(MAX_WEIGHT, s_spread * s_depth * s_age), 6)


def _summary(row: dict, as_of: int, relation: str) -> dict:
    upd = row.get("updated_time")
    return {"ticker": row["ticker"], "event_ticker": row["event_ticker"], "series_ticker": row.get("series_ticker"),
            "relation": relation, "title": _wording(row), "price": row["price"], "price_source": row.get("price_source"),
            "bid": row.get("bid"), "ask": row.get("ask"), "spread": row.get("spread"),
            "volume_24h": row.get("volume_24h"), "open_interest": row.get("open_interest"), "volume": row.get("volume"),
            "age_hours": None if not upd else round((as_of - int(upd)) / 3600, 1),
            "weight": liquidity_weight(row, as_of), "url": market_url(row["ticker"])}


def _wording(row: dict) -> str:
    title = (row.get("market_title") or row.get("title") or "").strip()
    sub = (row.get("yes_sub_title") or "").strip()
    ev = (row.get("event_title") or "").strip()
    text = title if "?" in title or not ev or ev.lower() in title.lower() else f"{ev}: {title}"
    if sub and sub.lower() not in text.lower() and sub.lower() not in ("yes", "no"):
        text += f" [{sub}]"
    return text


# ------------------------------------------------------------------ denial
def _twin_index(snap) -> TwinIndex:
    """The project's twin rule over every row of the snapshot, built once and kept on the snapshot."""
    ix = getattr(snap, "_twin_index", None)
    if ix is None:
        ix = snap._twin_index = TwinIndex(snap.rows)
    return ix


def denied_for(snap, target_row: Optional[dict]) -> dict:
    """{"tickers": [...], "twins": {ticker: similarity}}: the target and its twins (same question in another event).
    An error in the twin index is not caught: without the denial list there is no forecast."""
    if target_row is None:
        return {"tickers": [], "twins": {}}
    tw = _twin_index(snap).twins(target_row["ticker"])
    return {"tickers": sorted({target_row["ticker"], *tw}), "twins": {t: str(v)[:80] for t, v in tw.items()}}


# ------------------------------------------------------------------ keyword similarity
MAX_POSTING_SHARE = 0.05  # a token in more than 5% of rows is too common to fetch candidates by (it still scores)


def _index(snap) -> dict:
    """Token sets per row, IDF, and an inverted index of the informative tokens (built once, kept on the snapshot)."""
    if getattr(snap, "_word_index", None) is None:
        toks = [frozenset(tokens(_wording(r))) for r in snap.rows]
        df = Counter()
        for t in toks:
            df.update(t)
        n = max(1, len(snap.rows))
        idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
        post: dict = {}
        cap = MAX_POSTING_SHARE * n
        for i, t in enumerate(toks):
            for w in t:
                if df[w] <= cap:
                    post.setdefault(w, []).append(i)
        snap._word_index = {"toks": toks, "idf": idf, "dflt": math.log(n + 1), "post": post,
                            "pos": {r["ticker"]: i for i, r in enumerate(snap.rows)}}
    return snap._word_index


def _idf(snap) -> tuple[dict, float]:
    ix = _index(snap)
    return ix["idf"], ix["dflt"]


def _sim(a: set, b: set, idf: dict, dflt: float) -> float:
    if not a or not b:
        return 0.0
    w = lambda s: sum(idf.get(t, dflt) for t in s)
    return w(a & b) / math.sqrt(w(a) * w(b))


def _keyword_pool(snap, text: str, k: int, exclude=()) -> list:
    ix = _index(snap)
    q = set(tokens(text))
    ex = set(exclude)
    cand = set()
    for w in q:
        cand.update(ix["post"].get(w, ()))
    scored = []
    for i in cand:
        r = snap.rows[i]
        if r["ticker"] in ex:
            continue
        s = _sim(q, ix["toks"][i], ix["idf"], ix["dflt"])
        if s > 0:
            scored.append((s, r["ticker"], r))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [r for _, _, r in scored[:k]]


def _row_tokens(snap, row: dict) -> frozenset:
    ix = _index(snap)
    i = ix["pos"].get(row["ticker"])
    return ix["toks"][i] if i is not None and snap.rows[i] is row else frozenset(tokens(_wording(row)))


def keyword_matches(view, text: str, k: int = MAX_KEYWORD, skip_events=()) -> list:
    """Top-k similar priced markets (one per event), not denied, not in ``skip_events``."""
    idf, dflt = _idf(view.snap)
    q = set(tokens(text))
    out, seen = [], set(skip_events)
    for r in _keyword_pool(view.snap, text, 200, exclude=view.denied):
        if r["event_ticker"] in seen:
            continue
        s = _sim(q, _row_tokens(view.snap, r), idf, dflt)
        if s < MIN_KEYWORD_SIM:
            break
        seen.add(r["event_ticker"])
        out.append((round(s, 4), r))
        if len(out) >= k:
            break
    return out


# ------------------------------------------------------------------ related markets
def related_markets(view, target_row: Optional[dict], text: str) -> list:
    """Summaries of related priced markets (siblings, series, keyword), denied tickers never included."""
    as_of = view.as_of
    out, have = [], set()
    if target_row is not None:
        sibs = [r for r in view.event_rows(target_row["event_ticker"]) if r["ticker"] != target_row["ticker"]]
        if len(sibs) > MAX_SIBLINGS:  # keep the rungs nearest the target's strike (else the most liquid)
            fam = _event_family(view.snap, target_row["event_ticker"]) or {}
            st = fam.get("strikes") or {}
            x0 = _strike_value(st.get(target_row["ticker"]))
            if x0 is not None:
                at = {r["ticker"]: _strike_value(st.get(r["ticker"])) for r in sibs}
                sibs.sort(key=lambda r: (math.inf if at[r["ticker"]] is None else abs(at[r["ticker"]] - x0), r["ticker"]))
                sides = [next((r for r in sibs if at[r["ticker"]] is not None and (at[r["ticker"]] - x0) * s > 0), None)
                         for s in (-1, 1)]  # the nearest rung on each side always stays: together they are the bound
                near = [r for r in sides if r is not None]
                sibs = near + [r for r in sibs if all(r is not n for n in near)]
            else:
                sibs.sort(key=lambda r: (-liquidity_weight(r, as_of), r["ticker"]))
            sibs = sibs[:MAX_SIBLINGS]
        for r in sibs:
            out.append(_summary(r, as_of, "sibling"))
            have.add(r["ticker"])
        idf, dflt = _idf(view.snap)
        tt = _row_tokens(view.snap, target_row)
        series = [r for r in view.series_rows(target_row.get("series_ticker") or "")
                  if r["event_ticker"] != target_row["event_ticker"] and r["ticker"] not in have]
        series.sort(key=lambda r: (-_sim(tt, _row_tokens(view.snap, r), idf, dflt), r["ticker"]))
        for r in series[:MAX_SERIES]:
            out.append(_summary(r, as_of, "series"))
            have.add(r["ticker"])
    skip = {target_row["event_ticker"]} if target_row is not None else set()
    skip |= {view.snap.by_ticker[t]["event_ticker"] for t in have if t in view.snap.by_ticker}
    for s, r in keyword_matches(view, text, skip_events=skip):
        if r["ticker"] not in have:
            d = _summary(r, as_of, "keyword")
            d["similarity"] = s
            out.append(d)
            have.add(r["ticker"])
    return out


# ------------------------------------------------------------------ implied numbers
def _strike_value(v) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return float(date.fromisoformat(s).toordinal())
    try:
        return float(s)
    except ValueError:
        return None


def _event_family(snap, event_ticker: str) -> Optional[dict]:
    e = snap.events.get(event_ticker)
    return None if e is None else family_of({**e, "event_ticker": event_ticker})


def _quote_edges(row: dict) -> tuple[float, float]:
    """(bid, ask) as bounds: a missing bid promises nothing (0), a missing ask allows everything (1)."""
    return float(row.get("bid") or 0.0), float(row.get("ask") or 1.0)


def _floored(lo: float, hi: float) -> tuple[float, float]:
    return min(lo, 1.0 - EDGE_FLOOR), max(hi, EDGE_FLOOR)


def implied_items(view, target_row: Optional[dict], related: list) -> list:
    """Implied-number items for the target from its own event's family (ladder or partition)."""
    if target_row is None:
        return []
    fam = _event_family(view.snap, target_row["event_ticker"])
    if fam is None:
        return []
    priced = {m["ticker"]: m for m in related if m["relation"] == "sibling"}
    items = []
    tgt = target_row["ticker"]
    if fam["relation"] in (LADDER_ABOVE, LADDER_BELOW) and fam["strikes"] and tgt in fam["strikes"]:
        x0 = _strike_value(fam["strikes"][tgt])
        pts = sorted((_strike_value(fam["strikes"][t]), t) for t in fam["members"] if t in priced and t != tgt
                     and _strike_value(fam["strikes"].get(t)) is not None)
        if x0 is not None and pts:
            xs = np.array([p[0] for p in pts])
            ps = np.array([priced[p[1]]["price"] for p in pts])
            ws = np.array([max(1e-3, priced[p[1]]["weight"]) for p in pts])
            fit = isotonic(ps, ws, increasing=(fam["relation"] == LADDER_BELOW))
            below = [i for i in range(len(xs)) if xs[i] < x0]
            above = [i for i in range(len(xs)) if xs[i] > x0]
            lo_i, hi_i = (below[-1] if below else None), (above[0] if above else None)
            src = [pts[i][1] for i in (lo_i, hi_i) if i is not None]
            if lo_i is None and hi_i is None:  # every priced rung has the target's own strike: no ladder evidence
                return items
            if lo_i is not None and hi_i is not None:
                a, b = logit(clip(float(fit[lo_i]))), logit(clip(float(fit[hi_i])))
                t = (x0 - xs[lo_i]) / (xs[hi_i] - xs[lo_i])
                point = clip(expit(a + t * (b - a)))
                how = "interpolated between the two neighbouring rungs"
            else:
                point = None
                how = "beyond the last priced rung: a one-sided bound only"
            # ladder_above: P falls as the strike rises, so the rung below is the easier one (its ask is the upper bound)
            easier, harder = (lo_i, hi_i) if fam["relation"] == LADDER_ABOVE else (hi_i, lo_i)
            hi = 1.0 if easier is None else _quote_edges(priced[pts[easier][1]])[1]
            lo = 0.0 if harder is None else _quote_edges(priced[pts[harder][1]])[0]
            if lo > hi:
                lo, hi = 0.0, 1.0
                how += "; the neighbours' quotes contradict each other, so there is no bound"
            bound = _floored(lo, hi)
            w = float(np.mean([priced[s]["weight"] for s in src]))
            items.append({"kind": "ladder", "implied_p": None if point is None else round(point, 6),
                          "bound": [round(bound[0], 6), round(bound[1], 6)], "weight": round(w, 6),
                          "sources": src, "how": how, "relation": fam["relation"],
                          "target_strike": fam["strikes"][tgt],
                          "rungs": [{"ticker": t, "strike": fam["strikes"][t], "price": priced[t]["price"],
                                     "monotone_fit": round(float(f), 6)} for (_, t), f in zip(pts, fit)]})
    elif fam["relation"] == MUTUALLY_EXCLUSIVE:
        others = [t for t in fam["members"] if t != tgt]
        have = [t for t in others if t in priced]
        if have:
            s = sum(priced[t]["price"] for t in have)
            exhaustive = len(have) == len(others)
            bids = sum(_quote_edges(priced[t])[0] for t in have)
            upper = _floored(0.0, min(1.0, 1.0 - bids))[1]
            point = clip(min(1.0 - EDGE_FLOOR, max(EDGE_FLOOR, 1.0 - s))) if exhaustive else None
            w = PARTITION_DISCOUNT * float(np.mean([priced[t]["weight"] for t in have]))
            items.append({"kind": "partition", "implied_p": None if point is None else round(point, 6),
                          "bound": [0.0, round(upper, 6)], "weight": round(w, 6), "sources": have,
                          "how": ("1 - sum of the other members (all priced: assumed exhaustive)" if exhaustive else
                                  "1 - sum of the priced other members' bids: an upper bound (not every member is priced)"),
                          "relation": fam["relation"], "sum_others": round(s, 6), "sum_bids": round(bids, 6),
                          "n_members": len(fam["members"])})
    return items


def _target_of(item: dict, p0: float) -> float:
    if item.get("implied_p") is not None:
        return float(item["implied_p"])
    lo, hi = item["bound"]
    return min(max(p0, lo), hi)


def default_log_lrs(items: list, p0: float) -> list:
    """The code default for each implied item (module docstring), then the bound rule: if p0 plus the defaults lies
    outside the intersection of the items' hard bounds (ladder neighbours, a one-sided rung bound, a partition's upper
    bound: what the other prices allow without arbitrage), the defaults are raised just enough to reach the nearest edge,
    the extra going to the item with the narrowest bound."""
    if not items:
        return []
    lp0 = logit(clip(p0))
    ws = [max(0.0, float(it["weight"])) for it in items]
    tot, big = sum(ws), max(ws)
    out = [0.0 for _ in items] if tot <= 0 else \
        [big * (w / tot) * (logit(clip(_target_of(it, p0))) - lp0) for it, w in zip(items, ws)]
    bounds = [it["bound"] for it in items if it.get("bound")]
    if bounds:
        lo, hi = _floored(max(b[0] for b in bounds), min(b[1] for b in bounds))
        if lo <= hi:
            cur = lp0 + sum(out)
            extra = 0.0
            if lo > 0 and cur < logit(clip(lo)):
                extra = logit(clip(lo)) - cur
            elif hi < 1 and cur > logit(clip(hi)):
                extra = logit(clip(hi)) - cur
            if extra:
                k = min((i for i, it in enumerate(items) if it.get("bound")),
                        key=lambda i: (items[i]["bound"][1] - items[i]["bound"][0], i))
                out[k] += extra
    return [round(x, 6) for x in out]


def _claim(item: dict) -> str:
    srcs = ", ".join(item["sources"])
    if item["kind"] == "ladder":
        rng = f"bounds {item['bound'][0]:.3f}-{item['bound'][1]:.3f}"
        if item["implied_p"] is not None:
            return (f"Ladder ({item['relation']}) rungs {srcs} imply P = {item['implied_p']:.3f} at this market's strike "
                    f"{item['target_strike']} ({item['how']}; {rng}).")
        return f"Ladder ({item['relation']}) rung {srcs}: {item['how']} ({rng}) at strike {item['target_strike']}."
    if item["implied_p"] is not None:
        return (f"Mutually exclusive set: the other {len(item['sources'])} outcomes sum to {item['sum_others']:.3f}, so "
                f"P = {item['implied_p']:.3f} if the listed outcomes are exhaustive (upper bound from their bids "
                f"{item['bound'][1]:.3f}).")
    return (f"Mutually exclusive set: the bids of the priced other outcomes sum to {item['sum_bids']:.3f}: upper bound "
            f"{item['bound'][1]:.3f}.")


def market_inputs(view, target_row: Optional[dict], text: str, p0: float) -> dict:
    """{"related": [...], "items": [evidence candidates], "bounds": [...]} for the pack."""
    rel = related_markets(view, target_row, text)
    imp = implied_items(view, target_row, rel)
    defaults = default_log_lrs(imp, p0)
    items = []
    for i, (it, d) in enumerate(zip(imp, defaults), 1):
        items.append({"id": f"m{i}", "kind": "market_implied", "subkind": it["kind"], "claim": _claim(it),
                      "implied_p": it["implied_p"], "bound": it["bound"], "weight": it["weight"],
                      "default_log_lr": d, "sources": it["sources"], "detail": it,
                      "source_url": market_url(it["sources"][0])})
    used = {s for it in imp for s in it["sources"]}
    k = len(items)
    for m in rel:
        if m["ticker"] in used:
            continue
        k += 1
        liq = (f"24h volume {m['volume_24h']:.0f}, open interest {m['open_interest']:.0f}, "
               f"spread {'n/a' if m['spread'] is None else format(m['spread'], '.2f')}")
        items.append({"id": f"m{k}", "kind": "market_context", "subkind": m["relation"],
                      "claim": f"Related market ({m['relation']}): \"{m['title']}\" trades at {m['price']:.3f} ({liq}).",
                      "implied_p": None, "bound": None, "weight": m["weight"], "default_log_lr": 0.0,
                      "sources": [m["ticker"]], "detail": m, "source_url": m["url"]})
    bounds = [{"item": x["id"], "lo": x["bound"][0], "hi": x["bound"][1]} for x in items if x["bound"] is not None]
    return {"related": rel, "items": items, "bounds": bounds}
