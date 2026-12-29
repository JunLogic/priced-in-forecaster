"""``coherence-scan`` (WS-4c): label-free coherence violations across the Kalshi families in one live snapshot.

For every event the families code recognises (``bank.families.family_of``):

* **ladder_above** (P(X > k)): prices must not rise as the strike k rises;
* **ladder_below** (P(X < k), and "by date d" ladders): prices must not fall as k rises;
* **mutually_exclusive**: the members' prices must not sum above 1 (when every member is priced and the set is
  exhaustive they should sum to about 1; a sum well under 1 is reported apart, since the set may not be exhaustive).

By default (``--basis quotes``) a violation needs the QUOTES to cross by more than ``--min-gap`` (default 0.02, i.e.
2c): a ladder pair where the bid of the rung that should be lower exceeds the ask of the rung that should be higher, or
a partition whose bids sum above 1 + gap (asks below 1 - gap for the "under 1" reading). ``--basis mid`` uses mid
prices instead, which flags many wide-spread, illiquid families. Each item gives both gaps. These are CANDIDATES,
not arbitrage claims: quotes can be stale or one-sided, fees and spreads are not netted, and wording can differ inside
an event. Reads a snapshot only (no outcomes, nothing sealed).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from typing import Optional, Sequence

from ..bank.families import LADDER_ABOVE, LADDER_BELOW, MUTUALLY_EXCLUSIVE
from .market import _event_family, _strike_value

__all__ = ["scan", "main"]

MIN_GAP = 0.02


def _num(x) -> Optional[float]:
    return float(x) if isinstance(x, (int, float)) else None


def _quote(r: dict) -> dict:
    return {"ticker": r["ticker"], "price": _num(r.get("price")), "bid": _num(r.get("bid")), "ask": _num(r.get("ask")),
            "volume_24h": r.get("volume_24h"), "updated_time": r.get("updated_time")}


def _ladder(fam: dict, rows: dict, min_gap: float, basis: str = "quotes") -> Optional[dict]:
    """The worst ordered pair (and the number of violating pairs) in one ladder, or None."""
    pts = sorted((_strike_value(fam["strikes"].get(t)), t) for t in fam["members"]
                 if t in rows and _strike_value(fam["strikes"].get(t)) is not None)
    falls = fam["relation"] == LADDER_ABOVE  # P(X > k) falls as k rises
    worst, n = None, 0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if pts[i][0] == pts[j][0]:
                continue
            lo, hi = rows[pts[i][1]], rows[pts[j][1]]
            # must hold: falls -> p(lo) >= p(hi); rises -> p(lo) <= p(hi)
            should_high, should_low = (lo, hi) if falls else (hi, lo)
            mgap = should_low["price"] - should_high["price"]
            qgap = (should_low["bid"] - should_high["ask"]) if (should_low["bid"] is not None and
                                                                should_high["ask"] is not None) else None
            gap = mgap if basis == "mid" else qgap
            if gap is not None and gap > min_gap:
                n += 1
                if worst is None or gap > worst["gap"]:
                    worst = {"gap": round(gap, 4), "mid_gap": round(mgap, 4),
                             "quote_gap": None if qgap is None else round(qgap, 4),
                             "rule": (f"P(> {pts[i][0]:g}) >= P(> {pts[j][0]:g})" if falls else
                                      f"P(< {pts[j][0]:g}) >= P(< {pts[i][0]:g})"),
                             "should_be_higher": _quote(should_high), "should_be_lower": _quote(should_low)}
    if worst is None:
        return None
    return {**worst, "violating_pairs": n, "rungs_priced": len(pts)}


def _partition(fam: dict, rows: dict, min_gap: float, basis: str = "quotes") -> Optional[dict]:
    have = [rows[t] for t in fam["members"] if t in rows]
    if len(have) < 2:
        return None
    s = sum(r["price"] for r in have)
    bids = [r["bid"] for r in have if r["bid"] is not None]
    asks = [r["ask"] for r in have if r["ask"] is not None]
    sbid = sum(bids) if len(bids) == len(have) else None
    sask = sum(asks) if len(asks) == len(have) else None
    complete = len(have) == len(fam["members"])
    hi, lo = (s, s) if basis == "mid" else (sbid, sask)
    if hi is not None and hi > 1 + min_gap:
        kind, gap = "sum_above_1", hi - 1
    elif complete and lo is not None and lo < 1 - min_gap:
        kind, gap = "sum_below_1_if_exhaustive", 1 - lo
    else:
        return None
    return {"gap": round(gap, 4), "kind": kind, "sum_mid": round(s, 4),
            "sum_bid": None if sbid is None else round(sbid, 4), "sum_ask": None if sask is None else round(sask, 4),
            "members_priced": len(have),
            "members": len(fam["members"]), "quotes": [_quote(r) for r in have]}


def scan(snap, min_gap: float = MIN_GAP, basis: str = "quotes") -> dict:
    if basis not in ("quotes", "mid"):
        raise ValueError("basis is 'quotes' or 'mid'")
    counts = {LADDER_ABOVE: 0, LADDER_BELOW: 0, MUTUALLY_EXCLUSIVE: 0}
    found = []
    for ev in sorted(snap.events):
        fam = _event_family(snap, ev)
        if fam is None or fam["relation"] not in counts:
            continue
        rows = {r["ticker"]: _quote(r) for r in snap.by_event.get(ev, []) if _num(r.get("price")) is not None}
        if len(rows) < 2:
            continue
        counts[fam["relation"]] += 1
        v = (_partition if fam["relation"] == MUTUALLY_EXCLUSIVE else _ladder)(fam, rows, min_gap, basis)
        if v:
            e = snap.events[ev]
            found.append({"event_ticker": ev, "title": e.get("title"), "category": e.get("category"),
                          "relation": fam["relation"], **v})
    found.sort(key=lambda x: (-x["gap"], x["event_ticker"]))
    under = [f for f in found if f.get("kind") == "sum_below_1_if_exhaustive"]
    found = [f for f in found if f.get("kind") != "sum_below_1_if_exhaustive"]
    by_rel = {}
    for f in found:
        k = f.get("kind") or f["relation"]
        by_rel[k] = by_rel.get(k, 0) + 1
    return {"snapshot_id": snap.snapshot_id, "as_of": snap.as_of_utc, "min_gap": min_gap, "basis": basis,
            "scanned_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "families_scanned": counts, "violations": len(found), "by_kind": by_rel,
            "note": "CANDIDATES only, not arbitrage claims: quotes may be stale or one-sided, fees are not netted, and "
                    "wording can differ inside an event.", "items": found,
            "under_1_if_exhaustive": len(under), "under_1_items": under,
            "under_1_note": "a partition whose asks sum well under 1: a violation only if the listed members are exhaustive, which many Kalshi candidate lists are not; not counted as violations"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    from . import snapshot as S
    ap = argparse.ArgumentParser(prog="python -m implied.method coherence-scan",
                                 description="Coherence violations in a live Kalshi snapshot (candidates only).")
    ap.add_argument("--snapshot", default="latest", help="a snapshot folder, 'latest' (default) or 'new' (a fresh pull)")
    ap.add_argument("--min-gap", type=float, default=MIN_GAP)
    ap.add_argument("--basis", choices=("quotes", "mid"), default="quotes")
    ap.add_argument("--top", type=int, default=50, help="how many violations to list (all are counted)")
    ap.add_argument("--out", help="also write the full JSON here")
    a = ap.parse_args(argv)
    if a.snapshot == "new":
        path = S.take()
    elif a.snapshot == "latest":
        path = S.latest()
        if path is None:
            raise SystemExit("no snapshot yet: run harness-snapshot or pass --snapshot new")
    else:
        path = a.snapshot
    rep = scan(S.load(path), a.min_gap, a.basis)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
    print(json.dumps({**rep, "items": rep["items"][:a.top], "under_1_items": rep["under_1_items"][:a.top]}, indent=1))
    return 0
