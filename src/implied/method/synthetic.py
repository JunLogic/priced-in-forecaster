"""Rule-based synthetic questions from resolved markets (WS-8c). Templates and settled data only: no language model writes a question,
a label or a check. It writes files; it trains nothing.

    python -m implied.method synthetic --kalshi-db E:/priced-in-pc/kalshi.db --pm-db E:/priced-in-pc/pm.db --out eval/method_v1/synthetic
                                           --questions runs/method/synthetic/questions.jsonl

Three templates over two real markets A and B:

* ``between`` (strike or date ladder): A happens but B, the next or a later rung, does not. Label: A = yes and B = no.
* ``either`` (mutually exclusive set): A or B happens. Label: A = yes or B = yes.
* ``both`` (two events of one category, different series): A and B happen. Label: A = yes and B = yes.

Every row has ``as_of``, the question, the criteria (the two markets' own wording) and up to two targets: ``outcome`` (from the two
settlements) and, for ``between`` and ``either``, ``price_at_as_of``: the difference or the sum of the two market prices. ``both`` has no price
target, because two prices do not give a joint probability.

Rules, in this order:

1. The D-54 list, the Kalshi TUNE events and every event of the pilot's candidate files (explore and confirm) are dropped from their ids
   alone, before a settlement is read.
2. TRAIN dates only (the Kalshi TRAIN window): as_of from 2025-07-01 to 2026-08-24, both markets settled before 2026-09-01.
3. Which markets, which pair and which day are picked by SHA-256 of the ids, never by price or outcome. One question per template and
   event; an event is in at most one ``both`` pair, so a cluster has at most two events.
4. as_of lies at least 24 h after both opened, at least 24 h before both closed or settled, and before the day of every deadline that the
   wording states (a market on the high of 1 August still trades on the evening of 1 August). Both have a price at most 7 days old then.
5. The text holds the markets' wording only. The closing time is not shown: an early close gives the answer away. A wording that speaks of
   a settlement ("was resolved") is dropped; how often a settled value occurs in a wording is counted (``value_in_text``).
   A title with a relative date ("this month") is dropped: it means nothing without its page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from ..data.kalshi_deadlines import stated_deadline
from ..data.kalshi_scorer import KalshiScorer
from ..data.models import to_ts
from ..forecaster.exclusions import check_rows, load_exclusions
from .bank import families
from .bank.sports import sports_reason
from .signals import base_rate as br
from .signals.build_base_rates import _ro, pm_category, tune_events

__all__ = ["SYNTHETIC_VERSION", "TEMPLATES", "Market", "load_kalshi", "load_polymarket", "make", "main"]

SYNTHETIC_VERSION = "synthetic-v0.1"
DAY = 86400
FIRST, LAST, SETTLED_BEFORE = to_ts("2025-07-01"), to_ts("2026-08-24"), to_ts("2026-09-01")
TEMPLATES = {
    "between": 'Will the first of these two statements turn out true and the second one false? (1) "{a}" (2) "{b}"',
    "either": 'Will at least one of these two statements turn out true? (1) "{a}" (2) "{b}"',
    "both": 'Will both of these statements turn out true? (1) "{a}" (2) "{b}"',
}
RULE = "Each statement is true if the market it comes from settled YES under its own rules below. "
_SETTLED_TALK = re.compile(r"\b(?:was|were|has been|have been|is now|already)\s+(?:resolved|settled|determined)\b|\bfinal (?:result|value) (?:was|is)\b", re.I)
_RELATIVE = re.compile(r"\b(?:this|next|last) (?:week|month|quarter|year|season)\b|\b(?:today|tomorrow|tonight)\b", re.I)
MAX_RULES = 1500


@dataclass(frozen=True)
class Market:
    venue: str
    id: str
    event: str
    series: str
    category: str
    title: str
    rules: str
    opened: int
    ended: int           # the earlier of close and settlement
    settled: int
    outcome: int
    value: str           # the settled value, only for the leak count
    deadline: Optional[int] = None      # 00:00 UTC of the day the wording names, if it names one


def _midnight(d: Optional[date]) -> Optional[int]:
    return None if d is None else to_ts(d.isoformat())


def _h(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def _clean(s: Optional[str]) -> str:
    return " ".join((s or "").replace("\ufffd", "-").split())


def pilot_events(folder: Path = br.ROOT / "eval" / "method_v1" / "pilot") -> frozenset:
    """Events of all committed pilot candidate files: some have older markets that settled in the TRAIN window."""
    out = frozenset(c["event_ticker"] for p in sorted(folder.rglob("pilot_pull_*.json"))
                    for c in json.loads(p.read_text(encoding="utf-8")).get("candidates") or ())
    if not out:
        raise ValueError(f"no pilot candidates under {folder}: the pilot's events could not be kept out")
    return out


def load_kalshi(db, tune: frozenset, pilot: frozenset = frozenset()) -> tuple[dict, dict, Counter]:
    """({market id: Market}, {event: family}, funnel). Only markets with stored prices that closed before September 2026."""
    conn, scorer, banned, n = _ro(db), KalshiScorer(db), load_exclusions(), Counter()
    out, events = {}, defaultdict(lambda: {"markets": []})
    for mid, title, rules, cat, opened, series, event, raw in conn.execute(
            "SELECT id, title, rules, category, open_time, series_ticker, event_ticker, raw FROM markets WHERE d32_split = 'train' "
            "AND id IN (SELECT market_id FROM ingest_candle_status WHERE status = 'ok') ORDER BY id"):
        n["considered"] += 1
        if banned.has_event(event) or banned.has_id(mid):
            n["test_only_D54"] += 1
            continue
        if event in tune:
            n["kalshi_TUNE_split"] += 1
            continue
        if event in pilot:
            n["pilot_candidate_event"] += 1
            continue
        meta = json.loads(raw or "{}")
        if sports_reason({**meta, "category": cat, "title": title, "series_ticker": series}):
            n["sports"] += 1
            continue
        rec = scorer.record(mid)
        if opened is None or rec is None or rec.sealed or rec.outcome not in (0, 1) or rec.settlement_ts is None or rec.close_time is None \
                or max(rec.settlement_ts, rec.close_time) >= SETTLED_BEFORE:
            n["not_settled_yes_or_no_before_september"] += 1
            continue
        label = _clean(meta.get("yes_sub_title"))
        text = _clean(title)
        out[mid] = Market("kalshi", mid, event, series, cat or "other", text if not label or label in text else f"{text} - {label}", _clean(rules),
                          opened, min(rec.close_time, rec.settlement_ts), rec.settlement_ts, rec.outcome, str(rec.expiration_value or ""),
                          _midnight(stated_deadline(title or "", rules or "", event, opened)[0]))
        e = events[event]
        e["mutually_exclusive"] = bool(meta.get("mutually_exclusive"))
        e["markets"].append({"ticker": mid, "strike_type": meta.get("strike_type"), "floor_strike": meta.get("floor_strike"),
                             "cap_strike": meta.get("cap_strike"), "yes_sub_title": label, "title": title})
    return out, families.families_of(events), n


def load_polymarket(db) -> tuple[dict, dict, Counter]:
    conn, banned, n = _ro(db), load_exclusions(), Counter()
    out, events = {}, defaultdict(lambda: {"markets": []})
    for mid, title, cat, opened, end, event, raw, rules in conn.execute(
            "SELECT id, title, category, open_time, close_time, series, raw, rules FROM markets ORDER BY id").fetchall():
        n["considered"] += 1
        if banned.has_event(event) or banned.has_id(mid):
            n["test_only_D54"] += 1
            continue
        meta = json.loads(raw or "{}")
        if sports_reason({"category": cat, "tags": meta.get("tags"), "title": title, "event_title": meta.get("event_title")}):
            n["sports"] += 1
            continue
        settled, outcome = conn.execute("SELECT resolve_time, outcome FROM markets WHERE id = ?", (mid,)).fetchone()
        if opened is None or settled is None or settled >= SETTLED_BEFORE or outcome not in (0, 1):
            n["not_settled_yes_or_no_before_september"] += 1
            continue
        out[mid] = Market("polymarket", mid, event, event, pm_category(meta.get("tags") or [cat or ""]), _clean(title), _clean(rules), opened,
                          min(settled, end or settled), settled, outcome, "",
                          None if end is None else end // DAY * DAY)
        e = events[event]
        e["mutually_exclusive"] = bool(meta.get("negRisk"))
        e["markets"].append({"ticker": mid, "yes_sub_title": _clean(meta.get("groupItemTitle")), "title": title})
    return out, families.families_of(events), n


def _day_for(a: Market, b: Market, key: str) -> Optional[int]:
    """A UTC midnight in the window both markets were open, picked by hash; None when there is none."""
    lo = max(FIRST, max(a.opened, b.opened) + DAY)
    lo, hi = -(-lo // DAY), min(LAST, min(a.ended, b.ended) - DAY) // DAY
    hi = min([hi, *(m.deadline // DAY - 1 for m in (a, b) if m.deadline is not None)])
    return None if hi < lo else (lo + _h(key, "day") % (hi - lo + 1)) * DAY


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pairs(markets: dict, fams: dict) -> tuple[list, Counter]:
    """(template, A, B) before any price is read. Which ones: by hash of the ids."""
    out, n = [], Counter()
    for event, f in sorted(fams.items()):
        ids = f["members"]
        if f["relation"] in (families.LADDER_ABOVE, families.LADDER_BELOW):
            i = _h(event, "rung") % (len(ids) - 1)
            j = min(len(ids) - 1, i + 1 + _h(event, "step") % 3)
            lo, hi = ids[i], ids[j]
            if f["strikes"][lo] == f["strikes"][hi]:
                n["same_strike"] += 1
                continue
            # "above 2" and not "above 3"; "before July" and not "before June"
            out.append(("between", *((lo, hi) if f["relation"] == families.LADDER_ABOVE else (hi, lo))))
        elif f["relation"] == families.MUTUALLY_EXCLUSIVE:
            i = _h(event, "first") % len(ids)
            j = (i + 1 + _h(event, "second") % (len(ids) - 1)) % len(ids)
            out.append(("either", ids[i], ids[j]))
    by_cat, taken = defaultdict(dict), set()
    for mid, m in sorted(markets.items()):                      # one market per event, then neighbours in hash order
        old = by_cat[(m.venue, m.category)].get(m.event)
        if old is None or _h(mid) < _h(old):
            by_cat[(m.venue, m.category)][m.event] = mid
    for cat, events in sorted(by_cat.items()):
        # events that opened in the same month come next to each other, so their windows overlap often
        ids = sorted(events.values(), key=lambda x: (markets[x].opened // (30 * DAY), _h(x, "both")))
        for a, b in zip(ids, ids[1:]):
            if not {markets[a].event, markets[b].event} & taken and markets[a].series != markets[b].series:
                taken |= {markets[a].event, markets[b].event}
                out.append(("both", a, b))
    return out, n


def make(markets: dict, fams: dict, price_of: Callable) -> tuple[list[dict], Counter]:
    """(rows, funnel). ``price_of(market id, ts)``: the last stored price at or before ts and at most 7 days old, or None."""
    from .export import Target
    pairs, n = _pairs(markets, fams)
    rows = []
    for kind, ia, ib in pairs:
        a, b = markets[ia], markets[ib]
        n[f"pairs:{kind}"] += 1
        key = f"{kind}|{ia}|{ib}"
        at = _day_for(a, b, key)
        if at is None:
            n["no_common_open_day_in_the_TRAIN_window"] += 1
            continue
        pa, pb = price_of(ia, at), price_of(ib, at)
        if pa is None or pb is None:
            n["no_price_at_as_of"] += 1
            continue
        if _SETTLED_TALK.search(f"{a.title} {a.rules} {b.title} {b.rules}"):
            n["wording_speaks_of_a_settlement"] += 1
            continue
        if _RELATIVE.search(f"{a.title} {b.title}"):
            n["relative_date_in_title"] += 1
            continue
        if kind == "between" and b.outcome > a.outcome or kind == "either" and a.outcome + b.outcome > 1:
            n["settlements_break_the_relation"] += 1
            continue
        y = {"between": a.outcome * (1 - b.outcome), "either": max(a.outcome, b.outcome), "both": a.outcome * b.outcome}[kind]
        p = {"between": pa - pb, "either": pa + pb, "both": None}[kind]
        targets = [asdict(Target("outcome", float(y), "resolver"))]
        if p is not None and 0 <= p <= 1:
            targets.append(asdict(Target("price_at_as_of", round(p, 4), "market_snapshot")))
        elif p is not None:
            n["prices_break_the_relation_no_price_target"] += 1
        text = f"{a.title} {a.rules} {b.title} {b.rules}"
        if any(re.search(r"\d", m.value) and re.search(rf"(?<![\d.]){re.escape(m.value)}(?![\d.])", text) for m in (a, b)):
            n["value_in_text"] += 1
        rows.append({
            "qid": f"synthetic:{hashlib.sha256(key.encode()).hexdigest()[:16]}", "template": kind, "split": "train", "venue": a.venue,
            "category": a.category, "as_of": _iso(at), "question": TEMPLATES[kind].format(a=a.title, b=b.title),
            "resolution_criteria": RULE + f"(1) {a.rules[:MAX_RULES]} (2) {b.rules[:MAX_RULES]}",
            "source_markets": [ia, ib], "source_events": sorted({a.event, b.event}), "resolved_at": _iso(max(a.settled, b.settled)),
            "targets": targets, "version": SYNTHETIC_VERSION})
    _clusters(rows)
    return sorted(rows, key=lambda r: r["qid"]), n


def _clusters(rows: list[dict]) -> None:
    """Questions that share an event are one cluster."""
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    for r in rows:
        ev = r["source_events"]
        for e in ev[1:]:
            a, b = sorted((find(ev[0]), find(e)))
            parent[b] = a
    for r in rows:
        r["cluster"] = f"cluster:{find(r['source_events'][0])}"


def verify(rows: Sequence[dict], excluded: frozenset) -> dict:
    """The leak checks on the finished rows; raises on the first kind that fails."""
    from . import seal
    from .trainable import assert_trainable
    assert_trainable(rows, "synthetic questions")
    check_rows(rows, "synthetic questions")
    x = load_exclusions()
    bad = [r["qid"] for r in rows if any(x.has_event(e) or e in excluded for e in r["source_events"])]
    late = [r["qid"] for r in rows if not FIRST <= to_ts(r["as_of"]) <= LAST or to_ts(r["resolved_at"]) >= SETTLED_BEFORE
            or to_ts(r["as_of"]) >= to_ts(r["resolved_at"])]
    sealed = [r["qid"] for r in rows if any(seal.is_confirm({"ticker": m.split(":", 1)[1], "event_ticker": e})
                                            for m in r["source_markets"] for e in r["source_events"])]
    if bad or late or sealed:
        raise ValueError(f"synthetic questions refused: {len(bad)} on an excluded event, {len(late)} outside the dates, {len(sealed)} of the confirm stream")
    return {"D54_D49_TUNE_confirm_dates": "passed", "rows": len(rows)}


def prices(conns: dict) -> Callable:
    def price_of(mid: str, ts: int) -> Optional[float]:
        r = conns[mid.split(":", 1)[0]].execute("SELECT price FROM prices WHERE market_id = ? AND ts <= ? AND ts >= ? AND price IS NOT NULL "
                                                "ORDER BY ts DESC LIMIT 1", (mid, ts, ts - 7 * DAY)).fetchone()
        return None if r is None or not 0 < r[0] < 1 else float(r[0])
    return price_of


def summary(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        for key in (("template", r["template"]), ("category", r["category"]), ("venue", r["venue"])):
            by[key].append(r["targets"][0]["value"])
    out: dict = defaultdict(dict)
    for (k, v), ys in sorted(by.items()):
        out[k][v] = {"n": len(ys), "yes_rate": round(sum(ys) / len(ys), 3)}
    return {"n": len(rows), "clusters": len({r["cluster"] for r in rows}),
            "with_price_target": sum(len(r["targets"]) == 2 for r in rows), **out}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``synthetic``: 0 written, 2 refused or a usage error."""
    ap = argparse.ArgumentParser(prog="python -m implied.method synthetic", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kalshi-db")
    ap.add_argument("--pm-db")
    ap.add_argument("--out", required=True, help="manifest.json and a sample of 30 questions (committed)")
    ap.add_argument("--questions", required=True, help="the full file; several MB, not committed, the manifest has its SHA-256")
    try:
        a = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        if not (a.kalshi_db or a.pm_db):
            raise ValueError("give --kalshi-db, --pm-db or both")
        tune, pilot, rows, funnel, conns = tune_events(), pilot_events(), [], {}, {}
        for venue, db in (("kalshi", a.kalshi_db), ("polymarket", a.pm_db)):
            if db:
                markets, fams, n = load_kalshi(db, tune, pilot) if venue == "kalshi" else load_polymarket(db)
                conns[venue] = _ro(db)
                got, m = make(markets, fams, prices(conns))
                rows += got
                funnel[venue] = {"markets": {**n, "kept": len(markets)}, "pairs": dict(m), "questions": len(got)}
        checks = verify(rows, tune | pilot)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        body = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows).encode()
        q = Path(a.questions)
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_bytes(body)
        (out / "sample.jsonl").write_bytes(b"".join(x + b"\n" for x in body.split(b"\n")[:30] if x))      # the first by hashed id
        from .export import _commit
        man = {"version": SYNTHETIC_VERSION, "code_commit": _commit(), "sha256": hashlib.sha256(body).hexdigest().upper(), "checks": checks,
               "summary": summary(rows), "funnel": funnel}
        (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"refused: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
