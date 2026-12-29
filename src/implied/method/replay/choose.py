"""Chooses the questions by the rule in docs/method/TIME_MACHINE.md. The outcome is never read here.

    python -m implied.method.replay.choose --cache E:/priced-in-pc/_p91_tmp/C2/world.pkl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from ...outcomes import rules as R
from ...outcomes.links import country
from ...outcomes.news import INDEX, open_index
from ...outcomes.source import ROOT, World, ro
from .news import headlines
from .world import KALSHI, cached, why_banned

OUT = ROOT / "eval" / "time_machine"
FIRST, DEADLINE = date(2026, 1, 12), (date(2026, 4, 6), date(2026, 11, 30))
TOPICS = ("politics", "elections", "world", "economics")
WEEKS, PRICED, NEEDED, FEWEST, MOST = 12, 0.9, 3, 6, 8
# (move, contracts, share of dates with news, weeks): the first entry is the rule, the others are the relaxations in their fixed order
LIMITS = ((0.15, 20_000, 1 / 2, 12), (0.10, 20_000, 1 / 2, 12), (0.10, 5_000, 1 / 2, 12), (0.10, 5_000, 1 / 3, 12), (0.10, 5_000, 1 / 3, 10))
HARD = re.compile(r"\b(?:say|says|said|mention\w*|tweet\w*|truth social|posts?|posting|approval|disapproval|rating|poll|polls|polling|average|realclear\w*|"
                  r"silver bulletin|net favou?rab\w*|favou?rability|word|words)\b", re.I)
CHINA_AUS_TRADE = re.compile(r"\b(?:china|chinese|xi jinping|beijing|taiwan\w*|hong kong|australia\w*|albanese|rba|reserve bank of australia|tariffs?|trade (?:deal|agreement|war|deficit|"
                             r"balance)|export controls?|aukus|usmca)\b", re.I)
SLOTS = (("China, Taiwan, Australia or trade", 2), ("other world affairs", 2), ("economics", 1), ("US politics", 1), ("elections", 1), ("anything left", 1))


def h(purpose: str, key: str) -> str:
    return hashlib.sha256(f"time-machine-v1|{purpose}|{key}".encode()).hexdigest()


def mondays(w: World, i: int, deadline: date) -> list[date]:
    """The replay dates of one market: Mondays, a day after opening or later, before the deadline, and only while the market was open."""
    first = max(FIRST, R.day_of(int(w.opened[i]) + 2 * R.DAY - 1))
    d = first + timedelta(days=-first.weekday() % 7)
    out = []
    while d < deadline and w.open_at(i, R.ts(d)):
        out.append(d)
        d += timedelta(days=7)
    return out


def own_line(w: World, i: int, dates: list) -> list:
    """The market's own price strictly before each date, at most 7 days old. Never shown to the model."""
    got = [w.last_price(i, R.ts(d) - 1) for d in dates]
    return [None if p is None else p[0] for p in got]


def biggest_move(line: list) -> float:
    """The largest week-to-week change, without the last two weeks."""
    steps = [abs(b - a) for a, b in zip(line, line[1:]) if a is not None and b is not None]
    return max(steps[:-2], default=0.0) if len(line) > 3 else 0.0


def slot_of(w: World, k: int, i: int) -> str:
    e = w.events[k]
    text = f"{e.title} {w.question(i)}"
    if CHINA_AUS_TRADE.search(text):
        return SLOTS[0][0]
    if R.about_world(e.topic, text):
        return SLOTS[1][0]
    return {"economics": "economics", "politics": "US politics", "elections": "elections"}[e.topic]


def candidates(w: World, move: float, contracts: float, weeks: int, con, count: Counter) -> list[dict]:
    """Steps 1 to 8. ``count`` gets the number of events left after each step."""
    found = []
    for k, e in enumerate(w.events):
        if e.topic not in TOPICS:
            continue
        count["1. politics, elections, world affairs, economics"] += 1
        if e.banned:
            count["out: " + why_banned(e)] += 1
            continue
        if e.dropped:
            count["out: " + e.dropped] += 1
            continue
        count["2. not reserved, not sports, wording fine"] += 1
        near = [i for i in e.markets if w.deadline[i] and DEADLINE[0] <= date.fromordinal(int(w.deadline[i])) <= DEADLINE[1]]
        if not near:
            continue
        count["3. deadline between 6 April and 30 November 2026"] += 1
        long = []
        for i in near:
            dates = mondays(w, i, date.fromordinal(int(w.deadline[i])))
            if len(dates) >= weeks:
                line = own_line(w, i, dates)
                if sum(p is not None for p in line) >= PRICED * len(line):
                    long.append((i, dates, line))
        if not long:
            continue
        count[f"4. at least {weeks} Mondays with a price"] += 1
        traded = []
        for i, dates, line in long:
            v = con.execute("SELECT sum(volume) FROM kalshi_candles WHERE market_id = ? AND ts > ? AND ts < ?",
                            (w.ids[i], R.ts(dates[0]) - 7 * R.DAY, R.ts(dates[-1]))).fetchone()[0] or 0
            if v >= contracts:
                traded.append((i, dates, line, float(v)))
        if not traded:
            continue
        count[f"5. at least {contracts:,.0f} contracts"] += 1
        moved = [x for x in traded if biggest_move(x[2]) >= move - 1e-9]
        if not moved:
            continue
        count[f"6. moved {move * 100:.0f} points or more in one week"] += 1
        clear = [x for x in moved if not HARD.search(f"{e.title} {w.question(x[0])}")]
        if not clear:
            continue
        count["7. understandable by the word list"] += 1
        i, dates, line, v = min(clear, key=lambda x: h("market", w.ids[x[0]]))
        found.append({"k": k, "i": i, "event_id": e.id, "series": e.series, "market_id": w.ids[i], "topic": e.topic, "slot": slot_of(w, k, i), "question": w.question(i),
                      "event_title": e.title, "rules": w.words(i)["rules"], "deadline": date.fromordinal(int(w.deadline[i])).isoformat(),
                      "dates": [d.isoformat() for d in dates], "contracts": round(v), "biggest_move": round(biggest_move(line), 4), "passing_markets": len(clear)})
    best = {}
    for c in sorted(found, key=lambda c: h("event", c["event_id"])):
        best.setdefault(c["series"], c)
    out = list(best.values())
    count["8. one event per series"] = len(out)
    return out


def linked(w: World, links, a: dict, b: dict) -> bool:
    """Do two questions hang on the same fact, person, race or election day?"""
    ka, kb = a["k"], b["k"]
    if links.named[ka] & links.named[kb] or kb in links.linked_events([ka]):
        return True
    if a["topic"] == b["topic"] and a["deadline"] == b["deadline"]:
        return a["topic"] == "economics" or a["topic"] == "elections" and country(w, ka) == country(w, kb)
    return False


def fill(w: World, links, cands: list, has_news, struck: dict, log=print, kept: tuple = ()) -> tuple[list, list]:
    """Steps 9 to 11: slots in hash order. ``has_news(c)`` -> share of dates with enough headlines, or None if too few. ``kept``: questions that are in already (amendment 1): then only
    the named slots that are still empty are filled."""
    chosen, seen = list(kept), []
    left = [c for c in cands if c["event_id"] not in {x["event_id"] for x in kept} and c["series"] not in {x["series"] for x in kept}]

    def take(group, n):
        for c in group:
            if n <= 0:
                break
            left.remove(c)
            if c["event_id"] in struck:
                seen.append({**c, "why_not": "struck out: " + struck[c["event_id"]]})
                continue
            other = next((x for x in chosen if linked(w, links, x, c)), None)
            if other:
                seen.append({**c, "why_not": f"linked to {other['event_id']}"})
                continue
            share = has_news(c)
            if share is None:
                seen.append({**c, "why_not": "too few headlines"})
                continue
            chosen.append({**c, "news_share": share})
            log(f"  + {c['slot']}: {c['question']} ({c['event_id']})")
            n -= 1
        return n
    empty = 0
    for name, n in SLOTS[:-1]:
        n -= min(n, sum(c["slot"] == name for c in kept))
        empty += take([c for c in left if c["slot"] == name], min(n, MOST - len(chosen)))
    if not kept:
        take(list(left), SLOTS[-1][1] + empty)
    return chosen, seen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--struck", default=str(OUT / "struck_out.json"), help="step 11: {event id: reason}")
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)
    w, links = cached(a.cache, log=log)
    log("questions loaded")
    con, index, memo = ro(KALSHI), open_index(a.index), {}
    log("headline index open")
    struck = json.loads(Path(a.struck).read_text(encoding="utf-8")) if Path(a.struck).exists() else {}
    tries, chosen, all_seen = [], [], []
    for move, contracts, share, weeks in LIMITS:
        count: Counter = Counter()
        cands = candidates(w, move, contracts, weeks, con, count)
        log(f"limits {move}, {contracts}, {share:.2f}, {weeks}: {len(cands)} candidates by slot {dict(Counter(c['slot'] for c in cands))}")

        def has_news(c):
            for d in c["dates"]:
                if (c["market_id"], d) not in memo:
                    memo[c["market_id"], d] = len(headlines(index, c["question"], R.ts(d)))
            got = sum(memo[c["market_id"], d] >= NEEDED for d in c["dates"]) / len(c["dates"])
            return round(got, 3) if got >= share else None
        chosen, seen = fill(w, links, cands, has_news, struck, log, tuple(chosen) if len(chosen) >= FEWEST else ())
        tries.append({"limits": {"move": move, "contracts": contracts, "share_of_dates_with_news": round(share, 3), "weeks": weeks}, "count": dict(count), "candidates": len(cands),
                      "candidates_by_slot": dict(Counter(c["slot"] for c in cands)), "chosen": len(chosen), "looked_at_and_not_taken": len(seen)})
        all_seen += [{**c, "try": len(tries)} for c in seen]
        for c in chosen:
            c.setdefault("try", len(tries))
        if len(chosen) >= MOST:
            break
    strip = lambda c: {x: v for x, v in c.items() if x not in ("k", "i")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps({
        "rule": "docs/method/TIME_MACHINE.md", "kept_out": {"reserved_and_twins": w.funnel["linked to an excluded event"], "sealed": w.funnel["sealed"]}, "tries": tries,
        "struck_out": struck, "chosen": [strip(c) for c in chosen], "looked_at_and_not_taken": [strip(c) for c in all_seen]}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"{len(chosen)} questions written to {OUT / 'selection.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
