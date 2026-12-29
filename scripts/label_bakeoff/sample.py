"""STEP 1 (+ the screen statistics of STEP 2b): draw the seeded pair sample from train tasks.

    python scripts/label_bakeoff/sample.py

125 non-sports train targets, at most 2 per event, balanced over the four strata, one task per target market.
Per target, 4 candidates from its k = 20 context (``build_context(k=20)``: all visible same-event siblings plus 20
text neighbours):

1. the candidate with the highest screen score (max |r| of daily logit changes), if any candidate has enough data;
2. one same-event candidate drawn uniformly from the others, if there is one;
3. the rest uniformly at random from what is left (2 random, 3 if slot 1 or 2 could not be filled).

Inclusion probabilities are exact for this design, so ``w_slot = 1/pi`` reweights to the natural mix of context
slots and ``w_task = 1/(pi * context size)`` weights every task's context equally.

The file holds, per pair, only text the labellers may see plus the screen statistics and rules labels. No price,
outcome, close time or resolution field is written into any text.
"""

from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules  # noqa: E402
import screen  # noqa: E402
from bake_common import SAMPLE, SEED, check_db, load_train, open_world, write_json  # noqa: E402

from implied.data import from_ts  # noqa: E402
from implied.forecaster.splits import is_sports  # noqa: E402
from implied.forecaster.tasks import build_context  # noqa: E402

STRATA = ("ladder", "siblings", "isolated", "hidden-event")
N_TARGETS = 125
PER_EVENT = 2
PER_TARGET = 4
RULES_CHARS = 4000


def choose_targets(tasks, rng, n: int = N_TARGETS, per_event: int = PER_EVENT) -> list:
    """Round-robin over strata in a seeded order; at most ``per_event`` per event and one task per target market."""
    quota = {s: n // len(STRATA) + (i < n % len(STRATA)) for i, s in enumerate(STRATA)}
    pools = {s: [t for t in tasks if t.stratum == s] for s in STRATA}
    pools = {s: [p[i] for i in rng.permutation(len(p))] for s, p in pools.items()}
    events, markets, out, got = Counter(), set(), [], Counter()
    while any(got[s] < quota[s] and pools[s] for s in STRATA):
        for s in STRATA:
            while got[s] < quota[s] and pools[s]:
                t = pools[s].pop()
                ev = t.meta.get("event") or t.target_id
                if events[ev] < per_event and t.target_id not in markets:
                    events[ev] += 1
                    markets.add(t.target_id)
                    got[s] += 1
                    out.append(t)
                    break
    return out


def choose_candidates(ids: list, same: list, scores: dict, rng, k: int = PER_TARGET) -> list:
    """[(candidate id, slot, inclusion probability)] for the design in the module docstring."""
    n = len(ids)
    if n <= k:
        return [(c, "all", 1.0) for c in ids]
    top = None
    scored = [c for c in ids if scores.get(c) is not None]
    if scored:
        best = max(scores[c] for c in scored)
        tied = [c for c in scored if scores[c] == best]
        top = tied[int(rng.integers(len(tied)))]
    chosen = [(top, "screen", 1.0)] if top is not None else []
    eligible = [c for c in same if c != top]
    sib = eligible[int(rng.integers(len(eligible)))] if eligible else None
    pool = [c for c in ids if c != top]  # candidates still open before the same-event draw
    left = [c for c in pool if c != sib]
    r = k - len(chosen) - (sib is not None)
    picks = [left[i] for i in rng.choice(len(left), size=r, replace=False)]

    def pi(c):
        if c == top:
            return 1.0
        if sib is None:
            return r / len(pool)
        p_random = r / (len(pool) - 1)
        if c in eligible:
            m = len(eligible)
            return 1 / m + (1 - 1 / m) * p_random
        return p_random

    chosen = [(c, s, pi(c)) for c, s, _ in chosen]
    if sib is not None:
        chosen.append((sib, "same-event", pi(sib)))
    chosen += [(c, "random", pi(c)) for c in picks]
    return chosen


def market_text(world, market_id: str, as_of: int) -> dict:
    """Text the labellers may see: title, rules, event title, other titles listed by ``as_of``, listing date."""
    m = world.markets[market_id]
    others = [world.markets[x].title for x in rules.listed(world, m.series, as_of) if x != market_id] if m.series else []
    return {"title": m.title, "rules": m.rules.strip()[:RULES_CHARS], "rules_truncated": len(m.rules.strip()) > RULES_CHARS,
            "event_title": (m.raw or {}).get("event_title", ""), "event_others": sorted(others),
            "open_date": from_ts(world.cache.first_ts(market_id))[:10]}


def main() -> None:
    check_db("before")
    world = open_world()
    tasks = load_train()
    tasks = [t for t in tasks if not is_sports(world.markets[t.target_id])]
    rng = np.random.default_rng(SEED)
    targets = choose_targets(tasks, rng)
    out_targets, pairs = [], []
    for ti, task in enumerate(targets):
        ctx = build_context(world, task, k=20)
        view = screen.screen_view(world, task, task.target_id)
        stats, levels = {}, {}
        for c in ctx.candidates:
            x, y = screen.series(view, world.cache.first_ts, task.target_id, c.market_id)
            stats[c.market_id] = screen.correlations(x, y)
            levels[c.market_id] = (x, y)
        scores = {m: screen.score(s) for m, s in stats.items()}
        ids = [c.market_id for c in ctx.candidates]
        same = [c.market_id for c in ctx.candidates if c.same_event]
        chosen = choose_candidates(ids, same, scores, rng)
        chosen = [chosen[i] for i in rng.permutation(len(chosen))]  # position must not reveal the slot
        key = f"T{ti:03d}"
        out_targets.append({"key": key, "task_id": task.task_id, "target_id": task.target_id, "as_of": task.as_of,
                            "as_of_date": from_ts(task.as_of)[:10], "stratum": task.stratum,
                            "event": task.meta.get("event"), "context_size": len(ids), "n_same_event": len(same),
                            "n_screenable": sum(v is not None for v in scores.values()),
                            "text": market_text(world, task.target_id, task.as_of)})
        for j, (cid, slot, p) in enumerate(chosen, start=1):
            s = dict(stats[cid])
            s.update(screen.engle_granger(*levels[cid]))
            s["score"] = scores[cid]
            lab, why = rules.label(world, task.target_id, cid, task.as_of)
            xlab, xwhy = rules.label(world, task.target_id, cid, task.as_of, cross_event=True)
            pairs.append({"pair_id": f"{key}-C{j}", "target": key, "pos": j, "candidate_id": cid, "slot": slot,
                          "same_event": cid in same, "pi": p, "w_slot": 1 / p, "w_task": 1 / (p * len(ids)),
                          "screen": s, "rules": {"label": lab, "why": why},
                          "rules_cross": {"label": xlab, "why": xwhy},
                          "text": market_text(world, cid, task.as_of)})
        if (ti + 1) % 25 == 0:
            print(f"{ti + 1}/{len(targets)} targets", flush=True)
    check_db("after")
    meta = {"seed": SEED, "n_targets": len(out_targets), "n_pairs": len(pairs), "per_event_max": PER_EVENT,
            "by_stratum": dict(Counter(t["stratum"] for t in out_targets)),
            "events": len({t["event"] or t["target_id"] for t in out_targets}),
            "by_slot": dict(Counter(p["slot"] for p in pairs)),
            "targets_without_screen_data": sum(t["n_screenable"] == 0 for t in out_targets),
            "pm_db_sha256": "1add9857231e88d4a045a86ad362a73c11d434c39d2d476ed58e62aea8be8bf5"}
    write_json(SAMPLE, {"meta": meta, "targets": out_targets, "pairs": pairs})
    print(meta)


if __name__ == "__main__":
    main()
