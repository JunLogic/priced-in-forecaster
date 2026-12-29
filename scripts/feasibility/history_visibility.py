"""G3 feasibility 2a: where could propose-and-verify run? (train only; DESCRIPTIVE, not a gate)

    python scripts/feasibility/history_visibility.py --db pm.db

For every train task (as-of t, h = the task's horizon, 7 days) a *usable past date* for market M is a UTC
midnight s with s + h <= t, M's price at s and at s + h visible as-of t through the task's ``View``, and the
task's context markets existing at s (a visible price at s through the same ``View``):

* ``strict``: every context market (as the brief asks);
* ``event``: only the same-event context markets (sensitivity: a backtest of a within-event spec needs only
  those);
* ``own``: no context condition (M's own history only).

Measured for the target (does the task's View show any target history?) and for the PROPOSED sibling
leave-one-out proxy: per task, how many visible same-event siblings themselves have >= 5 usable dates (their
context = the task's context minus that sibling). Measure only; nothing is backtested.

Every price read goes through ``common.AsOfReader`` (asserts t <= as_of, then ``View.price``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DESCRIPTIVE, OUT_DIR, RUN_DIR, AsOfReader, check_db, day_grid, load_train_tasks,  # noqa: E402
                    write_json)

from implied.data import MarketStore  # noqa: E402
from implied.forecaster.tasks import MODES, build_context  # noqa: E402
from implied.forecaster.world import DAY, World  # noqa: E402

STRATA = ("ladder", "siblings", "isolated", "hidden-event")
CONDS = ("strict", "event", "own")


def usable_counts(reader: AsOfReader, first_ts, own: str, ctx: list[str], same: list[str], h: int) -> dict:
    """Usable past dates for ``own`` under each context condition (``own`` excluded from its context)."""
    t = reader.as_of
    if not reader.visible(own):
        return {c: 0 for c in CONDS} | {"any_history": False}
    lo = first_ts(own)
    if lo is None or lo > t:
        return {c: 0 for c in CONDS} | {"any_history": False}
    grid = day_grid(lo, t)
    vis_own = np.array(reader.visible_days(own, grid), bool)
    any_hist = bool(vis_own.any())
    n_s = len(day_grid(lo, t - h))  # s indices with s + h <= t
    k = h // DAY
    if n_s == 0:
        return {c: 0 for c in CONDS} | {"any_history": any_hist}
    ok_own = vis_own[:n_s] & vis_own[k:k + n_s]
    out = {"own": int(ok_own.sum()), "any_history": any_hist}
    for cond, group in (("event", [m for m in same if m != own]), ("strict", [m for m in ctx if m != own])):
        ok = ok_own.copy()
        for m in group:
            if not ok.any():
                break
            idx = np.flatnonzero(ok)
            vis = np.array([reader.price(m, grid[i]) is not None for i in idx], bool)
            ok[idx[~vis]] = False
        out[cond] = int(ok.sum())
    return out


def per_task(world: World, task) -> dict:
    view = task.view(world)
    reader = AsOfReader(view)
    ctx = build_context(world, task)
    ids = [c.market_id for c in ctx.candidates]
    same = [c.market_id for c in ctx.candidates if c.same_event]
    h = int(round(task.horizon_days * DAY))
    first = world.cache.first_ts  # grid lower bound only: View/cache return None before a market's first price
    tgt = usable_counts(reader, first, task.target_id, ids, same, h)
    sib = {m: usable_counts(reader, first, m, ids, same, h) for m in same}
    assert reader.max_t is None or reader.max_t <= task.as_of
    rec = {"task_id": task.task_id, "mode": task.mode, "stratum": task.stratum, "event": task.meta.get("event"),
           "as_of": task.as_of, "h_days": task.horizon_days, "target_visible": reader.visible(task.target_id),
           "target_any_history": tgt["any_history"], "n_context": len(ids), "n_same_event_visible": len(same),
           "reads": reader.n_reads, "max_read_t": reader.max_t}
    for c in CONDS:
        rec[f"target_usable_{c}"] = tgt[c]
        counts = [v[c] for v in sib.values()]
        rec[f"sib_ge5_{c}"] = sum(x >= 5 for x in counts)
        rec[f"sib_best_{c}"] = max(counts) if counts else 0
    return rec


def dist(xs) -> dict:
    if not xs:
        return {"median": None, "p10": None, "p90": None}
    a = np.asarray(xs, float)
    return {"median": float(np.median(a)), "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}


def summarise(recs: list[dict]) -> dict:
    n = len(recs)
    if n == 0:
        return {"n": 0}
    pct = lambda k: round(100.0 * sum(bool(r[k]) for r in recs) / n, 1)  # noqa: E731
    out = {"n": n, "events": len({r["event"] for r in recs}), "pct_target_visible": pct("target_visible"),
           "pct_target_any_history": pct("target_any_history"),
           "median_context": float(np.median([r["n_context"] for r in recs])),
           "median_same_event_visible": float(np.median([r["n_same_event_visible"] for r in recs])),
           "pct_with_visible_sibling": round(100.0 * sum(r["n_same_event_visible"] > 0 for r in recs) / n, 1)}
    for c in CONDS:
        u = [r[f"target_usable_{c}"] for r in recs]
        out[f"target_usable_{c}"] = dist(u) | {"pct_ge5": round(100.0 * sum(x >= 5 for x in u) / n, 1),
                                               "pct_ge10": round(100.0 * sum(x >= 10 for x in u) / n, 1)}
        s = [r[f"sib_ge5_{c}"] for r in recs]
        out[f"sibling_proxy_{c}"] = {"pct_ge1": round(100.0 * sum(x >= 1 for x in s) / n, 1),
                                     "pct_ge3": round(100.0 * sum(x >= 3 for x in s) / n, 1),
                                     "best_sibling_usable": dist([r[f"sib_best_{c}"] for r in recs])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only (timing)")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "history_visibility.json"))
    args = ap.parse_args()
    sha_before = check_db(args.db, "before")
    t0 = time.time()
    world = World(MarketStore(args.db, readonly=True))
    tasks = load_train_tasks()
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"world + {len(tasks)} train tasks loaded in {time.time() - t0:.0f}s", flush=True)
    recs = []
    for i, task in enumerate(tasks):
        recs.append(per_task(world, task))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(tasks)}  [{time.time() - t0:.0f}s]", flush=True)
    os.makedirs(RUN_DIR, exist_ok=True)
    with open(os.path.join(RUN_DIR, "history_visibility_tasks.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    by = defaultdict(list)
    for r in recs:
        by[(r["mode"], r["stratum"])].append(r)
        by[(r["mode"], "all")].append(r)
    table = {f"{m}/{s}": summarise(by.get((m, s), [])) for m in MODES for s in STRATA + ("all",)}
    assert all(r["max_read_t"] is None or r["max_read_t"] <= r["as_of"] for r in recs)
    sha_after = check_db(args.db, "after")
    out = {"note": DESCRIPTIVE, "check": "2a history visibility", "task_file": "train_masked.jsonl",
           "n_tasks": len(recs), "horizon_days": sorted({r["h_days"] for r in recs}),
           "seed": "none (exhaustive over all train tasks, deterministic)",
           "conditions": {"strict": "all context markets have a visible price at s",
                          "event": "the same-event context markets have a visible price at s",
                          "own": "no context condition"},
           "modes_in_train": sorted({r["mode"] for r in recs}), "pm_db_sha256_before": sha_before,
           "pm_db_sha256_after": sha_after, "total_price_reads": int(sum(r["reads"] for r in recs)),
           "max_read_after_as_of": 0, "elapsed_s": round(time.time() - t0, 1), "table": table}
    write_json(args.out, out)
    print(json.dumps({k: v for k, v in table.items() if v.get("n")}, indent=1)[:4000])


if __name__ == "__main__":
    main()
