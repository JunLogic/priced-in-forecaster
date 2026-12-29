"""Build the approved train-v1 masked task files and report their counts.

    python scripts/train_v1/build_tasks.py --db pm.db

Opens the store read-only. Writes one JSONL per split plus ``manifest.json`` (counts, seeds,
SHA-256s) under ``--out`` (git-ignored). Nothing is scored: the script never compares a prediction
with a truth. It builds contexts only to record which spec family the heuristic would propose, which
uses the task's View and no truth.

Splits and output paths follow D-32. The old proposal's artifacts live in their original directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict

from implied.data import MarketStore, from_ts
from implied.forecaster.policies import HeuristicPolicy
from implied.forecaster.splits import SPLITS_V1, TRAIN_V1_TASKS_DIR, check_splits, is_sports
from implied.forecaster.tasks import TaskBuilder, build_context, save_tasks
from implied.forecaster.world import DAY, World

QUOTA = {"ladder": 1, "siblings": 1, "isolated": 1, "hidden-event": 1}
SIZES = {"train": 6000, "val": 800, "dev": 800}
HORIZON, MIN_HISTORY, MARGIN, BAND, HIDE = 7.0, 0, 3.0, (0.03, 0.97), 0.25


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def event_first_listing(w: World) -> dict:
    first: dict = {}
    for m in w.index.markets:
        ts = w.cache.first_ts(m.id)
        if ts is not None:
            event = m.series or m.id
            first[event] = min(first.get(event, ts), ts)
    return first


def eligible_masked(w: World, markets, split) -> tuple[int, int]:
    """Exhaustive count of masked market-days the builder could draw (same rules as TaskBuilder.build)."""
    n, events = 0, set()
    for m in markets:
        ts, _ = w.cache.series[m.id]
        lo = max(int(ts[0] + MIN_HISTORY * DAY), split.start_ts)
        hi = min(int(min(ts[-1], m.close_time or ts[-1]) - (HORIZON + MARGIN) * DAY), split.end_ts - int(HORIZON * DAY))
        lo += (-lo) % DAY
        for t in range(lo, hi + 1, DAY):
            p = w.cache.at(m.id, t)
            if p is None or not (BAND[0] <= p <= BAND[1]):
                continue
            if w.cache.at(m.id, int(t + HORIZON * DAY), max_age=2 * DAY) is None:
                continue
            n += 1
            events.add(m.series or m.id)
    return n, len(events)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--out", default=TRAIN_V1_TASKS_DIR)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every task count (for quick runs)")
    args = ap.parse_args()
    check_splits()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    w = World(MarketStore(args.db, readonly=True))
    nonsports = [m for m in w.index.markets if not is_sports(m)]
    ns_ids = {m.id for m in nonsports}
    first = event_first_listing(w)
    heur = HeuristicPolicy()
    manifest = {"db": os.path.basename(args.db), "db_sha256": sha256(args.db), "splits": [], "files": {},
                "params": {"horizon_days": HORIZON, "min_history_days": MIN_HISTORY, "margin_days": MARGIN,
                           "price_band": BAND, "hide_event_frac": HIDE, "strata_quota": QUOTA,
                           "sizes": SIZES, "scale": args.scale, "universe": "non-sports (splits.is_sports)"}}
    events_by_split: dict = {}
    for split in SPLITS_V1:
        elig, elig_ev = eligible_masked(w, nonsports, split)
        rec = {"name": split.name, "as_of_from": split.start, "truth_until": split.end, "seed": split.seed,
               "eligible_masked_market_days": elig, "eligible_masked_events": elig_ev, "modes": {}}
        n = max(4, 4 * round(SIZES[split.name] * args.scale / 4))
        tb = TaskBuilder(w, seed=split.seed * 10)
        tasks = tb.build(n, horizon_days=HORIZON, start=split.start_ts, end=split.end_ts,
                         min_history_days=MIN_HISTORY, margin_days=MARGIN, price_band=BAND,
                         hide_event_frac=HIDE, strata_quota=QUOTA, market_filter=lambda m: m.id in ns_ids,
                         whole_days=True)
        for t in tasks:
            assert split.start_ts <= t.as_of and t.eval_time <= split.end_ts, t.task_id
        path = os.path.join(args.out, f"{split.name}_masked.jsonl")
        save_tasks(tasks, path)
        task_events = [t.meta.get("event") or t.target_id for t in tasks]
        events = set(task_events)
        new_events = {event for event in events if first[event] >= split.start_ts}
        strata = dict(Counter(t.stratum for t in tasks))
        rec["modes"]["masked"] = {
            "requested": n, "built": len(tasks), "events": len(events),
            "as_of_range": [from_ts(min(t.as_of for t in tasks))[:10], from_ts(max(t.as_of for t in tasks))[:10]] if tasks else None,
            "by_stratum": strata,
            "by_category": dict(Counter((t.meta.get("category") or "?") for t in tasks).most_common(8)),
            "new_event_tasks": sum(event in new_events for event in task_events),
            "new_events": len(new_events),
        }
        if split.name != "dev":
            fam = Counter(heur.propose(build_context(w, t), 1)[0].spec["family"] for t in tasks)
            rec["modes"]["masked"]["by_heuristic_family"] = dict(fam)
        manifest["files"][os.path.basename(path)] = {"sha256": sha256(path), "rows": len(tasks)}
        print(f"{split.name:5} masked {len(tasks):5}/{n:<5} events {len(events):4}  "
              f"{strata}  [{time.time() - t0:.0f}s]", flush=True)
        events_by_split[split.name] = events
        rec["events_any_mode"] = len(events)
        manifest["splits"].append(rec)
    names = [s.name for s in SPLITS_V1]
    manifest["event_overlap"] = {f"{a}&{b}": len(events_by_split[a] & events_by_split[b])
                                 for i, a in enumerate(names) for b in names[i + 1:]}
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest["event_overlap"]), f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
