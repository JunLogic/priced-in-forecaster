"""Load one as-of window of kalshi.db into a World and report time and peak memory (read-only, no network).

    python scripts/kalshi_confirm/measure_world.py --window 2026-10-01 2026-10-31 [--tasks 50]

Needs psutil. Run it in a fresh process: the peaks are for the whole process, Python and libraries included.
"""

from __future__ import annotations

import argparse
import json
import time

import psutil

from implied.data.kalshi_world import load_kalshi_world
from implied.data.models import to_ts
from implied.forecaster.tasks import TaskBuilder, build_context

DEFAULT_DB = r"E:\priced-in-pc\kalshi.db"
GIB = 2**30


def peaks() -> dict:
    m = psutil.Process().memory_info()
    if hasattr(m, "peak_wset"):  # Windows: peak resident set and peak commit (what could spill to the page file)
        return {"peak_rss_gib": round(m.peak_wset / GIB, 3), "peak_commit_gib": round(m.peak_pagefile / GIB, 3)}
    import resource

    return {"peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--window", nargs=2, default=("2026-10-01", "2026-10-31"), metavar=("FIRST", "LAST"))
    ap.add_argument("--tasks", type=int, default=0, help="also build this many masked tasks and their contexts")
    args = ap.parse_args()
    out = {"window": list(args.window), "before_load": peaks()}
    t = time.perf_counter()
    world = load_kalshi_world(args.db, window=tuple(args.window))
    out.update(load_seconds=round(time.perf_counter() - t, 1), after_load=peaks(), load_report=world.load_report)
    if args.tasks:
        t = time.perf_counter()
        first, last = (to_ts(v) for v in args.window)
        tasks = TaskBuilder(world, seed=20261205).build(args.tasks, start=first, end=last + 7 * 86400,
                                                       whole_days=True, allow_excluded=True)  # measurement
        sizes = [len(build_context(world, task, k=20).candidates) for task in tasks]
        out["interface_smoke"] = {"tasks": len(tasks), "min_candidates": min(sizes), "max_candidates": max(sizes),
                                  "seconds": round(time.perf_counter() - t, 1), **peaks()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
