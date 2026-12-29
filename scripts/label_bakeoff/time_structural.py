"""Time the two non-LLM contestants on the 500 sampled pairs, and check they reproduce the stored values.

    python scripts/label_bakeoff/time_structural.py
"""

from __future__ import annotations

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules  # noqa: E402
import screen  # noqa: E402
from bake_common import OUT, SAMPLE, check_db, load_train, open_world, read_json, write_json  # noqa: E402


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def main() -> None:
    check_db("before")
    t0 = time.time()
    world = open_world()
    tasks = {t.task_id: t for t in load_train()}
    load_s = time.time() - t0
    sample = read_json(SAMPLE)
    targets = {t["key"]: t for t in sample["targets"]}
    rules_s = screen_s = 0.0
    mismatches = []
    for p in sample["pairs"]:
        task = tasks[targets[p["target"]]["task_id"]]
        a = time.perf_counter()
        lab, why = rules.label(world, task.target_id, p["candidate_id"], task.as_of)
        b = time.perf_counter()
        view = screen.screen_view(world, task, task.target_id)
        x, y = screen.series(view, world.cache.first_ts, task.target_id, p["candidate_id"])
        s = {**screen.correlations(x, y), **screen.engle_granger(x, y)}
        c = time.perf_counter()
        rules_s, screen_s = rules_s + b - a, screen_s + c - b
        if (lab, why) != (p["rules"]["label"], p["rules"]["why"]) or any(not same(s[k], p["screen"][k]) for k in s):
            mismatches.append(p["pair_id"])
    check_db("after")
    n = len(sample["pairs"])
    out = {"pairs": n, "world_load_s": round(load_s, 2), "rules_s": round(rules_s, 3), "screen_s": round(screen_s, 2),
           "screen_hours_per_400k": round(screen_s / n * 400_000 / 3600, 2),
           "rules_minutes_per_400k": round(rules_s / n * 400_000 / 60, 2), "mismatches": mismatches}
    write_json(os.path.join(OUT, "structural_timing.json"), out)
    print(out)


if __name__ == "__main__":
    main()
