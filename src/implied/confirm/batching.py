"""Seeded batch assignment under the D-64d constraint.

No call may hold two tasks where one task's target is shown in the other's context at or after its truth date: the
model would see the other task's answer (a price at or after as-of + 7 d). ``conflicts`` finds such pairs from the
contexts the arm actually shows (HP: its clues; HP0 shows none, so it has no conflict). ``assign`` shuffles the sorted
task ids with the seeded RNG, then places each into the first batch of at most ``size`` that holds no conflicting task;
a task that fits in none of the ``ceil(n / size)`` batches runs alone (one task per call).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from itertools import zip_longest

DAY = 86400
HORIZON_DAYS = 7


def conflicts(tasks: dict, shown: dict) -> dict:
    """``tasks``: {task_id: {"target_id", "as_of"}}; ``shown``: {task_id: set of market ids in its context}.
    Returns {task_id: set of conflicting task ids} (symmetric)."""
    holders = defaultdict(list)  # market id -> tasks whose context shows it
    for tid, ids in shown.items():
        for mid in ids:
            holders[mid].append(tid)
    out = {tid: set() for tid in tasks}
    for a, ta in tasks.items():
        truth_date = ta["as_of"] + HORIZON_DAYS * DAY
        for b in holders.get(ta["target_id"], ()):
            if b != a and tasks[b]["as_of"] >= truth_date:
                out[a].add(b)
                out[b].add(a)
    return out


def assign(task_ids, conflict: dict, rng: random.Random, size: int = 20):
    """(batches, solo): lists of task-id lists. ``rng`` is consumed by one shuffle."""
    order = sorted(task_ids)
    rng.shuffle(order)
    batches = [[] for _ in range(math.ceil(len(order) / size))]
    solo = []
    for tid in order:
        bad = conflict.get(tid, set())
        for batch in batches:
            if len(batch) < size and not any(x in bad for x in batch):
                batch.append(tid)
                break
        else:
            solo.append([tid])
    return [b for b in batches if b], solo


def plan(arms: dict, seed: int, size: int = 20) -> list:
    """The call schedule: [(arm, [task ids])]. ``arms``: {arm: (task ids, conflicts)}. One RNG, arms in the given
    order; the arms' batches alternate, then any leftover calls follow."""
    rng = random.Random(seed)
    per_arm = []
    for arm, (ids, conflict) in arms.items():
        batches, solo = assign(ids, conflict, rng, size)
        per_arm.append([(arm, b) for b in batches + solo])
    return [x for row in zip_longest(*per_arm) for x in row if x is not None]


def check(schedule: list, tasks: dict, conflict_by_arm: dict, size: int = 20) -> None:
    """Raises if a call is too large, holds a conflict, repeats a task, or an arm misses a task."""
    seen = defaultdict(set)
    for arm, batch in schedule:
        if len(batch) > size:
            raise ValueError(f"{arm}: a call has {len(batch)} tasks")
        for a in batch:
            if seen[arm] & {a}:
                raise ValueError(f"{arm}: {a} appears twice")
            if conflict_by_arm[arm].get(a, set()) & set(batch):
                raise ValueError(f"{arm}: {a} shares a call with a task whose answer its context shows")
        seen[arm].update(batch)
    for arm, c in conflict_by_arm.items():
        if seen[arm] != set(tasks):
            raise ValueError(f"{arm}: schedule does not cover the tasks exactly")
