"""The call schedule and prompts of the confirmation, from ``contexts.json`` and ``b_fit.json`` (no model, no truth)."""

from __future__ import annotations

import json
from pathlib import Path

from . import batching, frozen

BATCH_SEED = 20261205  # the cohort seed; one RNG for both arms, HP first


def load_inputs(contexts_path, b_path):
    contexts = json.loads(Path(contexts_path).read_text(encoding="utf-8"))
    b = json.loads(Path(b_path).read_text(encoding="utf-8"))["b"]
    return contexts["rows"], b


def build(rows: dict, b: dict, seed: int = BATCH_SEED):
    """(schedule, messages, base, conflicts). HP's conflicts come from the clues it shows; HP0 shows none."""
    ids = sorted(rows)
    tasks = {t: {"target_id": rows[t]["target_id"], "as_of": rows[t]["as_of"]} for t in ids}
    shown = {t: {c["id"] for c in rows[t]["clues"]} for t in ids}
    conflict_hp = batching.conflicts(tasks, shown)
    conflict_hp0 = {t: set() for t in ids}
    schedule = batching.plan({"HP": (ids, conflict_hp), "HP0": (ids, conflict_hp0)}, seed)
    batching.check(schedule, tasks, {"HP": conflict_hp, "HP0": conflict_hp0})
    messages = {(arm, t): frozen.task_message(arm, rows[t], b[rows[t]["stratum"]]) for arm in frozen.ARMS for t in ids}
    base = {t: b[rows[t]["stratum"]] for t in ids}
    return schedule, messages, base, {"HP": conflict_hp, "HP0": conflict_hp0}


def prompts_of(schedule: list, messages: dict) -> list:
    """[(arm, prompt text)] of the first call of every batch."""
    return [(arm, frozen.batch_prompt([(k, messages[arm, t]) for k, t in zip(frozen.keys_for(len(ids)), ids)]))
            for arm, ids in schedule]
