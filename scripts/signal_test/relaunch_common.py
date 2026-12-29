"""Shared file and cohort helpers for the two new signal workers."""

from __future__ import annotations

import csv
import json
import random
from contextlib import contextmanager

from implied.forecaster.tasks import build_context

from .baselines import K, OUT, ROOT, SEED, load_train, open_world, sha256
from .full_run import CUTOFF, Job
from .think_common import RUN, SCOPE, git


def frozen(path):
    commit = git("log", "-1", "--format=%H", "--", path)
    if not commit or git("diff-tree", "--no-commit-id", "--name-only", "-r", commit) != path:
        raise ValueError(f"{path} must be committed separately before model calls")
    if git("diff", commit, "--", path):
        raise ValueError(f"{path} differs from its freeze commit")
    return commit


@contextmanager
def lock(name):
    import msvcrt

    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / name).open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def write_new_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def pre_jobs(n):
    path = OUT / "per_task.csv"
    manifest = json.loads((OUT / "baselines.json").read_text(encoding="utf-8"))
    if sha256(path) != manifest["per_task_sha256"]:
        raise ValueError("baseline file differs from its verified manifest")
    with path.open(encoding="utf-8", newline="") as source:
        rows = sorted((r for r in csv.DictReader(source) if r["as_of"] < CUTOFF), key=lambda r: r["task_id"])
    if len(rows) != 214:
        raise ValueError("the pre-cohort pool must contain 214 train tasks")
    tasks = {t.task_id: t for t in load_train(allow_excluded=True)}  # scoring only (D-56)
    world = open_world()
    try:
        jobs = []
        for row in random.Random(SEED).sample(rows, n):
            task = tasks[row["task_id"]]
            context = build_context(world, task, k=K)
            if task.target_visible or context.as_of != row["as_of"]:
                raise ValueError("timing/smoke context differs from the frozen train task")
            candidates = {c.market_id: c for c in context.candidates}
            clues = [{"question": candidates[mid].title, "price": candidates[mid].price, "strength": strength}
                     for mid, strength in json.loads(row["clues"])]
            jobs.append(Job(row, context.target_title, None, clues))
        return jobs
    finally:
        world.store.conn.close()
