"""Shared paths, integrity checks and small I/O helpers for the label bake-off (train data only).

* ``pm.db`` is opened read-only by full path; its SHA-256 is checked before and after every script that opens it.
* Only the registered D-32 train task file is read (by full path, hash checked). Val, dev and December records are
  never opened.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PM_DB = r"E:\priced-in-pc\pm.db"
PM_DB_SHA256 = "1add9857231e88d4a045a86ad362a73c11d434c39d2d476ed58e62aea8be8bf5"
TRAIN_TASKS = r"E:\priced-in-pc\priced-in\runs\tasks\train_v1_d32\train_masked.jsonl"
TRAIN_TASKS_SHA256 = "0056d972058a1585d87f3d5e0219708bab7b82e3509ae5248fd43e8d08fd095f"
OUT = os.path.join(REPO, "eval", "label_bakeoff")  # committed
RUN = os.path.join(REPO, "runs", "label_bakeoff")  # git-ignored checkpoints and logs
SAMPLE = os.path.join(OUT, "sample.json")
RUBRIC = os.path.join(REPO, "scripts", "label_bakeoff", "rubric.txt")

LABELS = ("EQUIVALENT", "BOUND", "CLUE", "UNRELATED")
ANSWER_KEY = ("EQUIVALENT", "BOUND")  # contamination class (conservative; may change later)
SEED = 20261203


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_db(when: str) -> str:
    got = sha256(PM_DB)
    print(f"pm.db SHA-256 ({when}): {got.upper()}", flush=True)
    if got != PM_DB_SHA256:
        sys.exit(f"STOP: pm.db hash {got} != {PM_DB_SHA256}")
    return got


def open_world():
    from implied.data import MarketStore
    from implied.forecaster.world import World

    return World(MarketStore(PM_DB, readonly=True))


def load_train(allow_excluded: bool = False):
    """The registered train tasks, hash-checked; refuses any task outside the train window. Anything fitted on them
    is training (D-54, D-56), so tasks on events kept for evaluation raise; ``allow_excluded=True`` is only for
    reproducing a frozen run or for scoring."""
    from implied.forecaster.exclusions import check_tasks
    from implied.forecaster.splits import SPLITS_V1, check_usable
    from implied.forecaster.tasks import load_tasks

    check_usable("train")
    got = sha256(TRAIN_TASKS)
    if got != TRAIN_TASKS_SHA256:
        sys.exit(f"STOP: train task file hash {got} != {TRAIN_TASKS_SHA256}")
    tasks = load_tasks(TRAIN_TASKS)
    train = next(s for s in SPLITS_V1 if s.name == "train")
    bad = [t.task_id for t in tasks if not (train.start_ts <= t.as_of and t.eval_time <= train.end_ts)]
    if bad:
        raise ValueError(f"{len(bad)} tasks outside the train window")
    if not allow_excluded:
        check_tasks(tasks, "load_train")
    return tasks


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")


def read_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
