"""Shared helpers for the G3 feasibility checks (DESCRIPTIVE, not a gate).

* The train window and task file come from ``forecaster.splits`` (D-32); nothing here redefines them.
  Only ``train_masked.jsonl`` is opened. Val, dev and anything after the train window are not read.
* Every price read in the backtest code goes through :class:`AsOfReader`, which asserts ``t <= as_of`` and
  then calls ``forecaster.world.View.price`` (which also raises ``LeakError`` on hidden markets and future
  times). ``LeakError`` is never caught.
* ``pm.db`` is opened read-only and its SHA-256 is checked before and after each script.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Iterable, Optional

from implied.forecaster.splits import SPLITS_V1, TRAIN_V1_TASKS_DIR, check_usable
from implied.forecaster.tasks import ForecastTask, load_tasks
from implied.forecaster.world import DAY, View

PM_DB_SHA256 = "1add9857231e88d4a045a86ad362a73c11d434c39d2d476ed58e62aea8be8bf5"
TRAIN = next(s for s in SPLITS_V1 if s.name == "train")
TRAIN_TASKS = os.path.join(TRAIN_V1_TASKS_DIR, "train_masked.jsonl")
OUT_DIR = os.path.join("eval", "feasibility")  # committed aggregates
RUN_DIR = os.path.join("runs", "feasibility")  # git-ignored per-task records, LLM cache
DESCRIPTIVE = "DESCRIPTIVE ONLY, not a gate. Train window only (D-32); val/dev/Nov/Dec not opened."


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_db(path: str, when: str) -> str:
    """Stop the script if pm.db is not the registered snapshot."""
    got = sha256(path)
    print(f"pm.db SHA-256 ({when}): {got.upper()}", flush=True)
    if got.lower() != PM_DB_SHA256:
        print(f"STOP: pm.db hash {got} != {PM_DB_SHA256}", flush=True)
        sys.exit(3)
    return got


def in_train(task: ForecastTask) -> bool:
    return TRAIN.start_ts <= task.as_of and task.eval_time <= TRAIN.end_ts


def load_train_tasks(path: str = TRAIN_TASKS) -> list[ForecastTask]:
    """Train tasks only; refuses a file that holds any task outside the train window."""
    check_usable("train")
    if os.path.basename(path) != "train_masked.jsonl":
        raise ValueError(f"only the train task file may be opened here, got {path}")
    tasks = load_tasks(path)
    bad = [t.task_id for t in tasks if not in_train(t)]
    if bad:
        raise ValueError(f"{len(bad)} tasks outside the train window, e.g. {bad[:3]}")
    return tasks


class AsOfReader:
    """The only price access in the backtest code: asserts t <= as_of, then reads through ``View``.

    ``visible`` mirrors ``View.price``'s hidden-market rule without reading a price (tests check that it agrees
    with ``View``); a market that is not visible is never read.
    """

    def __init__(self, view: View):
        self.view = view
        self.as_of = int(view.as_of)
        self.n_reads = 0
        self.max_t = None

    def visible(self, market_id: str) -> bool:
        v = self.view
        return market_id not in v.hidden and not (market_id == v.target_id and not v.target_visible)

    def price(self, market_id: str, t: int) -> Optional[float]:
        t = int(t)
        assert t <= self.as_of, f"backtest read of {market_id} at {t} > as_of {self.as_of}"
        p = self.view.price(market_id, t)  # LeakError on hidden or future reads: never caught
        self.n_reads += 1
        self.max_t = t if self.max_t is None else max(self.max_t, t)
        return p

    def visible_days(self, market_id: str, days: Iterable[int]) -> list[bool]:
        return [self.price(market_id, s) is not None for s in days]


def day_grid(lo: int, hi: int) -> list[int]:
    """UTC midnights s with lo <= s <= hi (inclusive)."""
    lo = int(lo) + (-int(lo)) % DAY
    return list(range(lo, int(hi) + 1, DAY)) if hi >= lo else []


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=False, default=str)
        f.write("\n")
