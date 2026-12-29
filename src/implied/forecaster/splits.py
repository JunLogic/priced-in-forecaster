"""Approved date splits for the first forecaster training run (train-v1, D-32).

Every split is a window of as-of dates. A task's truth time (as_of + h) must fall inside the same
window, so a split's labels never reach into the next one. Consecutive windows are separated by
at least ``MIN_GAP_DAYS`` unused UTC dates between one split's last truth date and the next
split's first as-of date.

Evaluation dates must be after the model cutoff. Training dates may be earlier. This run's
task files end in October. The forecaster's held-out test moves to the G3 December window.

``dev`` is RESERVED: nothing is scored on it until a pre-registration says so. Code that loads
tasks for training or selection must call :func:`check_usable`.

``g3`` (the December 2026 held-out window, seed 404; docs/build/G3_PREREG_DRAFT.md §4.3) is HARD-RESERVED: it is
not in ``SPLITS_V1``, ``check_usable`` refuses it even with ``allow_reserved=True``, and only the code in
``forecaster/g3/`` and ``scripts/g3/`` may import :data:`G3` (a test scans the tree).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..data.models import to_ts

__all__ = ["Split", "SPLITS_V1", "SPLITS_WITH_G3", "G3", "MODEL_CUTOFF", "TASK_DATE_LIMIT", "G3_TASK_DATE_LIMIT",
           "DATE_LIMITS", "MIN_GAP_DAYS", "RESERVED", "HARD_RESERVED", "check_splits", "check_usable", "split_of",
           "SPORTS", "is_sports"]

MODEL_CUTOFF = "2026-01-01"  # first permitted evaluation as-of date for Qwen3
TASK_DATE_LIMIT = "2026-11-01"  # exclusive for train-v1 task files, including their truth dates
G3_TASK_DATE_LIMIT = "2027-01-01"  # exclusive; the G3 window's last truth date is 2026-12-31
MIN_GAP_DAYS = 7
RESERVED = frozenset({"dev", "g3"})
HARD_RESERVED = frozenset({"g3"})  # no override: only forecaster/g3 may use it
TRAIN_V1_TASKS_DIR = "runs/tasks/train_v1_d32"
TRAIN_V1_SFT_DIR = "runs/sft/train_v1_d32"


@dataclass(frozen=True)
class Split:
    name: str
    start: str  # first as-of date (UTC midnight)
    end: str  # last truth date: every task needs as_of + horizon <= end
    seed: int

    @property
    def start_ts(self) -> int:
        return to_ts(self.start)

    @property
    def end_ts(self) -> int:
        return to_ts(self.end)


SPLITS_V1 = (
    Split("train", "2025-07-01", "2026-08-31", seed=101),
    Split("val", "2026-09-08", "2026-09-30", seed=202),
    Split("dev", "2026-10-08", "2026-10-31", seed=303),
)
# The G3 December window (pre-registration §4.3 difference 1): as-of 8-24 Dec, truth by 31 Dec. Split seed 404; the
# builder seed is 10 x split seed = 4040. Kept out of SPLITS_V1 so every train-v1 check and loader stays as it was.
G3 = Split("g3", "2026-12-08", "2026-12-31", seed=404)
SPLITS_WITH_G3 = SPLITS_V1 + (G3,)
DATE_LIMITS = {"g3": G3_TASK_DATE_LIMIT}  # per-split exclusive limits; every other split uses ``date_limit``


def check_splits(splits=SPLITS_V1, cutoff: str = MODEL_CUTOFF, date_limit: str = TASK_DATE_LIMIT,
                 min_gap_days: int = MIN_GAP_DAYS) -> None:
    """Require ordered, gapped windows with post-cutoff evaluation and an exclusive date limit."""
    day = 86400
    prev = None
    for s in splits:
        if s.start_ts >= s.end_ts:
            raise ValueError(f"{s.name}: start {s.start} is not before end {s.end}")
        if s.name != "train" and s.start_ts < to_ts(cutoff):
            raise ValueError(f"{s.name}: starts {s.start}, before the model cutoff {cutoff}")
        limit = DATE_LIMITS.get(s.name, date_limit)
        if s.end_ts >= to_ts(limit):
            raise ValueError(f"{s.name}: ends {s.end}, on or after the task date limit {limit}")
        if prev is not None:
            unused_days = (s.start_ts - prev.end_ts) // day - 1
            if unused_days < min_gap_days:
                raise ValueError(f"{prev.name}->{s.name}: {unused_days} unused days < {min_gap_days}")
        prev = s


def check_usable(name: str, allow_reserved: bool = False) -> None:
    """Refuse a reserved split unless the caller says, explicitly, that a pre-registration allows it.
    ``g3`` is hard-reserved: ``allow_reserved`` does not open it."""
    if name in HARD_RESERVED:
        raise PermissionError(f"split {name!r} is hard-reserved: only forecaster/g3 (the frozen G3 code) may use it")
    if name in RESERVED and not allow_reserved:
        raise PermissionError(f"split {name!r} is reserved: nothing is trained, selected or scored on it")


def split_of(as_of: int, splits=SPLITS_V1):
    for s in splits:
        if s.start_ts <= as_of <= s.end_ts:
            return s
    return None


# Same list as docs/sf_src/run_real_gate.py, which produced the v0.2 non-sports headline results.
SPORTS = frozenset({
    "sports", "esports", "games", "soccer", "nfl (all)", "nfl", "nba", "tennis", "mlb", "atp", "wta", "nhl",
    "fifa world cup", "2026 fifa world cup", "world cup", "league of legends", "counter strike 2", "dota 2",
    "wimbledon", "us open", "ufc", "mma", "cricket", "f1", "formula 1", "golf", "boxing", "ncaa", "epl",
    "premier league", "la liga", "champions league", "serie a", "bundesliga", "valorant", "college football",
    "basketball", "football", "baseball", "hockey", "olympics"})


def is_sports(m) -> bool:
    tags = {str(t).lower() for t in (m.raw or {}).get("tags", [])} | {(m.category or "").lower()}
    return bool(tags & SPORTS)
