"""Row format, split windows and the loader guards of the distillation dataset (docs/build/DISTILL_PLAN.md, section 2).

One JSON row per task::

    task_id, split ("train" | "tune"), event_id, stratum, as_of ("YYYY-MM-DD", UTC midnight), prompt (the user
    message), target_source ("realised_t7" | "teacher:<model>" | null), target_p (float | null), b (stratum B),
    category, v12_p (heuristic v1.2 on the same clue-only context, as-of information only; optional)

The system prompt is :data:`implied.confirm.frozen.SYSTEM` and is not stored in the row. TUNE rows carry no realised
value; the truth of a TUNE task is joined at evaluation time through the scorer and never stored here.

:func:`check_rows` is the loader guard: it refuses a TUNE row with a realised target, a TRAIN row without a target,
an excluded event or market (D-54, via :mod:`implied.forecaster.exclusions`), a sports row (D-48), a task whose as-of
or truth date is outside its split window or on or after 2026-12-01 (D-49), a duplicated task id, and a TRAIN event
that also has TUNE tasks.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

from implied.confirm import frozen
from implied.forecaster import exclusions
from implied.forecaster.splits import SPORTS

__all__ = ["WINDOWS", "SEAL_DATE", "HORIZON_DAYS", "TARGET_SOURCES", "RowError", "MAX_CLUES", "QUESTION_CHARS",
           "TARGET_CHARS", "cap_context", "make_prompt", "make_row", "check_rows", "load_rows", "write_rows",
           "rows_sha256", "event_folds", "split_window_ok", "teacher_source", "SYSTEM", "q0_prompt", "q0_rows",
           "concat_rows", "venue", "shown_clue_order"]

SYSTEM = frozen.SYSTEM
HORIZON_DAYS = 7
SEAL_DATE = date(2026, 12, 1)  # D-49: nothing on or after this date, as-of or truth
# split -> (first as-of, last as-of, last truth date). TRAIN follows D-32's train window; TUNE is the cohort window.
WINDOWS = {"train": (date(2025, 7, 1), date(2026, 8, 24), date(2026, 8, 31)),
           "tune": (date(2026, 9, 1), date(2026, 11, 23), date(2026, 11, 30))}
TARGET_SOURCES = ("realised_t7",)
REQUIRED = ("task_id", "split", "event_id", "stratum", "as_of", "prompt", "target_source", "target_p", "b")
STRATA = ("ladder", "siblings", "isolated", "hidden-event")
_SPORTS = {s.lower() for s in SPORTS}

# Context caps (proposal, docs/build/DISTILL_PLAN.md section 4). They are applied by the same function to TRAIN, TUNE
# and to the test prompts, and use no tokenizer, so a row's prompt never depends on the model.
MAX_CLUES = 40
QUESTION_CHARS = 160  # one clue's question
TARGET_CHARS = 300  # the target question


class RowError(ValueError):
    """A dataset row or file breaks a loader guard. Never catch it and continue."""


def teacher_source(model: str) -> str:
    return f"teacher:{model}"


def _cut(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def shown_clue_order(row: dict) -> list:
    """Indices into ``row["clues"]`` of the clues a prompt shows, in the order shown: at most ``MAX_CLUES``, strongest
    first, ties in stored order. The one definition used by :func:`cap_context` and by the D-74 rule
    (:mod:`implied.distill.d74`), so the rule sees exactly the clues the prompt shows."""
    return sorted(range(len(row["clues"])), key=lambda i: (-float(row["clues"][i]["strength"]), i))[:MAX_CLUES]


def cap_context(row: dict) -> dict:
    """The context a prompt shows: at most ``MAX_CLUES`` clues, strongest first (ties keep the stored nearest-first
    order), each question cut to ``QUESTION_CHARS``; the target question cut to ``TARGET_CHARS``. The clue order shown
    is the strength order. Nothing else changes. Pure and deterministic."""
    order = shown_clue_order(row)
    clues = [{"question": _cut(row["clues"][i]["question"], QUESTION_CHARS), "price": row["clues"][i]["price"],
              "strength": row["clues"][i]["strength"]} for i in order]
    return dict(row, clues=clues, question=_cut(row["question"], TARGET_CHARS))


def make_prompt(row: dict, b: float, arm: str = "HP") -> str:
    """The user message of one task: the frozen HP format (``frozen.task_message``) on the capped context."""
    return frozen.task_message(arm, cap_context(row), b)


def q0_prompt(prompt: str) -> str:
    """The Q0 form of an HP user message (D-73 item 1): the same message with ``"clues":[]`` and nothing else changed.
    It equals ``make_prompt(dict(ctx, clues=[]), b)`` (``qwen_test.cohort.q0_message``) for the context the HP message
    was built from: the reference block is kept verbatim and the payload is re-serialised as ``frozen.make_prompt`` does
    (compact JSON, key order kept). A message without a ``clues`` key (an HP0 message) is refused."""
    block, sep, payload = str(prompt).rpartition("\n\n")  # the compact-JSON payload never holds a raw newline
    try:
        d = json.loads(payload) if sep else None
    except ValueError:
        d = None
    if not isinstance(d, dict) or "clues" not in d:
        raise RowError("not an HP message (reference block, blank line, JSON payload with a clues key)")
    d["clues"] = []
    return f"{block}\n\n{json.dumps(d, ensure_ascii=False, separators=(',', ':'))}"


def q0_rows(rows: Sequence[dict]) -> list:
    """The same rows (same task ids, b and targets) with every prompt in its Q0 form."""
    return [dict(r, prompt=q0_prompt(r["prompt"])) for r in rows]


def venue(row: dict) -> str:
    """Kalshi dataset rows carry no ``venue`` field (Prompt 30); Polymarket rows carry ``"venue": "polymarket"``."""
    return row.get("venue") or "kalshi"


def concat_rows(kalshi_rows: Sequence[dict], pm_rows: Sequence[dict], where: str = "kalshi+polymarket") -> list:
    """Kalshi rows (TRAIN and TUNE) followed by Polymarket TRAIN rows (candidates C3/C5), through the loader guard.

    Refuses a Polymarket row that is not a TRAIN row with a realised target, a Kalshi file holding Polymarket rows, and
    an event id used by both venues; then :func:`check_rows` runs on the whole concatenation (duplicate task ids,
    windows and seal, TRAIN/TUNE event-disjointness across both venues, D-54 events and market ids in every prompt).
    Each row keeps its own ``b`` (Polymarket rows: the v1.2 Polymarket B, D-73 item 10)."""
    bad = [r["task_id"] for r in kalshi_rows if venue(r) != "kalshi"]
    if bad:
        raise RowError(f"{where}: the Kalshi file holds non-Kalshi rows, for example {bad[:3]}")
    for r in pm_rows:
        if venue(r) != "polymarket":
            raise RowError(f"{where}: {r.get('task_id')}: a Polymarket row needs \"venue\": \"polymarket\"")
        if r.get("split") != "train" or r.get("target_source") != "realised_t7":
            raise RowError(f"{where}: {r.get('task_id')}: only Polymarket TRAIN rows with a realised target are used")
    both = sorted({r["event_id"] for r in kalshi_rows} & {r["event_id"] for r in pm_rows})
    if both:
        raise RowError(f"{where}: {len(both)} event id(s) used by both venues, for example {both[:3]}")
    rows = list(kalshi_rows) + list(pm_rows)
    check_rows(rows, where, require_targets=True)
    return rows


def make_row(ctx_row: dict, split: str, b: float, target_source: Optional[str] = None,
             target_p: Optional[float] = None) -> dict:
    """A dataset row from one ``implied.confirm.contexts.build_rows`` row (as-of information only)."""
    out = {"task_id": ctx_row["task_id"], "split": split, "event_id": ctx_row["event"], "stratum": ctx_row["stratum"],
           "as_of": ctx_row["as_of_date"], "prompt": make_prompt(ctx_row, b), "target_source": target_source,
           "target_p": None if target_p is None else float(target_p), "b": float(b),
           "category": ctx_row.get("category")}
    if ctx_row.get("v") is not None:
        out["v12_p"] = float(ctx_row["v"]["p"])
    return out


def split_window_ok(split: str, as_of: str) -> Optional[str]:
    """None when ``as_of`` and as-of + 7 d lie inside the split's window and before the seal, else the reason."""
    if split not in WINDOWS:
        return f"unknown split {split!r}"
    try:
        d = date.fromisoformat(as_of)
    except (TypeError, ValueError):
        return f"as_of {as_of!r} is not an ISO date"
    lo, hi, truth_by = WINDOWS[split]
    if d >= SEAL_DATE or d + timedelta(days=HORIZON_DAYS) >= SEAL_DATE:
        return f"as_of {as_of} or its truth date is on or after {SEAL_DATE} (D-49)"
    if not lo <= d <= hi or d + timedelta(days=HORIZON_DAYS) > truth_by:
        return f"as_of {as_of} is outside the {split} window {lo}..{hi} (truth by {truth_by})"
    return None


def check_rows(rows: Sequence[dict], where: str = "distill dataset", *, require_targets: bool = True) -> None:
    """The loader guard. Raises :class:`RowError` (or ``ExcludedEventError``) on the first broken rule."""
    seen: set = set()
    events: dict = defaultdict(set)
    for r in rows:
        tid = r.get("task_id")
        miss = [k for k in REQUIRED if k not in r]
        if miss:
            raise RowError(f"{where}: {tid}: missing fields {miss}")
        if tid in seen:
            raise RowError(f"{where}: duplicate task_id {tid}")
        seen.add(tid)
        why = split_window_ok(r["split"], r["as_of"])
        if why:
            raise RowError(f"{where}: {tid}: {why}")
        if r["stratum"] not in STRATA:
            raise RowError(f"{where}: {tid}: unknown stratum {r['stratum']!r}")
        if not 0.0 < r["b"] < 1.0:
            raise RowError(f"{where}: {tid}: b {r['b']} is not in (0, 1)")
        if str(r.get("category") or "").lower() in _SPORTS:
            raise RowError(f"{where}: {tid}: sports category {r['category']!r} (D-48)")
        src, p = r["target_source"], r["target_p"]
        if r["split"] == "tune":
            if src == "realised_t7":
                raise RowError(f"{where}: {tid}: a TUNE row carries a realised target")
            if p is not None and not str(src or "").startswith("teacher:"):
                raise RowError(f"{where}: {tid}: a TUNE row carries a target_p that is not a teacher forecast")
        elif require_targets and (src is None or p is None):
            raise RowError(f"{where}: {tid}: a TRAIN row has no target")
        if src is not None and not (src in TARGET_SOURCES or (src.startswith("teacher:") and len(src) > 8)):
            raise RowError(f"{where}: {tid}: unknown target_source {src!r}")
        if (src is None) != (p is None):
            raise RowError(f"{where}: {tid}: target_source and target_p must be given together")
        if p is not None and not 0.0 <= p <= 1.0:
            raise RowError(f"{where}: {tid}: target_p {p} is not in [0, 1]")
        events[r["event_id"]].add(r["split"])
    both = sorted(e for e, s in events.items() if len(s) > 1)
    if both:
        raise RowError(f"{where}: {len(both)} event(s) in both TRAIN and TUNE, for example {both[:3]}")
    # D-54 / D-56: events and every market id written anywhere in a row (prompt included)
    exclusions.check_rows([dict(r, event=r["event_id"]) for r in rows], where)


def rows_sha256(rows: Iterable[dict]) -> str:
    """SHA-256 of the canonical JSONL serialisation (what :func:`write_rows` writes)."""
    h = hashlib.sha256()
    for r in rows:
        h.update(_line(r).encode("utf-8"))
    return h.hexdigest()


def _line(r: dict) -> str:
    return json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def write_rows(rows: Sequence[dict], path) -> str:
    """Write the rows (LF, sorted keys) after the guard; return the file's SHA-256."""
    check_rows(rows, f"write_rows({path})", require_targets=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(_line(r))
    return rows_sha256(rows)


def load_rows(path, *, split: Optional[str] = None, require_targets: bool = True) -> list:
    """Read a dataset file and apply the guard. ``split`` restricts to one split (and refuses a file with others)."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    check_rows(rows, str(path), require_targets=require_targets)
    if split is not None and any(r["split"] != split for r in rows):
        raise RowError(f"{path}: expected only {split} rows")
    return rows


def event_folds(rows: Sequence[dict], k: int, seed: int) -> dict:
    """{event_id: fold in 0..k-1}: whole events are assigned, shuffled with ``seed``, so no event is split across folds.
    Out-of-fold predictions for the shrink fit train on k-1 folds and predict the held-out one."""
    if k < 2:
        raise ValueError("need at least 2 folds")
    events = sorted({r["event_id"] for r in rows})
    random.Random(seed).shuffle(events)
    return {e: i % k for i, e in enumerate(events)}
