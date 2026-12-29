"""Tasks, contexts, clue labels and forecasts of one snapshot (the cohort's masked task at horizon 7 days).

The target's own price is hidden from every arm (``masked``), exactly as in the confirmation; the snapshot keeps it, and
it is the no-change reference (P0) and the starting point the t+7 price is compared with later. A pair (target, candidate)
leaves the context as an answer key if the structural rules (Kalshi) or Haiku call it EQUIVALENT or BOUND (D-60); UNRELATED
pairs are not shown; only CLUE pairs reach HP and V12 (D-64b). Labels come from the PR 5 labeller (labels-v1 compact).
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from ..confirm import batching, frozen, runner
from ..confirm.contexts import heuristic_v12
from ..data.models import from_ts
from ..forecaster import kalshi_structure as ks
from ..forecaster.executor import Executor
from ..forecaster.policies import HeuristicPolicy
from ..forecaster.tasks import ForecastTask, TaskBuilder, build_context
from . import HORIZON_DAYS, arms as arms_mod, db
from .liveworld import LiveWorld

K, HIDE_FRAC = 20, 0.25
LABELS_DIR = Path(__file__).resolve().parents[3] / "scripts" / "kalshi_confirm" / "labels"
KEY = ("EQUIVALENT", "BOUND")


def _hide_draw(seed, task_id: str) -> float:
    return random.Random(f"{seed}|hide|{task_id}").random()


def build_worlds(rows: list, as_of: int) -> dict:
    return {v: LiveWorld(rows, as_of, v) for v in sorted({r["venue"] for r in rows})}


def make_task(world: LiveWorld, builder: TaskBuilder, target: dict, as_of: int, seed) -> tuple:
    """(task, context, kept [{id, same_event, similarity, price}], removed [{id, label, why}])."""
    mid = target["market_id"]
    stratum, sibs, meta = builder._classify(mid, as_of)
    task_id = f"live:{mid}:{from_ts(as_of)[:10]}:h{HORIZON_DAYS}"
    hidden: list = []
    if sibs and _hide_draw(seed, task_id) < HIDE_FRAC:
        stratum, hidden, meta = "hidden-event", sorted(sibs), {"hidden_stratum": stratum}
    if "ladder_siblings" in meta:
        meta["ladder_siblings"] = sorted(meta["ladder_siblings"])
    meta.update(event=world.markets[mid].series, category=world.markets[mid].category,
                deadline=target.get("deadline"), deadline_source=target.get("deadline_source"))
    task = ForecastTask(task_id, mid, as_of, float(HORIZON_DAYS), "masked", stratum, hidden, None, meta)
    ctx = build_context(world, task, k=K)
    kept, removed = [], []
    for c in ctx.candidates:
        label, why = ks.label(world, mid, c.market_id, as_of) if world.venue == "kalshi" else (None, "")
        if label is None:
            kept.append({"id": c.market_id, "same_event": c.same_event, "similarity": c.similarity, "price": c.price})
        else:
            removed.append({"id": c.market_id, "label": label, "why": why})
    return task, ctx, kept, removed


def build_all(worlds: dict, targets: list, as_of: int, seed) -> dict:
    """{market_id: {task, ctx, kept, removed}} for every target."""
    builders = {v: TaskBuilder(w, seed=int(seed)) for v, w in worlds.items()}
    out = {}
    for t in targets:
        task, ctx, kept, removed = make_task(worlds[t["venue"]], builders[t["venue"]], t, as_of, seed)
        out[t["market_id"]] = {"task": task, "ctx": ctx, "kept": kept, "removed": removed}
    return out


# ------------------------------------------------------------------ labelling
def _engine():
    if str(LABELS_DIR) not in sys.path:
        sys.path.insert(0, str(LABELS_DIR))
    import label_engine as eng  # noqa: PLC0415
    return eng


def label_pairs(built: dict, worlds: dict, as_of: int, run_dir: Path, call_fn: Optional[Callable] = None,
                say=print, sleep=None) -> dict:
    """Label every kept (target, candidate) pair with the frozen labeller; resumable (``labels.jsonl``).
    Returns {(target, candidate): row}. ``call_fn(prompt, cwd)`` defaults to the Claude CLI."""
    eng = _engine()
    pairs = [(mid, c["id"], as_of, c["same_event"]) for mid, b in built.items() for c in b["kept"]]
    world_of = lambda market_id: worlds["kalshi" if market_id.startswith("kalshi:") else "polymarket"]  # noqa: E731
    groups = eng.ordered_groups(pairs, lambda mid, t: eng.market_text(world_of(mid), mid, t))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    job = eng.Job(tag="live", variant="large-compact-73t-high", groups=groups, labels=str(run_dir / "labels.jsonl"),
                  attempts=str(run_dir / "label_attempts.jsonl"), progress=str(run_dir / "label_progress.json"),
                  per_call=73, effort="high", ratio=0.4213480764175662)
    kw = {"say": say}
    if call_fn is not None:
        kw["call_fn"] = call_fn
    if sleep is not None:
        kw["sleep"] = sleep
    left = eng.Engine(job, **kw).run()
    rows = {(r["target_id"], r["candidate_id"]): r for r in eng.read_rows(job.labels)}
    return {"left": left, "rows": rows, "pairs": len(pairs), "groups": len(groups)}


def clue_table(built: dict, labels: dict, snapshot_id: str) -> list:
    """Rows for the ``clues`` table: one per context candidate, with the status it ended in."""
    out = []
    for mid, b in built.items():
        for r in b["removed"]:
            out.append((snapshot_id, mid, r["id"], None, None, None, "KEY_RULES", None, f"rules:{r['label']}"))
        for c in b["kept"]:
            row = labels.get((mid, c["id"]))
            status = {"EQUIVALENT": "KEY_HAIKU", "BOUND": "KEY_HAIKU", "CLUE": "CLUE", "UNRELATED": "UNRELATED",
                      "INVALID": "UNLABELLED"}.get(row["label"] if row else None, "UNLABELLED")
            out.append((snapshot_id, mid, c["id"], int(bool(c["same_event"])), c["similarity"], c["price"], status,
                        None if not row or row.get("strength") is None else str(row["strength"]),
                        f"haiku:{row['label']}" if row else "haiku:none"))
    return out


# ------------------------------------------------------------------ forecasts
def clue_rows(built: dict, worlds: dict, labels: dict, as_of: int) -> dict:
    """{market_id: row} for the arms: the target's question, the as-of date and the clue-only context. Targets without a
    complete label set are absent (their pairs are not all known)."""
    rows = {}
    for mid, b in built.items():
        keep = b["kept"]
        got = [labels.get((mid, c["id"])) for c in keep]
        if any(g is None for g in got):
            continue
        clues, shown = [], set()
        for c, g in zip(keep, got):
            if g["label"] == "CLUE":
                w = worlds["kalshi" if c["id"].startswith("kalshi:") else "polymarket"]
                clues.append({"id": c["id"], "question": w.markets[c["id"]].title, "price": c["price"],
                              "strength": g.get("strength")})
                shown.add(c["id"])
        rows[mid] = {"target_id": mid, "question": b["ctx"].target_title, "as_of_date": from_ts(as_of)[:10],
                     "stratum": b["task"].stratum, "clues": clues, "shown": shown}
    return rows


def v12_predictions(built: dict, worlds: dict, rows: dict) -> dict:
    """{market_id: (p, fallback)}: heuristic v1.2 on the clue-only context, as ``confirm.contexts.build_rows``."""
    policy = HeuristicPolicy(version="v1.2")
    execs = {v: Executor(w) for v, w in worlds.items()}
    out = {}
    for mid, row in rows.items():
        b = built[mid]
        venue = "kalshi" if mid.startswith("kalshi:") else "polymarket"
        ctx = replace(b["ctx"], candidates=[c for c in b["ctx"].candidates if c.market_id in row["shown"]])
        p, fb = heuristic_v12(worlds[venue], execs[venue], policy, b["task"], ctx)
        out[mid] = (float(p), bool(fb))
    return out


def llm_run(rows: dict, base: dict, arms: tuple, run_dir: Path, call, config: dict, seed: int, say=print,
            sleep=None) -> dict:
    """Run HP/HP0 on ``rows`` through the frozen runner (resumable). Returns {arm: {market_id: {p, fallback, ...}}}.
    One snapshot's tasks share an as-of, so no call can hold a task whose answer another shows (no conflicts)."""
    ids = sorted(rows)
    tasks = {t: {"target_id": t, "as_of": 0} for t in ids}
    none = {t: set() for t in ids}
    schedule = batching.plan({a: (ids, none) for a in arms}, seed)
    batching.check(schedule, tasks, {a: none for a in arms})
    b_by = {t: base[t] for t in ids}
    messages = {(a, t): frozen.task_message(a, {"question": rows[t]["question"], "as_of_date": rows[t]["as_of_date"],
                                                "clues": rows[t]["clues"]}, b_by[t]) for a in arms for t in ids}
    run_dir = Path(run_dir)
    kw = {"sleep": sleep} if sleep is not None else {}
    r = runner.Runner(schedule, messages, b_by, call, journal=run_dir / "hp_attempts.jsonl",
                      progress=run_dir / "hp_progress.json", done=run_dir / "hp_done.json",
                      predictions=run_dir / "hp_predictions.json", config=config, say=say, **kw)
    try:
        r.run()
    except runner.Stop as s:
        if s.code != 0:
            raise
    preds = json.loads((run_dir / "hp_predictions.json").read_text(encoding="utf-8"))["arms"]
    return {a: preds[a] for a in arms}
