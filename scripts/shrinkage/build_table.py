"""Per-task table of the v1.1 heuristic for the shrinkage study (D-45). DESCRIPTIVE tooling, not a gate.

For every task of a registered D-32 task file: rebuild the context exactly as the G1/G2 scorer did
(``build_context(w, t, k=20)``, through ``forecaster.world.View`` as of the task's date), take the v1.1 heuristic's
spec (``HeuristicPolicy()``, no shrink) and its prediction q (the ``Executor``; a failing spec falls back to nearest,
as the scorer does), the frozen v1.2 policy's spec and prediction ``q_v12`` (``HeuristicPolicy("v1.2")``, the real
policy path, re-validated and executed), and record what the shrink rule may condition on:

- ``kind``: the spec type the policy produced: ``ladder`` | ``partition`` | ``copy_within`` (copy of a same-event
  market) | ``copy_cross`` (copy of a market from another event: the cross-event copy) | ``prior``;
- ``sib_mean``: mean as-of price of the visible same-event candidates (None when there are none);
- the stratum label (``ctx.task["stratum"]``, which the policy's Context carries).

The truth y (target price at as_of + 7 d) is stored for scoring only. Train is opened freely (it is the fitting set).
Val and dev are opened ONLY after the shrink is frozen: ``--split val|dev`` refuses unless docs/build/SHRINKAGE.md
records a freeze commit that is an ancestor of HEAD and the frozen config in code matches it.

    python scripts/shrinkage/build_table.py --split train     -> runs/shrinkage/table_train.jsonl (git-ignored)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "train_v1"))
sys.path.insert(0, str(REPO / "scripts" / "posthoc"))

from gpu_common import check_db, sha256_file  # noqa: E402
from posthoc_guardrail import load_event_map, load_records  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster.exclusions import check_context, check_tasks  # noqa: E402
from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.gates import check_tasks_in_split  # noqa: E402
from implied.forecaster.policies import HeuristicPolicy  # noqa: E402
from implied.forecaster.shrinkage import spec_kind  # noqa: E402
from implied.forecaster.splits import TRAIN_V1_TASKS_DIR  # noqa: E402
from implied.forecaster.tasks import build_context, load_tasks  # noqa: E402
from implied.forecaster.world import LeakError, World  # noqa: E402

K = 20  # registered context_k of preset rtx3080-1.7b (G1/G2 scorer)
TASK_SHA256 = {  # runs/tasks/train_v1_d32/manifest.json (D-32 task files)
    "train": "0056d972058a1585d87f3d5e0219708bab7b82e3509ae5248fd43e8d08fd095f",
    "val": "7d82076fd680f9de6a9eda782f7d50ad2a664779f4de81d6fd75e4850f636d18",
    "dev": "04160cf8d9d6e7bbdab1a5d5a284ba573f82aee2a019c02719b65cc596157993"}
SFT_RECORDS = {"val": "runs/g1g2/score_val_sft/records.jsonl", "dev": "runs/g1g2/score_dev_sft_G1/records.jsonl"}
OUT = "runs/shrinkage/table_{split}.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "val", "dev"), required=True)
    a = ap.parse_args()
    if a.split != "train":
        from freeze import assert_frozen  # noqa: PLC0415

        assert_frozen()
    db = str(REPO / "pm.db")
    before = check_db(db)
    t0 = time.perf_counter()
    path = str(REPO / TRAIN_V1_TASKS_DIR / f"{a.split}_masked.jsonl")
    if sha256_file(path) != TASK_SHA256[a.split]:
        raise SystemExit(f"{path} does not match the registered SHA-256")
    tasks = load_tasks(path)
    check_tasks_in_split(tasks, a.split)
    w = World(MarketStore(db, readonly=True))
    if a.split == "train":  # the fitting table (D-54, D-56)
        check_tasks(tasks, "shrinkage fit table", w)
    ex, heur, heur12 = Executor(w), HeuristicPolicy(), HeuristicPolicy("v1.2")
    series = load_event_map(db)
    recs = {r["task_id"]: r for r in load_records(str(REPO / SFT_RECORDS[a.split]))} if a.split in SFT_RECORDS else {}
    rows = []
    for t in tasks:
        ctx = build_context(w, t, k=K)
        if a.split == "train":
            check_context(w, ctx, "shrinkage fit table")
        spec = heur.propose(ctx, 1)[0].spec
        nearest = max(ctx.candidates, key=lambda c: c.similarity) if ctx.candidates else None
        fallback = False
        try:
            q = ex.predict(spec, t)
        except LeakError:
            raise
        except Exception:  # noqa: BLE001 - as the scorer: a failing heuristic spec falls back to nearest
            q, fallback = (nearest.price if nearest else 0.5), True
        kind = spec_kind(spec, ctx)
        spec12 = heur12.propose(ctx, 1)[0].spec  # wrapped and re-validated in the spec language
        try:
            q12 = ex.predict(spec12, t)
        except LeakError:
            raise
        except Exception:  # noqa: BLE001 - same fallback as v1.1
            q12 = nearest.price if nearest else 0.5
        if kind == "copy_cross":  # cross-check the policy-visible flag against event metadata
            tser = series.get(t.target_id)
            if tser is not None and series.get(spec["input"]) == tser:
                raise SystemExit(f"{t.task_id}: copy input marked cross-event but shares the target's series")
        sibs = [c.price for c in ctx.candidates if c.same_event]
        row = {"task_id": t.task_id, "event": t.meta.get("event") or t.target_id, "stratum": t.stratum,
               "y": float(t.truth), "q": float(q), "family": spec["family"], "kind": kind, "fallback": fallback,
               "n_sib": len(sibs), "sib_mean": (sum(sibs) / len(sibs)) if sibs else None,
               "p_nearest": nearest.price if nearest else None, "q_v12": float(q12), "family_v12": spec12["family"]}
        if recs:
            r = recs[t.task_id]
            if r["heuristic_family"] != spec["family"] or not math.isclose(q, r["p_heuristic"], rel_tol=1e-9, abs_tol=1e-12):
                raise SystemExit(f"{t.task_id}: heuristic does not reproduce the scorer's record")
            row["p_sft"] = r["p_model"]
            row["kl_sft"] = r["kl_model"]
            row["kl_heuristic_record"] = r["kl_heuristic"]
        rows.append(row)
    out = REPO / OUT.format(split=a.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    after = check_db(db)
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(json.dumps({"split": a.split, "n": len(rows), "events": len({r["event"] for r in rows}), "kinds": kinds,
                      "fallbacks": sum(r["fallback"] for r in rows), "seconds": round(time.perf_counter() - t0, 1),
                      "pm_db_sha256_before": before, "pm_db_sha256_after": after}))


if __name__ == "__main__":
    main()
