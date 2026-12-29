"""Per-task table for val and dev (CPU only, no model): context sizes and the heuristic's spec, rebuilt exactly as the
registered scorer built them, then checked against the saved records.

For each val/dev task (D-32 task files, SHA-256 checked against the registered hashes) this rebuilds
``build_context(w, t, k=20)`` and ``HeuristicPolicy().propose(ctx, 1)``, recomputes the heuristic's prediction with
the executor, and re-parses each saved model completion with ``parse_completion`` against the same context (the
validated spec the scorer executed). Every price read goes through ``forecaster.world.View`` as of the task date;
``LeakError`` is never caught. pm.db is opened read-only and its SHA-256 is checked before and after.

Checks (abort on mismatch): heuristic family and prediction equal the records' ``heuristic_family`` / ``p_heuristic``;
``kl_heuristic`` / ``kl_nearest`` agree across SFT and GRPO records on dev; a re-parsed model spec equals the
heuristic spec exactly when the record says ``same_as_heuristic``.

    python scripts/posthoc/build_task_table.py
Writes runs/posthoc/task_table_{val,dev}.jsonl (git-ignored).
"""

from __future__ import annotations

import json
import math
import time

from posthoc_common import REPO, RECORDS, SPLITS, TASK_TABLE, check_pm_db, db_path, ensure_dir, load_records, sha256_file

from implied.data import MarketStore
from implied.forecaster.executor import Executor
from implied.forecaster.gates import check_tasks_in_split
from implied.forecaster.policies import HeuristicPolicy, parse_completion
from implied.forecaster.spec import spec_inputs
from implied.forecaster.splits import TRAIN_V1_TASKS_DIR
from implied.forecaster.tasks import build_context, load_tasks
from implied.forecaster.world import LeakError, World

K = 20  # registered context_k of preset rtx3080-1.7b (G1/G2 scorer)
TASK_SHA256 = {  # REGISTERED_TASK_SHA256 in scripts/train_v1/g1g2.py (D-32 task files)
    "val": "7d82076fd680f9de6a9eda782f7d50ad2a664779f4de81d6fd75e4850f636d18",
    "dev": "04160cf8d9d6e7bbdab1a5d5a284ba573f82aee2a019c02719b65cc596157993"}


def main() -> None:
    before = check_pm_db()
    ensure_dir("runs/posthoc")
    w = World(MarketStore(db_path(), readonly=True))
    ex, heur = Executor(w), HeuristicPolicy()
    for split in SPLITS:
        path = str(REPO / TRAIN_V1_TASKS_DIR / f"{split}_masked.jsonl")
        if sha256_file(path) != TASK_SHA256[split]:
            raise SystemExit(f"{path} does not match the registered SHA-256")
        tasks = load_tasks(path)
        check_tasks_in_split(tasks, split)  # every as-of and truth time inside the split window (no Nov / Dec)
        arms = {m: {r["task_id"]: r for r in load_records(str(REPO / p))} for (m, s), p in RECORDS.items() if s == split}
        for m, recs in arms.items():
            if set(recs) != {t.task_id for t in tasks}:
                raise SystemExit(f"{m} {split} records do not cover the task file")
        t0 = time.perf_counter()
        rows = []
        for t in tasks:
            ctx = build_context(w, t, k=K)
            hspec = heur.propose(ctx, 1)[0].spec
            try:
                p_h = ex.predict(hspec, t)
            except LeakError:
                raise
            except Exception:  # noqa: BLE001 - as the scorer: a failing heuristic spec falls back to nearest
                p_h = None
            row = {"task_id": t.task_id, "stratum": t.stratum, "event": t.meta.get("event") or t.target_id,
                   "n_context": len(ctx.candidates), "n_siblings": sum(c.same_event for c in ctx.candidates),
                   "nearest_id": max(ctx.candidates, key=lambda c: c.similarity).market_id if ctx.candidates else None,
                   "heuristic_spec": hspec, "heuristic_inputs": sorted(spec_inputs(hspec)), "models": {}}
            for m, recs in arms.items():
                r = recs[t.task_id]
                if r["heuristic_family"] != hspec["family"]:
                    raise SystemExit(f"{t.task_id}: heuristic family {hspec['family']} != record {r['heuristic_family']}")
                if p_h is not None and not math.isclose(p_h, r["p_heuristic"], rel_tol=1e-9, abs_tol=1e-12):
                    raise SystemExit(f"{t.task_id}: heuristic p {p_h} != record {r['p_heuristic']}")
                prop = parse_completion(r["text"], ctx)
                spec = prop.spec
                if r["same_as_heuristic"] and spec != hspec:
                    raise SystemExit(f"{t.task_id} {m}: record says same_as_heuristic but re-parse differs")
                row["models"][m] = {"spec": spec, "inputs": sorted(spec_inputs(spec)) if spec else []}
            if len(arms) > 1:
                a, b = (arms[m][t.task_id] for m in sorted(arms))
                if (a["kl_heuristic"], a["kl_nearest"]) != (b["kl_heuristic"], b["kl_nearest"]):
                    raise SystemExit(f"{t.task_id}: heuristic/nearest losses differ between arms")
            rows.append(row)
        with open(REPO / TASK_TABLE.format(split=split), "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{split}: {len(rows)} tasks, {time.perf_counter() - t0:.0f} s, arms {sorted(arms)}", flush=True)
    after = check_pm_db()
    print(json.dumps({"pm_db_sha256_before": before, "pm_db_sha256_after": after}))


if __name__ == "__main__":
    main()
