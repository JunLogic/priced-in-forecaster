"""Heuristic-only SFT seed data for train-v1 (no LLM). TRAIN tasks only.

    python scripts/train_v1/build_sft_seed.py --db pm.db

For each train task: sample specs from the heuristic and the seeded random policy (best-of-n), execute
them through the leak-proof View, and keep the best one if its reward is positive. Every kept completion is
re-parsed with ``parse_completion`` (so it passes ``validate_spec`` exactly as model output would). Rows are
then balanced by (mode, stratum, family) with ``balance_sft_rows``.

Writes ``seed_heuristic_only.jsonl`` and ``report.json`` (yield, reward distribution, SHA-256s).
``--include-random`` also writes the diagnostic best-of-N files. Outputs are git-ignored.
Refuses any task outside the train split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter

import numpy as np

from implied.data import MarketStore
from implied.forecaster.exclusions import check_tasks
from implied.forecaster.policies import HeuristicPolicy, RandomPolicy
from implied.forecaster.prompts import PROMPT_VERSION
from implied.forecaster.rl import balance_sft_rows, build_sft_rows, write_dataset
from implied.forecaster.splits import SPLITS_V1, TRAIN_V1_SFT_DIR, TRAIN_V1_TASKS_DIR, check_usable
from implied.forecaster.tasks import load_tasks
from implied.forecaster.world import World


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_train_tasks(task_dir: str, modes) -> list:
    check_usable("train")
    train = next(s for s in SPLITS_V1 if s.name == "train")
    tasks = []
    for mode in modes:
        for t in load_tasks(os.path.join(task_dir, f"train_{mode}.jsonl")):
            if not (train.start_ts <= t.as_of and t.eval_time <= train.end_ts):
                raise PermissionError(f"{t.task_id} lies outside the train split")
            if t.mode != mode:
                raise ValueError(f"{t.task_id}: expected {mode}, found {t.mode}")
            tasks.append(t)
    check_tasks(tasks, "load_train_tasks")
    return tasks


def describe(rewards) -> dict:
    r = np.asarray(rewards, float)
    if not len(r):
        return {"n": 0}
    q = np.quantile(r, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"n": int(len(r)), "mean": float(r.mean()), "p10": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "p75": float(q[3]), "p90": float(q[4]), "max": float(r.max()),
            "hist": {f"<= {b}": int((r <= b).sum()) for b in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--tasks", default=TRAIN_V1_TASKS_DIR)
    ap.add_argument("--out", default=TRAIN_V1_SFT_DIR)
    ap.add_argument("--modes", default="masked", help="comma list; masked only by default (D-9)")
    ap.add_argument("--include-random", action="store_true", help="also build diagnostic best-of-N files")
    ap.add_argument("--n", type=int, default=16, help="random-policy samples per task (heuristic adds its one)")
    ap.add_argument("--balance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    w = World(MarketStore(args.db, readonly=True))
    tasks = load_train_tasks(args.tasks, args.modes.split(","))
    if args.limit:
        tasks = tasks[: args.limit]

    class OneHeuristic(HeuristicPolicy):  # the heuristic is deterministic: one sample is enough
        def propose(self, ctx, n=1):
            return super().propose(ctx, 1)

    hrows = build_sft_rows(w, tasks, [OneHeuristic()], n=1, balance=0, seed=args.seed)
    hbal = balance_sft_rows(hrows, args.balance, seed=args.seed)
    hpath = os.path.join(args.out, "seed_heuristic_only.jsonl")
    write_dataset(hbal, hpath)
    heuristic_only = {
        "kept_before_balance": len(hrows), "yield": len(hrows) / max(1, len(tasks)), "rows": len(hbal),
        "groups_after_balance": {"/".join(k): v for k, v in sorted(Counter((r["mode"], r["stratum"], r["family"]) for r in hbal).items())},
        "reward_before_balance": describe([r["reward"] for r in hrows]), "sha256": sha256(hpath),
    }
    if not args.include_random:
        report = {"db_sha256": sha256(args.db), "prompt_version": PROMPT_VERSION,
                  "policies": ["heuristic (1 sample)"], "tasks": len(tasks), "balance": args.balance,
                  "seed": args.seed, "heuristic_only": heuristic_only, "seconds": round(time.time() - t0, 1)}
        with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=1)
        print(json.dumps(report, indent=1))
        return

    pols = [OneHeuristic(), RandomPolicy(seed=args.seed + 11)]
    rows = build_sft_rows(w, tasks, pols, n=args.n, balance=0, seed=args.seed)
    unbalanced = os.path.join(args.out, "seed_unbalanced.jsonl")
    write_dataset(rows, unbalanced)
    bal = balance_sft_rows(rows, args.balance, seed=args.seed)
    balanced = os.path.join(args.out, "seed.jsonl")
    write_dataset(bal, balanced)

    by_task = Counter((t.mode, t.stratum) for t in tasks)
    kept = Counter((r["mode"], r["stratum"]) for r in rows)
    report = {
        "db_sha256": hashlib.sha256(open(args.db, "rb").read()).hexdigest(), "prompt_version": PROMPT_VERSION,
        "policies": ["heuristic (1 sample)", f"random seed {args.seed + 11} ({args.n} samples)"],
        "tasks": len(tasks), "kept_before_balance": len(rows), "yield": len(rows) / max(1, len(tasks)),
        "yield_by_mode_stratum": {f"{m}/{s}": [kept[(m, s)], n] for (m, s), n in sorted(by_task.items())},
        "winner_source": dict(Counter(r["source"] for r in rows)),
        "groups_before_balance": {"/".join(k): v for k, v in sorted(Counter((r["mode"], r["stratum"], r["family"]) for r in rows).items())},
        "groups_after_balance": {"/".join(k): v for k, v in sorted(Counter((r["mode"], r["stratum"], r["family"]) for r in bal).items())},
        "reward_before_balance": describe([r["reward"] for r in rows]),
        "reward_after_balance": describe([r["reward"] for r in bal]),
        "balance": args.balance, "seed": args.seed,
        "files": {os.path.basename(p): {"rows": n, "sha256": sha256(p)} for p, n in ((unbalanced, len(rows)), (balanced, len(bal)))},
        "seconds": round(time.time() - t0, 1),
    }
    report["heuristic_only"] = heuristic_only
    report["kept_if_min_gain"] = {str(g): sum(1 for r in rows if r["reward"] > g) for g in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1)}
    report["random_winner_families"] = dict(Counter(r["family"] for r in rows if r["source"] == "random"))
    report["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ("tasks", "kept_before_balance", "yield", "winner_source", "files", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
