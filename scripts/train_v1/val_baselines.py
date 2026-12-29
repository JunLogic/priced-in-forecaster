"""Heuristic and nearest-market baselines on a non-reserved split (VAL by default). CPU only; no model.

    python scripts/train_v1/val_baselines.py --db pm.db --k 20 --out runs/val_baselines/val_heuristic_nearest_k20.jsonl

Writes one record per task (event, stratum, cohort, both predictions and KL losses) and prints the heuristic's
KL improvement over nearest with the event-clustered paired bootstrap (2,000 draws, seed 0), overall, by stratum
and by new vs continuing events. Refuses dev (``guard_split``): dev is scored only by the pre-registered gate.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_tasks import event_first_listing  # noqa: E402
from gpu_common import check_db, sha256_file  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster import HeuristicPolicy, World, build_context, load_tasks  # noqa: E402
from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.gates import STRATA, check_tasks_in_split, cluster_bootstrap, guard_split  # noqa: E402
from implied.forecaster.reward import baseline, kl  # noqa: E402
from implied.forecaster.splits import SPLITS_V1, TRAIN_V1_TASKS_DIR  # noqa: E402
from implied.forecaster.world import LeakError  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--tasks", default=TRAIN_V1_TASKS_DIR)
    ap.add_argument("--split", default="val", choices=("train", "val"))
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    guard_split(args.split)
    check_db(args.db)
    w = World(MarketStore(args.db, readonly=True))
    tasks = load_tasks(os.path.join(args.tasks, f"{args.split}_masked.jsonl"))
    check_tasks_in_split(tasks, args.split)
    first = event_first_listing(w)
    start = next(s for s in SPLITS_V1 if s.name == args.split).start_ts
    ex, heuristic = Executor(w), HeuristicPolicy()
    recs = []
    for t in tasks:
        ctx = build_context(w, t, k=args.k)
        p_near = baseline(w, t, ctx)[1]
        spec = heuristic.propose(ctx, 1)[0].spec
        try:
            p_heur, err = ex.predict(spec, t), ""
        except LeakError:
            raise
        except Exception as e:  # noqa: BLE001 - a failing heuristic spec falls back to nearest, as in reward.py
            p_heur, err = p_near, str(e)[:100]
        event = t.meta.get("event") or t.target_id
        recs.append({"task_id": t.task_id, "event": event, "stratum": t.stratum,
                     "cohort": "new" if first.get(event, 0) >= start else "continuing",
                     "heuristic_family": spec["family"], "p_nearest": p_near, "p_heuristic": p_heur,
                     "kl_nearest": kl(t.truth, p_near), "kl_heuristic": kl(t.truth, p_heur), "exec_error": err})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "x", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    groups = {"overall": recs, **{s: [r for r in recs if r["stratum"] == s] for s in STRATA},
              **{c: [r for r in recs if r["cohort"] == c] for c in ("new", "continuing")}}
    for name, rs in groups.items():
        b = cluster_bootstrap([r["kl_nearest"] - r["kl_heuristic"] for r in rs], [r["event"] for r in rs])
        print(f"{name:<13} n={b['n']:4} events={b['clusters']:4}  heuristic - nearest KL gain "
              f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]")
    check_db(args.db)
    print(args.out, sha256_file(args.out))


if __name__ == "__main__":
    main()
