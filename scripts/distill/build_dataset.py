"""Build the distillation dataset JSONL (TRAIN realised targets, optional teacher targets).

    python -I scripts/distill/build_dataset.py --contexts-train CTX_TRAIN.json --contexts-tune CTX_TUNE.json \
        --b-fit eval/signal_confirm/b_fit.json --kalshi-db E:\\priced-in-pc\\kalshi.db --out runs/distill/dataset.jsonl

Prompt 21's task files may not exist yet: ``--synthetic`` builds from generated tasks (no database, no truth from a
market). ``--teacher FILE --teacher-name MODEL --primary teacher`` builds the ablation target. Read-only on kalshi.db.
Writes the dataset, ``<out>.report.json`` and prints the SHA-256.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.distill import build, data  # noqa: E402


def synthetic(n_train=24, n_tune=8, seed=0):
    """Generated context rows and truths for tests and dry runs. Events are disjoint between the splits."""
    import random

    rng = random.Random(seed)
    strata = ("ladder", "siblings", "isolated", "hidden-event")

    def row(i, split):
        day = (data.date(2025, 9, 1) if split == "train" else data.date(2026, 9, 10)) + data.timedelta(days=i % 40)
        ev = f"SYN{split.upper()}{i // 2:03d}-26"
        clues = [{"question": f"Synthetic clue {j} for {ev}?", "price": round(rng.uniform(0.05, 0.95), 3),
                  "strength": round(rng.uniform(0.1, 1.0), 2)} for j in range(rng.randint(0, 6))]
        return {"task_id": f"masked:synthetic:{split}-{i:04d}:{day}:h7", "target_id": f"synthetic:{split}-{i:04d}",
                "event": ev, "stratum": strata[i % 4], "category": "Politics", "as_of": 0, "as_of_date": str(day),
                "question": f"Will synthetic event {ev} happen?", "clues": clues, "v": {"p": rng.uniform(0.05, 0.6)}}
    tr = {r["task_id"]: r for r in (row(i, "train") for i in range(n_train))}
    tu = {r["task_id"]: r for r in (row(i, "tune") for i in range(n_tune))}
    truth = {t: round(rng.uniform(0.02, 0.9), 3) for t in tr}
    return tr, tu, truth


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts-train")
    ap.add_argument("--contexts-tune")
    ap.add_argument("--b-fit", default=str(ROOT / "eval" / "signal_confirm" / "b_fit.json"))
    ap.add_argument("--kalshi-db", default=r"E:\priced-in-pc\kalshi.db")
    ap.add_argument("--teacher")
    ap.add_argument("--teacher-name", default="")
    ap.add_argument("--primary", choices=("realised_t7", "teacher"), default="realised_t7")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    b = json.loads(Path(args.b_fit).read_text(encoding="utf-8"))["b"]
    teacher = build.load_teacher(args.teacher) if args.teacher else None
    if args.synthetic:
        tr, tu, truth = synthetic()
        truth_fn = lambda rows: {t: truth[t] for t in rows}  # noqa: E731
        if args.primary == "teacher" and teacher is None:
            teacher = {t: 0.3 for t in tr}
            args.teacher_name = args.teacher_name or "synthetic"
    else:
        if not (args.contexts_train and args.contexts_tune):
            sys.exit("give --contexts-train and --contexts-tune (Prompt 21's clue-only contexts), or --synthetic")
        tr = build.load_context_rows(args.contexts_train)
        tu = build.load_context_rows(args.contexts_tune)
        truth_fn = None
        if args.primary == "realised_t7":
            from implied.data.kalshi_scorer import KalshiScorer
            from implied.data.kalshi_world import load_kalshi_world

            first = min(r["as_of_date"] for r in tr.values())
            world = load_kalshi_world(args.kalshi_db, window=(first, "2026-08-31"))
            truth_fn = build.RealisedT7Reader(world, KalshiScorer(args.kalshi_db))
    rows = build.build_dataset(tr, tu, b, truth_fn=truth_fn, teacher=teacher, teacher_name=args.teacher_name,
                               primary=args.primary)
    sha = data.write_rows(rows, args.out)
    rep = build.report(rows)
    Path(args.out + ".report.json").write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(rep, indent=1, sort_keys=True))
    print("SHA-256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
