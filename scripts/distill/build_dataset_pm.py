"""Polymarket TRAIN rows for the distillation dataset (Prompt 30, step 4).

    python -I scripts/distill/build_dataset_pm.py --contexts runs/distill_data/pm_contexts_train.json \
        --out runs/distill_data/dataset_pm.jsonl

Input: ``eval/pm_train/contexts_train.json`` of origin/pm-train (Prompt 28; clue-only contexts from labels_v1). Same guards
as ``build_dataset.py``: the eligibility guard runs on all rows first; only then is the realised price at as-of + 7 d read,
for TRAIN rows only, through ``implied.confirm.scoring.load_truths`` on the pm.db world (read-only); the final guard
(windows, D-54 exclusion list in fields and prompts, sports, D-49 seal) runs with the targets. Each row gets
``"venue": "polymarket"`` (rows without a venue field are Kalshi). B per stratum comes from the contexts file (v1.2 base
rates), as the row's ``b``. Hash pm.db before and after in the caller.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

import implied  # noqa: E402
from implied.distill import build, data as D  # noqa: E402

PM_DB = r"E:\priced-in-pc\pm.db"


def build_pm_rows(ctx: dict, truth_fn) -> list:
    rows = [D.make_row(ctx[t], "train", float(ctx[t]["b"])) for t in sorted(ctx)]
    for r in rows:
        r["venue"] = "polymarket"
    D.check_rows(rows, "build_dataset_pm (eligibility)", require_targets=False)
    if any(r["split"] != "train" for r in rows):
        raise D.RowError("a non-TRAIN row reached the truth reader")
    truth = truth_fn({t: ctx[t] for t in sorted(ctx)})
    missing = [r["task_id"] for r in rows if r["task_id"] not in truth]
    if missing:
        raise D.RowError(f"{len(missing)} TRAIN task(s) have no realised price, for example {missing[:3]}")
    for r in rows:
        r["target_source"], r["target_p"] = "realised_t7", float(truth[r["task_id"]])
    D.check_rows(rows, "build_dataset_pm (final)")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print("implied.__file__", implied.__file__, flush=True)
    ctx = build.load_context_rows(args.contexts)
    if any(r.get("venue") != "polymarket" for r in ctx.values()):
        sys.exit("STOP: a context row is not a Polymarket row")
    from implied.confirm.scoring import load_truths
    from implied.data import MarketStore
    from implied.forecaster.world import World

    world = World(MarketStore(PM_DB, readonly=True))
    rows = build_pm_rows(ctx, lambda c: load_truths(world, {t: {"target_id": r["target_id"], "as_of": r["as_of"]}
                                                           for t, r in c.items()}))
    sha = D.write_rows(rows, args.out)
    rep = build.report(rows)
    rep["venue"] = "polymarket"
    Path(args.out + ".report.json").write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(rep, indent=1, sort_keys=True))
    print("SHA-256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
