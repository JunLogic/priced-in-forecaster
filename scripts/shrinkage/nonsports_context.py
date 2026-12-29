"""Sports markets as INPUTS on non-sports train tasks (D-48 scope check). TRAIN ONLY, descriptive; changes nothing.

Targets are non-sports by construction (``splits.is_sports`` in the D-32 builder), but ``build_context`` retrieves
candidates from all markets, so a sports market can appear in a context and be used by the heuristic's spec. For each
train task: does the context (k = 20, as the G1/G2 scorer and G3 draft) hold a sports candidate, and does the v1.1
spec use one as an input? Also prints one title per event for categories whose name does not say what they are.

Opens pm.db read-only (``mode=ro``), SHA-256 checked before and after. No val, dev or December file is opened.

    python scripts/shrinkage/nonsports_context.py      -> eval/shrinkage/nonsports_context.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "shrinkage"))

from nonsports_check import PM_DB_SHA256, TASKS, sha256  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster.policies import HeuristicPolicy  # noqa: E402
from implied.forecaster.shrinkage import STRATA  # noqa: E402
from implied.forecaster.spec import spec_inputs  # noqa: E402
from implied.forecaster.splits import is_sports  # noqa: E402
from implied.forecaster.tasks import build_context, load_tasks  # noqa: E402
from implied.forecaster.world import World  # noqa: E402

K = 20
OPAQUE = ("yearly", "the odyssey", "awards", "rewards 20, 4.5, 50", "rewards 200, 4.5, 50 deprec", "hfc", "fund",
          "parent for derivative", "la", "transit", "20 (50) daily", "culture", "music", "aliens", "lighter")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="E:/priced-in-pc/pm.db")
    args = ap.parse_args()
    t0 = time.perf_counter()
    before = sha256(args.db)
    assert before == PM_DB_SHA256, before
    store = MarketStore(args.db, readonly=True)
    w = World(store)
    tasks = load_tasks(str(TASKS))
    heur = HeuristicPolicy()
    cnt = defaultdict(Counter)
    for i, t in enumerate(tasks):
        ctx = build_context(w, t, k=K)
        sp = [c.market_id for c in ctx.candidates if is_sports(w.markets[c.market_id])]
        used = spec_inputs(heur.propose(ctx, 1)[0].spec)
        for key in ("all", t.stratum):
            c = cnt[key]
            c["tasks"] += 1
            c["candidates"] += len(ctx.candidates)
            c["sports_candidates"] += len(sp)
            c["tasks_with_sports_candidate"] += bool(sp)
            c["tasks_spec_uses_sports"] += bool(used & set(sp))
        if i % 1000 == 0:
            print(i, dict(cnt["all"]), flush=True)
    titles = {}
    for t in tasks:
        cat = (t.meta or {}).get("category")
        if cat in OPAQUE:
            titles.setdefault(cat, {}).setdefault(t.meta["event"], w.markets[t.target_id].title)
    store.conn.close()
    after = sha256(args.db)
    assert after == PM_DB_SHA256, after
    out = {"label": "TRAIN ONLY, descriptive (D-48): sports markets as context candidates / v1.1 spec inputs",
           "k": K, "counts": {k: dict(cnt[k]) for k in ("all",) + STRATA},
           "opaque_category_titles": titles, "pm_db_sha256": {"before": before, "after": after},
           "seconds": time.perf_counter() - t0}
    with open(REPO / "eval/shrinkage/nonsports_context.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
