"""A seeded sample of Kalshi clue rows for the context-v4 relation hand check (October window).

    python scripts/kalshi_confirm/sample_relations.py --rows rows.txt --relations relations.json

Tasks are drawn with the as-of builder (masked, 7 days, at least 5,000 contracts by the as-of, equal strata quotas);
each stratum's candidate rows (``build_context``, k = 20, before any answer-key removal, so that ladder relations
are in the sample) are pooled and 20 are drawn. ``--rows`` gets only raw wording and strike terms; the relations
and structural labels the code assigns go to ``--relations``, to be opened after the hand labels are written.
Read-only, no network.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from implied.context import kalshi_v4
from implied.data.kalshi_world import load_kalshi_world
from implied.data.models import from_ts, to_ts
from implied.forecaster import kalshi_structure as ks
from implied.forecaster.tasks import TaskBuilder, build_context
from implied.forecaster.world import DAY

DEFAULT_DB = r"E:\priced-in-pc\kalshi.db"
SEED, PER_STRATUM, K = 20261205, 20, 20
STRATA = ("ladder", "siblings", "isolated", "hidden-event")


def describe(world, mid: str) -> str:
    m = world.markets[mid]
    raw = m.raw
    strikes = " ".join(f"{k[:-7] if k.endswith('_strike') else k}={raw[k]}" for k in
                       ("strike_type", "floor_strike", "cap_strike") if raw.get(k) not in (None, ""))
    return (f"{mid[7:]}  [event {raw['event_ticker']}{' ME' if raw.get('mutually_exclusive') else ''}; {strikes}]\n"
            f"      {m.title}\n      {' '.join(m.rules.split())[:300]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--relations", required=True)
    args = ap.parse_args()
    world = load_kalshi_world(args.db, window=("2026-10-01", "2026-10-31"))
    tasks = TaskBuilder(world, seed=SEED).build(
        200, modes=("masked",), start=to_ts("2026-10-01"), end=to_ts("2026-10-31") + 7 * DAY, whole_days=True,
        allow_excluded=True,  # measurement only
        min_cum_volume=5000.0, strata_quota={s: 1 for s in STRATA})
    pool = {s: [] for s in STRATA}
    for task in tasks:
        for c in build_context(world, task, k=K).candidates:
            pool[task.stratum].append((task, c.market_id))
    rng = random.Random(SEED)
    sample = [row for s in STRATA for row in rng.sample(pool[s], PER_STRATUM)]
    text, answers = [], []
    for n, (task, clue) in enumerate(sample, 1):
        day = from_ts(task.as_of)[:10]
        text.append(f"=== {n}  ({task.stratum}, as of {day})\n  T {describe(world, task.target_id)}\n"
                    f"  C {describe(world, clue)}")
        label, why = ks.label(world, task.target_id, clue, task.as_of)
        answers.append({"n": n, "stratum": task.stratum, "as_of": day, "target": task.target_id, "clue": clue,
                        "relation": kalshi_v4.relation_type(world, task.target_id, clue), "label": label, "why": why})
    Path(args.rows).write_text("\n".join(text) + "\n", encoding="utf-8")
    Path(args.relations).write_text(json.dumps(answers, indent=1), encoding="utf-8")
    print({s: len([t for t in tasks if t.stratum == s]) for s in STRATA}, {s: len(pool[s]) for s in STRATA})


if __name__ == "__main__":
    main()
