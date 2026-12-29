"""Fit B for the Kalshi confirmation: the per-stratum mean truth on pre-September Kalshi tasks (D-64e).

    python -I scripts/kalshi_confirm/fit_b.py [--events-cache FILE] [--out eval/signal_confirm/b_fit.json]

Tasks are built with the cohort's rules (``build_cohort.py``: stated deadline, as-of eligibility, >= 5,000 contracts by
the as-of, a truth price at as-of + 7 d, at most 4 tasks per event spaced >= 7 days, the 25% hidden-event draw) on
as-ofs from 2025-07-01 with as-of + 7 d <= 2026-08-31, the recurring cap (one event per series per close month), and
no event or market of ``excluded_from_training.json``. The truth of these PRE-SEPTEMBER tasks is read; none of them is a
cohort task (the cohort's as-ofs start on 2026-09-01 and its events are on the exclusion list). The situation-cluster
2% cap of the cohort is not applied (the exclusion list already removes the cohort's clusters).

Read-only on ``kalshi.db`` and ``pm.db`` (hashes checked before and after); no network, no model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src")]

import build_cohort as bc  # noqa: E402

from implied.data.kalshi_world import load_kalshi_events, load_kalshi_world  # noqa: E402
from implied.data.models import from_ts, to_ts  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402
from implied.forecaster.tasks import TaskBuilder  # noqa: E402
from implied.forecaster.world import DAY  # noqa: E402

FIT_FIRST, FIT_LAST = "2025-07-01", "2026-08-24"  # as-of + 7 d <= 2026-08-31
FIT_END = "2026-08-31"
STRATA = ("ladder", "siblings", "isolated", "hidden-event")
PM_TRAIN_B = {"ladder": 0.255, "siblings": 0.249, "isolated": 0.163, "hidden-event": 0.255}  # sensitivity only


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-cache")
    ap.add_argument("--out", default=str(ROOT / "eval" / "signal_confirm" / "b_fit.json"))
    args = ap.parse_args()
    dbs = {"pm.db": bc.PM_DB, "kalshi.db": bc.KALSHI_DB}
    bc.check_dbs(dbs, "before")

    if args.events_cache and os.path.exists(args.events_cache):
        with open(args.events_cache, "rb") as f:
            kalshi, universe = pickle.load(f)
    else:
        kalshi, universe = load_kalshi_events(bc.KALSHI_DB)
        if args.events_cache:
            with open(args.events_cache, "wb") as f:
                pickle.dump((kalshi, universe), f)
    bc.log("events", len(kalshi))

    banned = exclusions.load_exclusions(exclusions.EXCLUSION_FILE)
    capped = [e for e in kalshi if (not e.recurring or e.cap_pick)]
    allowed = [e for e in capped if not banned.has_event(e.ticker)]
    bc.log(f"recurring cap {len(capped)} events; {len(capped) - len(allowed)} on the exclusion list; {len(allowed)} left")

    world = load_kalshi_world(bc.KALSHI_DB, window=(FIT_FIRST, FIT_LAST))
    bc.log("window world", world.load_report)
    priced = {e.ticker: sorted(world.index.by_series.get(e.ticker, [])) for e in allowed}
    markets = [m for e in sorted(priced) for m in priced[e] if not banned.has_id(m)]
    bc.log("markets to test", len(markets))

    bc.FIRST, bc.LAST = FIT_FIRST, FIT_LAST
    stages = bc.eligible_pairs(world, markets)
    bc.log({k: (len(v), sum(map(len, v.values()))) for k, v in stages.items()})
    events = defaultdict(dict)
    for mid, days in stages["truth"].items():
        events[world.markets[mid].series][mid] = days
    drawn = {e: bc.draw_tasks(e, events[e]) for e in sorted(events)}
    bc.log("events with tasks", len(drawn), "tasks", sum(map(len, drawn.values())))

    builder = TaskBuilder(world, seed=bc.SEED)
    rows = []
    for e in sorted(drawn):
        for mid, t in drawn[e]:
            stratum, sibs, _ = builder._classify(mid, t)
            task_id = f"masked:{mid}:{from_ts(t)[:10]}:h{bc.HORIZON}"
            if sibs and bc.seeded("hide", task_id).random() < bc.HIDE_FRAC:
                stratum = "hidden-event"
            y = world.cache.at(mid, t + bc.HORIZON * DAY, max_age=2 * DAY)
            if y is None:
                sys.exit(f"STOP: {task_id} lost its truth price")
            if t + bc.HORIZON * DAY > to_ts(FIT_END) + DAY:
                sys.exit(f"STOP: {task_id} truth after {FIT_END}")
            rows.append((e, stratum, float(y), from_ts(t)[:10]))
    by = defaultdict(list)
    for e, stratum, y, _ in rows:
        by[stratum].append((e, y))
    fit = {}
    for s in STRATA:
        ys = [y for _, y in by[s]]
        fit[s] = {"b": round(sum(ys) / len(ys), 6), "tasks": len(ys), "events": len({e for e, _ in by[s]})}
    result = {
        "decisions": ["D-49", "D-54", "D-64e"], "note": "per-stratum mean truth price at as-of + 7 d on pre-September "
        "Kalshi tasks; truth of these tasks only (none is a cohort task)",
        "rules": {"as_of_first": FIT_FIRST, "as_of_last": FIT_LAST, "truth_by": FIT_END, "horizon_days": bc.HORIZON,
                  "margin_days": bc.MARGIN, "min_history_days": bc.MIN_HISTORY, "price_band": list(bc.BAND),
                  "min_cum_volume": bc.MIN_CUM_VOLUME, "tasks_per_event": bc.TASKS_PER_EVENT,
                  "spacing_days": bc.SPACING_DAYS, "hide_event_frac": bc.HIDE_FRAC, "seed": bc.SEED,
                  "recurring_cap": "one event per series per close month (cap_pick)",
                  "exclusions": "no event or market of excluded_from_training.json",
                  "not_applied": "situation-cluster 2% cap of the cohort"},
        "inputs_sha256": {**bc.DB_SHA256, "excluded_from_training.json":
                          bc.sha256(ROOT / "eval" / "signal_confirm" / "excluded_from_training.json")},
        "pool": {"events_after_cap": len(capped), "events_on_exclusion_list": len(capped) - len(allowed),
                 "markets_tested": len(markets), "events_with_tasks": len(drawn), "tasks": len(rows),
                 "tasks_by_stratum": dict(Counter(s for _, s, _, _ in rows)),
                 "as_of_range": [min(r[3] for r in rows), max(r[3] for r in rows)]},
        "b": {s: fit[s]["b"] for s in STRATA}, "fit": fit,
        "sensitivity_pm_train_b": PM_TRAIN_B,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    bc.check_dbs(dbs, "after")
    print(json.dumps({"b": result["b"], "pool": result["pool"], "sha256": bc.sha256(out)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
