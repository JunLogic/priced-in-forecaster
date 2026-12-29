"""Prompt 33: the G3-style draw on the pool WITHOUT the 22 events that have no truth timestamp (derived from the
published TUNE funnel: pool events that are neither TUNE events nor events TRAIN took). No database, no truth.

    python -I scripts/v12_transfer/adjust.py   -> eval/v12_transfer/feasibility_adjusted.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import transfer_lib as tl  # noqa: E402

RUNS, OUT = ROOT / "runs" / "v12_transfer", ROOT / "eval" / "v12_transfer"
SEED = 20261208


def main() -> None:
    pool = [json.loads(x) for x in (RUNS / "pool_rows.jsonl").read_text(encoding="utf-8").splitlines()]
    tune = json.loads((RUNS / "tasks_tune.json").read_text(encoding="utf-8"))["tasks"]
    dropped = set(json.loads((RUNS / "build_summary_ktrain.json").read_text(encoding="utf-8"))
                  ["events_eligible_in_both_dropped_from_tune"])
    tune_events = {t["meta"]["event"] for t in tune}
    keep = tune_events | dropped  # the 241 events with a truth timestamp
    supply = {s: Counter() for s in tl.STRATA}
    for ev, _m, _t, _pre, final, _c in pool:
        if ev in keep:
            supply[final][ev] += 1
    dispersions = {"train_oof": (0.332, 0.071), "val": (0.356, 0.281), "dev": (0.417, 0.153)}
    res = {"label": "FEASIBILITY ONLY: no truth read", "events_kept": len(keep), "events_removed": 263 - len(keep)}
    for name, evs in (("whole_pool_without_the_22", keep), ("tune_events_only", tune_events)):
        sup = {s: Counter({e: n for e, n in supply[s].items() if e in evs}) for s in tl.STRATA}
        a = tl.allocation(sup, SEED)
        res[name] = {k: a[k] for k in ("q", "N", "E", "stratum_supply")}
        res[name]["power"] = tl.power_rows({name: a["event_sizes"]}, dispersions)[name]
        # the same, capped at 4 tasks per event (the TUNE rule): the market-day supply does not bind it
        res[name]["tasks_per_event_mean"] = round(a["N"] / max(a["E"], 1), 2)
    (OUT / "feasibility_adjusted.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n",
                                                   encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
