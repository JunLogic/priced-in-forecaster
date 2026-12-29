"""G3 power, input: how many tasks and events can a one-month window supply? DESCRIPTIVE, not a gate.

December is NOT opened. Supply is measured on windows that are already open:
1. Monthly eligible masked market-days and events (``build_tasks.eligible_masked``, the registered D-32 rules:
   non-sports, 7-day horizon, 3-day margin, price band 0.03-0.97) for windows shaped like val/dev (as-of from the
   8th, truth by month end), Jan-Oct 2026. Each eligible market-day is also classified as the builder would
   (isolated / siblings / ladder, before the 25% hidden-event draw) using only as-of reads (siblings open at t).
2. The registered ``TaskBuilder`` settings (same params, seed = split.seed * 10 as in build_tasks.py) asked for
   1,600 / 3,200 / 6,400 tasks on the val and dev windows: how many it actually builds per stratum, and the
   tasks-per-event mix (sizes saved for the realistic power projection).
3. Design option only: eligible market-days and events on the val/dev windows if sports were not excluded.

Task construction needs the price at as_of + h to exist (the truth); like build_tasks.py this goes through the
builder's own cache path. No forecast, spec or score is computed here; nothing reads an outcome.

    python scripts/posthoc/g3_supply.py      -> runs/posthoc/g3_supply.json (git-ignored; summarised in g3_power.json)
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict

from posthoc_common import REPO, check_pm_db, db_path, ensure_dir

sys.path.insert(0, str(REPO / "scripts" / "train_v1"))
from build_tasks import BAND, HIDE, HORIZON, MARGIN, MIN_HISTORY, QUOTA  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.data.models import to_ts  # noqa: E402
from implied.forecaster.splits import SPLITS_V1, Split, is_sports  # noqa: E402
from implied.forecaster.tasks import TaskBuilder  # noqa: E402
from implied.forecaster.world import DAY, World  # noqa: E402

MONTHS = ["2026-%02d" % m for m in range(1, 11)]  # Jan-Oct 2026; November and December are never touched
SIZES = (800, 1600, 3200, 6400)
LAST_DAY = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31}


def eligible_by_stratum(w: World, markets, split: Split) -> dict:
    """Exhaustive eligible masked market-days (same rules as build_tasks.eligible_masked), with the builder's
    pre-hiding stratum. Sibling classification uses only markets open with a price at t (as-of)."""
    tb = TaskBuilder(w, seed=0)  # only _classify is used; it draws no random numbers
    days, events = Counter(), defaultdict(set)
    for m in markets:
        ts, _ = w.cache.series[m.id]
        lo = max(int(ts[0] + MIN_HISTORY * DAY), split.start_ts)
        hi = min(int(min(ts[-1], m.close_time or ts[-1]) - (HORIZON + MARGIN) * DAY), split.end_ts - int(HORIZON * DAY))
        lo += (-lo) % DAY
        for t in range(lo, hi + 1, DAY):
            p = w.cache.at(m.id, t)
            if p is None or not (BAND[0] <= p <= BAND[1]):
                continue
            if w.cache.at(m.id, int(t + HORIZON * DAY), max_age=2 * DAY) is None:
                continue
            stratum, _, _ = tb._classify(m.id, t)
            ev = m.series or m.id
            for key in ("all", stratum, "with_siblings" if stratum != "isolated" else "no_siblings"):
                days[key] += 1
                events[key].add(ev)
    return {k: {"market_days": days[k], "events": len(events[k])} for k in days}


def main() -> None:
    before = check_pm_db()
    ensure_dir("runs/posthoc")
    t0 = time.perf_counter()
    w = World(MarketStore(db_path(), readonly=True))
    nonsports = [m for m in w.index.markets if not is_sports(m)]
    ns_ids = {m.id for m in nonsports}
    out = {"label": "DESCRIPTIVE supply probe; December not opened", "monthly": {}, "builder": {}}
    for mo in MONTHS:
        y, m = map(int, mo.split("-"))
        sp = Split(f"m{mo}", f"{mo}-08", f"{mo}-{LAST_DAY[m]}", seed=0)
        out["monthly"][mo] = eligible_by_stratum(w, nonsports, sp)
        print(mo, out["monthly"][mo]["all"], f"[{time.perf_counter() - t0:.0f}s]", flush=True)
    out["including_sports"] = {}  # design option only: the registered universe is non-sports
    for split in (s for s in SPLITS_V1 if s.name in ("val", "dev")):
        out["including_sports"][split.name] = eligible_by_stratum(w, w.index.markets, split)
        print(split.name, "incl. sports", out["including_sports"][split.name]["all"], flush=True)
    for split in (s for s in SPLITS_V1 if s.name in ("val", "dev")):
        res = {}
        for n in SIZES:
            tb = TaskBuilder(w, seed=split.seed * 10)
            tasks = tb.build(n, horizon_days=HORIZON, start=split.start_ts, end=split.end_ts,
                             min_history_days=MIN_HISTORY, margin_days=MARGIN, price_band=BAND, hide_event_frac=HIDE,
                             strata_quota=QUOTA, market_filter=lambda mk: mk.id in ns_ids, whole_days=True)
            by = defaultdict(list)
            for t in tasks:
                assert split.start_ts <= t.as_of and t.as_of + t.horizon_days * DAY <= split.end_ts
                by["overall"].append(t.meta.get("event") or t.target_id)
                by[t.stratum].append(t.meta.get("event") or t.target_id)
            res[str(n)] = {g: {"built": len(ev), "events": len(set(ev)),
                               "event_sizes": sorted(Counter(ev).values(), reverse=True),
                               "distinct_markets": len({t.target_id for t in tasks if g in ("overall", t.stratum)})}
                           for g, ev in by.items()}
            print(split.name, n, {g: (v["built"], v["events"]) for g, v in res[str(n)].items()},
                  f"[{time.perf_counter() - t0:.0f}s]", flush=True)
        out["builder"][split.name] = res
    out["seconds"] = time.perf_counter() - t0
    out["pm_db_sha256"] = {"before": before, "after": check_pm_db()}
    with open(REPO / "runs/posthoc/g3_supply.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
