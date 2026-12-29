"""Scoring of the live log. Reports only forecasts whose horizon (as-of + 7 days) has passed and that have a resolution row.

* vs the t+7 price y (the confirmation's target): KL(y || p) and Brier, per arm; paired differences against B and V12 with an
  event-clustered bootstrap 95% interval.
* vs the final outcome o: Brier, log loss and a decile calibration table, only on markets that have settled (a selection
  towards short-dated markets: say so wherever it is quoted).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Optional

from .resolve import DAY, HORIZON

EPS = 0.01
# Snapshots that must never enter the scored set, by snapshot id. 20261206T124117Z is the 6 Dec 2026 smoke run: it was
# taken to test the collector end to end, not as a registered weekly snapshot, so scoring it would mix a test run into the
# live log's first look (D-80). Applied in load(); every report carries how many rows this removed (see excluded_summary()).
EXCLUDED_SNAPSHOT_IDS = ("20261206T124117Z",)
ARMS = ("B", "P0", "V12", "HP", "HP0")


def _clip(x: float) -> float:
    return min(max(x, EPS), 1 - EPS)


def kl(y: float, p: float) -> float:
    y, p = _clip(y), _clip(p)
    return y * math.log(y / p) + (1 - y) * math.log((1 - y) / (1 - p))


def brier(y: float, p: float) -> float:
    return (y - p) ** 2


def logloss(o: float, p: float) -> float:
    p = _clip(p)
    return -(o * math.log(p) + (1 - o) * math.log(1 - p))


_JOINS = ("FROM forecast_log f "
          "JOIN snapshot_markets m ON m.snapshot_id = f.snapshot_id AND m.market_id = f.market_id "
          "LEFT JOIN targets t ON t.snapshot_id = f.snapshot_id AND t.market_id = f.market_id "
          "JOIN resolutions r7 ON r7.snapshot_id = f.snapshot_id AND r7.market_id = f.market_id AND r7.kind = 't7' "
          "LEFT JOIN resolutions rf ON rf.snapshot_id = f.snapshot_id AND rf.market_id = f.market_id AND rf.kind = 'final' ")
_COLS = ("f.snapshot_id, f.market_id, f.venue, f.arm, f.arm_version, f.p, f.fallback, f.as_of, "
         "COALESCE(t.event_id, m.event_id) AS event_id, r7.value AS y, rf.value AS o, rf.id AS final_id ")


def _in(ids) -> str:
    return ",".join("?" for _ in ids)


def load(con, now_ts: int, exclude=EXCLUDED_SNAPSHOT_IDS) -> list:
    """Joined rows of matured forecasts: one dict per (snapshot, market, arm) with ``y`` (t+7 price) and ``o`` (outcome or None).

    Rows of the snapshots named in ``exclude`` (default EXCLUDED_SNAPSHOT_IDS, the 6 Dec smoke run) are dropped here, in the
    query, so no later step can see them."""
    exclude = tuple(exclude or ())
    where = "WHERE f.as_of + ? <= ? " + (f"AND f.snapshot_id NOT IN ({_in(exclude)}) " if exclude else "")
    q = f"SELECT {_COLS}{_JOINS}{where}ORDER BY f.seq"
    return [dict(r) for r in con.execute(q, (HORIZON * DAY, now_ts, *exclude))]


def excluded_summary(con, now_ts: int, exclude=EXCLUDED_SNAPSHOT_IDS) -> dict:
    """What load() leaves out: the ids, the rows in the log under them, and how many of those would have been scored."""
    exclude = tuple(exclude or ())
    if not exclude:
        return {"snapshot_ids": [], "n_forecast_rows_in_log": 0, "n_matured_rows_excluded": 0}
    in_log = con.execute(f"SELECT COUNT(*) FROM forecast_log WHERE snapshot_id IN ({_in(exclude)})", exclude).fetchone()[0]
    matured = con.execute(f"SELECT COUNT(*) {_JOINS}WHERE f.as_of + ? <= ? AND f.snapshot_id IN ({_in(exclude)})",
                          (HORIZON * DAY, now_ts, *exclude)).fetchone()[0]
    return {"snapshot_ids": list(exclude), "n_forecast_rows_in_log": in_log, "n_matured_rows_excluded": matured}


def _cluster_mean_ci(values_by_event: dict, boots: int = 2000, seed: int = 20261207) -> dict:
    events = sorted(values_by_event)
    flat = [v for e in events for v in values_by_event[e]]
    if not flat:
        return {"n": 0, "mean": None, "ci95": None, "events": 0}
    mean = sum(flat) / len(flat)
    rng = random.Random(seed)
    stats = []
    for _ in range(boots):
        pick = [rng.choice(events) for _ in events]
        vals = [v for e in pick for v in values_by_event[e]]
        stats.append(sum(vals) / len(vals))
    stats.sort()
    return {"n": len(flat), "events": len(events), "mean": mean,
            "ci95": [stats[int(0.025 * boots)], stats[min(boots - 1, int(0.975 * boots))]]}


def report(rows: list, boots: int = 2000, bins: int = 10, excluded: Optional[dict] = None) -> dict:
    by_arm: dict = defaultdict(dict)  # arm -> {(snapshot, market): row}
    for r in rows:
        by_arm[r["arm"]][(r["snapshot_id"], r["market_id"])] = r
    out: dict = {"n_forecast_rows": len(rows), "arms": {}, "vs_t7_price": {}, "paired_vs": {}, "vs_outcome": {}}
    if excluded is not None:
        out["excluded"] = excluded
    for arm in ARMS:
        d = by_arm.get(arm, {})
        if not d:
            continue
        out["arms"][arm] = {"markets": len(d), "versions": sorted({r["arm_version"] for r in d.values()}),
                            "fallback_share": sum(r["fallback"] for r in d.values()) / len(d)}
        for name, fn in (("kl", kl), ("brier", brier)):
            ev: dict = defaultdict(list)
            for r in d.values():
                ev[r["event_id"]].append(fn(r["y"], r["p"]))
            out["vs_t7_price"].setdefault(arm, {})[name] = _cluster_mean_ci(ev, boots)
    for ref in ("B", "V12"):
        for arm in ARMS:
            if arm == ref or arm not in by_arm or ref not in by_arm:
                continue
            common = sorted(set(by_arm[arm]) & set(by_arm[ref]))
            ev: dict = defaultdict(list)
            for k in common:
                a, b = by_arm[arm][k], by_arm[ref][k]
                ev[a["event_id"]].append(kl(a["y"], a["p"]) - kl(b["y"], b["p"]))
            out["paired_vs"][f"{arm} - {ref} (KL, negative = {arm} better)"] = _cluster_mean_ci(ev, boots)
    for arm in ARMS:
        d = [r for r in by_arm.get(arm, {}).values() if r["o"] is not None]
        if not d:
            continue
        cal = []
        for i in range(bins):
            lo, hi = i / bins, (i + 1) / bins
            b = [r for r in d if lo <= r["p"] < hi or (i == bins - 1 and r["p"] == 1.0)]
            if b:
                cal.append({"bin": [lo, hi], "n": len(b), "mean_p": sum(r["p"] for r in b) / len(b),
                            "rate": sum(r["o"] for r in b) / len(b)})
        out["vs_outcome"][arm] = {"n": len(d), "brier": sum(brier(r["o"], r["p"]) for r in d) / len(d),
                                  "logloss": sum(logloss(r["o"], r["p"]) for r in d) / len(d), "calibration": cal,
                                  "note": "settled markets only (selects short-dated markets)"}
    return out
