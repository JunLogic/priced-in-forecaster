"""Best-of-N gate on real Polymarket history; writes the numbers and figure used in the spec.

    python docs/sf_src/run_real_gate.py pm.db docs/sf_src/out

Environment: START/END (as-of window; default 2026-09-01..2026-11-10 = the held-out test window),
SEED, N_TASKS, N_RANDOM. Heuristics were debugged on June-August tasks (development window) only.
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import numpy as np

from implied.data import MarketStore, from_ts, to_ts
from implied.forecaster import (HeuristicPolicy, RandomPolicy, TaskBuilder, World, build_context, run_bestofn,
                                summarise, format_summary)
from implied.forecaster.ladder import date_ladder_violations, ladder_axis
from implied.forecaster.world import DAY

db, out = sys.argv[1], sys.argv[2]
N_TASKS = int(os.environ.get("N_TASKS", "600"))
N_RANDOM = int(os.environ.get("N_RANDOM", "16"))
os.makedirs(out, exist_ok=True)
w = World(MarketStore(db))
cnt = MarketStore(db).count()
series_sizes = Counter(m.series for m in w.index.markets if m.series)
data = {
    "markets_with_prices": len(w.index.markets), "store": cnt,
    "events": len(series_sizes), "events_with_2plus": sum(1 for v in series_sizes.values() if v >= 2),
    "first_price": from_ts(int(min(s[0][0] for s in w.cache.series.values()))),
    "last_price": from_ts(int(max(s[0][-1] for s in w.cache.series.values()))),
    "median_days_of_history": float(np.median([(s[0][-1] - s[0][0]) / DAY for s in w.cache.series.values()])),
}
print(json.dumps(data, indent=1))

SPORTS = {"sports", "esports", "games", "soccer", "nfl (all)", "nfl", "nba", "tennis", "mlb", "atp", "wta", "nhl",
          "fifa world cup", "2026 fifa world cup", "world cup", "league of legends", "counter strike 2", "dota 2",
          "wimbledon", "us open", "ufc", "mma", "cricket", "f1", "formula 1", "golf", "boxing", "ncaa", "epl",
          "premier league", "la liga", "champions league", "serie a", "bundesliga", "valorant", "college football",
          "basketball", "football", "baseball", "hockey", "olympics"}


def is_sports(m):
    tags = {str(t).lower() for t in (m.raw or {}).get("tags", [])} | {m.category.lower()}
    return bool(tags & SPORTS)


dom = Counter("sports" if is_sports(m) else "non-sports" for m in w.index.markets)
data["domains"] = dict(dom)
data["top_categories_non_sports"] = Counter(m.category for m in w.index.markets if not is_sports(m)).most_common(12)
print(data["domains"], data["top_categories_non_sports"])

# ---- tasks: as-of dates after all Qwen3 cutoffs; balanced strata within each mode
start, end = to_ts(os.environ.get("START", "2026-09-01")), to_ts(os.environ.get("END", "2026-11-10"))
SEED = int(os.environ.get("SEED", "101"))
data["window"] = [from_ts(start), from_ts(end)]
quota = {"ladder": 1, "siblings": 1, "isolated": 1, "hidden-event": 1}


def make_tasks(flt, n, seed):
    tb = TaskBuilder(w, seed=seed)
    ts = []
    for mode in ("masked", "forecast"):
        ts += tb.build(n // 2, modes=(mode,), horizon_days=7, start=start, end=end, hide_event_frac=0.25,
                       strata_quota=quota, market_filter=flt)
    ts += TaskBuilder(w, seed=seed + 1).build(n // 4, modes=("resolve",), start=start, end=end, market_filter=flt)
    return ts


sets = {"non-sports": make_tasks(lambda m: not is_sports(m), N_TASKS, SEED),
        "sports": make_tasks(is_sports, N_TASKS // 3, SEED + 10)}
data["tasks"] = {d: {f"{m}/{s}": c for (m, s), c in sorted(Counter((t.mode, t.stratum) for t in ts).items())}
                 for d, ts in sets.items()}
print(data["tasks"])
tasks = sets["non-sports"]


def pack(s):
    return {g: {k: ([v.mean_diff, v.ci_low, v.ci_high] if hasattr(v, "mean_diff") else v) for k, v in row.items()}
            for g, row in s.items()}


from implied.eval.metrics import paired_bootstrap
from implied.forecaster import kl as _kl


def base_rate(t):
    """An honest second baseline: the median price of the related markets the policy can see."""
    c = build_context(w, t)
    return float(np.median([x.price for x in c.candidates])) if c.candidates else 0.5


results = {}
for dname, ts in sets.items():
    results[dname] = {}
    runs = {}
    for pol, n in ((HeuristicPolicy(), 1), (RandomPolicy(seed=SEED + 2), N_RANDOM)):
        r = run_bestofn(w, ts, pol, n=n, progress=False)
        runs[pol.name] = r
        s = summarise(r)
        print(f"\n== {dname}: {pol.name} N={n}\n" + format_summary(s))
        results[dname][pol.name] = {"n": n, "raw": pack(s), "invalid_or_failed": sum(x.n - x.n_valid for x in r),
                                    "samples": sum(x.n for x in r)}
    # versus the base-rate baseline (masked tasks), by stratum
    alt = {}
    for strat in ("ladder", "siblings", "isolated", "hidden-event", "all"):
        idx = [i for i, t in enumerate(ts) if t.mode == "masked" and (strat == "all" or t.stratum == strat)]
        if len(idx) < 2:
            continue
        kl_alt = np.array([_kl(ts[i].truth, base_rate(ts[i])) for i in idx])
        row = {"n": len(idx), "base_rate_kl": float(kl_alt.mean())}
        for name, pol_name, attr in (("nearest", "heuristic", "base"), ("heuristic", "heuristic", "single"),
                                     ("ensemble", "random", "ensemble")):
            v = np.array([getattr(runs[pol_name][i], attr) for i in idx])
            b = paired_bootstrap(kl_alt, v)
            row[name] = [b.mean_diff, b.ci_low, b.ci_high]
        alt[strat] = row
    results[dname]["vs_base_rate"] = alt
    print(dname, "vs base rate:", json.dumps(alt))

# ---- ladder coherence scan: how often does a later deadline trade below an earlier one?
snap_total = snap_viol = 0
gaps = []
for series, ids in w.index.by_series.items():
    if len(ids) < 2:
        continue
    keys = {i: w.index.key(i) for i in ids}
    groups: dict = {}
    for i, k in keys.items():
        groups.setdefault(k.template, []).append(i)
    for tpl, g in groups.items():
        if len(g) < 2 or ladder_axis([keys[i] for i in g])[0] != "date":
            continue
        ts_all = sorted(set(int(t) for i in g for t in w.cache.series[i][0]))
        for t in ts_all[::3]:
            pts = [(keys[i].date, w.cache.at(i, t)) for i in g if w.cache.at(i, t) is not None and keys[i].date > t]
            if len(pts) < 2:
                continue
            snap_total += 1
            v = date_ladder_violations([a for a, _ in pts], [b for _, b in pts], tol=0.02,
                                       survival=any(keys[i].survival for i in g))
            if v:
                snap_viol += 1
                gaps.append(max(x[2] for x in v))
data["ladder_scan"] = {"snapshots": snap_total, "with_violation_gt_2c": snap_viol,
                       "share": snap_viol / max(snap_total, 1), "median_gap": float(np.median(gaps)) if gaps else None}
print(data["ladder_scan"])

# ---- an example context for the appendix (masked ladder task, prefer geopolitics)
pref = [t for t in tasks if t.mode == "masked" and t.stratum == "ladder"]
geo = [t for t in pref if any(x in (w.markets[t.target_id].category + " " + w.markets[t.target_id].title).lower()
                              for x in ("iran", "hormuz", "geopolitic", "china", "taiwan", "ukraine", "russia", "israel", "fed"))]
ex = (geo or pref or tasks)[0]
ctx = build_context(w, ex, k=8)
txt = ctx.render(max_rules=220).splitlines()
txt = [line if len(line) < 150 else line[:147] + "..." for line in txt][:22]
open(os.path.join(out, "example_context.txt"), "w").write("\n".join(txt) + f"\n\n[hidden truth: {ex.truth:.3f}]\n")

json.dump({"data": data, "results": results}, open(os.path.join(out, "real_gate.json"), "w"), indent=1, default=str)

# ---- figure
import subprocess

subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_fig_gate.py"), out], check=True)
print("done")
