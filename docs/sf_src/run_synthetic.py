"""Synthetic validation numbers for the spec (known ground truth).

    python docs/sf_src/run_synthetic.py docs/sf_src/out
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import numpy as np

from implied.eval.metrics import paired_bootstrap
from implied.forecaster import (Executor, HeuristicPolicy, RandomPolicy, TaskBuilder, World, build_context, kl,
                                run_bestofn, summarise, validate_spec)
from implied.forecaster.synthetic import make_event_universe

out = sys.argv[1]
os.makedirs(out, exist_ok=True)


def pack(s):
    return {g: {k: ([v.mean_diff, v.ci_low, v.ci_high] if hasattr(v, "mean_diff") else v) for k, v in row.items()}
            for g, row in s.items()}


w = World(make_event_universe(seed=0, n_ladders=16, n_thresholds=10, n_partitions=8, n_isolated=24))
tasks = TaskBuilder(w, seed=0).build(300, modes=("masked", "forecast"), horizon_days=7, hide_event_frac=0.2)
res = {}
for pol, n in ((HeuristicPolicy(), 1), (RandomPolicy(seed=1), 16)):
    res[pol.name] = pack(summarise(run_bestofn(w, tasks, pol, n=n)))

# stale-target experiment: is there forecast-mode signal, and does fitted kappa capture it?
w2 = World(make_event_universe(seed=2, hazard_vol=0.25, stale_frac=0.6, n_partitions=0, n_isolated=0,
                               n_thresholds=0, n_ladders=24))
ts = TaskBuilder(w2, seed=0).build(240, modes=("forecast",), horizon_days=5, hide_event_frac=0.0)
ex = Executor(w2)
rows = {"stale": {"k1": [], "kfit": [], "noch": []}, "fresh": {"k1": [], "kfit": [], "noch": []}}
for t in ts:
    ctx = build_context(w2, t)
    rungs = [c.market_id for c in ctx.candidates if c.same_event]
    fresh = [r for r in rungs if w2.markets[r].raw["stale_every"] == 1] or rungs
    grp = "fresh" if w2.markets[t.target_id].raw["stale_every"] == 1 else "stale"
    for name, spec in (("noch", {"family": "nochange"}),
                       ("k1", {"family": "blend", "anchor": {"family": "ladder", "inputs": fresh}, "kappa": 1.0}),
                       ("kfit", {"family": "blend", "anchor": {"family": "ladder", "inputs": fresh}, "kappa": None})):
        sp = validate_spec(spec, ctx.allowed_ids, "forecast", t.target_id)
        rows[grp][name].append(kl(t.truth, ex.predict(sp, t)))
stale = {}
for grp, d in rows.items():
    base = np.array(d["noch"])
    stale[grp] = {"n": len(base), "base_kl": float(base.mean()),
                  "kappa1": list(vars(paired_bootstrap(base, np.array(d["k1"]))).values()),
                  "kappa_fit": list(vars(paired_bootstrap(base, np.array(d["kfit"]))).values())}
json.dump({"bestofn": res, "stale": stale, "n_tasks": len(tasks)}, open(os.path.join(out, "synthetic.json"), "w"), indent=1)
print(json.dumps(stale, indent=1))
print(json.dumps({k: {g: v["single"] for g, v in r.items()} for k, r in res.items()}, indent=1))
