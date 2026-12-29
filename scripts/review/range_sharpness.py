"""Range sharpness from the saved fresh-window task records (review item 4).

Reads only eval/results/fresh-v1.1-none.json (no re-run, no store access, no `implied` imports).

The frozen pipeline saved only the displayed range, which is the raw input + model spread widened by
the dev-fitted padding (0.166) on each side and clipped to [0, 1], rounded to 4 dp
(src/implied/app/pipeline.py: `ans.range = (round(max(min(ps) - pad, 0), 4), round(min(max(ps) + pad, 1), 4))`).
The raw spread is therefore recovered exactly (to 5e-5) on every side that was not clipped. On a clipped
side the raw end is only bounded: raw_lo in [0, min(p, pad)] when lo == 0, raw_hi in [max(p, 1 - pad), 1]
when hi == 1, because the raw spread always contains the point estimate p. Hit rates and median widths are
reported as [lower, upper] bounds over that ambiguity; when they coincide a single number is shown.

Usage: python scripts/review/range_sharpness.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

COHORTS = {"new_events": "New events (strict D-22)",
           "continuing_events": "Continuing events, unseen dates (temporal holdout only)"}
ARMS = {"app": "Calculator-only", "app_fallback": "Calculator+fallback"}
TOL = 6e-5  # 4-dp rounding of the saved range plus the evaluator's 1e-9 tolerance


def raw_bounds(sys_rec: dict, pad: float):
    """Return ((lo_min, lo_max), (hi_min, hi_max)) for the raw spread, or None if no range was shown."""
    rg = sys_rec.get("range")
    if not rg:
        return None
    lo, hi = rg
    if sys_rec.get("family") == "prior":  # the pipeline does not pad prior-only answers
        return (lo, lo), (hi, hi)
    p = sys_rec["p"]
    lo_b = (lo + pad, lo + pad) if lo > 0 else (0.0, min(p, pad))
    hi_b = (hi - pad, hi - pad) if hi < 1 else (max(p, 1 - pad), 1.0)
    return lo_b, hi_b


def boot(v, clusters, n_boot=2000, seed=0):
    v = np.asarray(v, float)
    g = defaultdict(list)
    for i, c in enumerate(clusters):
        g[c].append(i)
    idx = list(g.values())
    sums, cnts = np.array([v[x].sum() for x in idx]), np.array([len(x) for x in idx])
    pick = np.random.default_rng(seed).integers(0, len(idx), size=(n_boot, len(idx)))
    b = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def pp(x):
    return f"{100 * x:.1f}"


def span(a, b, fmt):
    return fmt(a) if abs(a - b) < 1e-9 else f"{fmt(a)}–{fmt(b)}"


def analyse(rows, arm, pad, unclipped_only=False):
    sure, maybe, padded_in, ev = [], [], [], []
    w_raw_min, w_raw_max, w_pad = [], [], []
    clipped = prior = 0
    for r in rows:
        s = r["systems"][arm]
        b = raw_bounds(s, pad)
        if b is None:
            continue
        (lo_min, lo_max), (hi_min, hi_max) = b
        if unclipped_only and (lo_min != lo_max or hi_min != hi_max):
            continue
        y = r["truth"]
        sure.append(lo_max - TOL <= y <= hi_min + TOL)   # inside every raw spread consistent with the record
        maybe.append(lo_min - TOL <= y <= hi_max + TOL)  # inside at least one
        lo, hi = s["range"]
        padded_in.append(lo - 1e-9 <= y <= hi + 1e-9)
        w_pad.append(hi - lo)
        w_raw_min.append(max(hi_min - lo_max, 0.0))
        w_raw_max.append(hi_max - lo_min)
        clipped += (lo_min != lo_max) or (hi_min != hi_max)
        prior += s.get("family") == "prior"
        ev.append(r["event"])
    n = len(sure)
    return {
        "n": n, "events": len(set(ev)), "clipped": clipped, "prior": prior,
        "raw_hit": (sum(sure) / n, sum(maybe) / n), "raw_hit_k": (sum(sure), sum(maybe)),
        "raw_hit_ci": (boot(sure, ev), boot(maybe, ev)),
        "pad_hit": sum(padded_in) / n, "pad_hit_k": sum(padded_in), "pad_hit_ci": boot(padded_in, ev),
        "raw_width": (float(np.median(w_raw_min)), float(np.median(w_raw_max))),
        "pad_width": float(np.median(w_pad)),
    }


def main():
    d = json.loads(Path("eval/results/fresh-v1.1-none.json").read_text(encoding="utf-8"))
    pad = d["meta"]["reconstruction_padding"]
    print(f"# Range sharpness, fresh window 13–27 Nov 2026 (saved records, padding ±{100 * pad:.1f} pp)\n")
    print("Raw = input + model spread recovered from the saved padded range. Ranges in a cell are bounds "
          "over sides clipped at 0 or 1 (see module docstring). Brackets: event-clustered 95% CI, "
          "2,000 draws, seed 0 (for a bounded rate, the lower CI of the lower bound and upper CI of the upper bound).\n")
    groups = [(c, COHORTS[c], [r for r in d["tasks"] if r["cohort"] == c]) for c in COHORTS]
    groups.append(("all", "Both cohorts", d["tasks"]))
    for unclipped in (False, True):
        if unclipped:
            print("\n## Exact subset: answers whose padded range was clipped on neither side\n")
            print("Here the raw spread is recovered exactly. The subset leans towards mid-range prices "
                  "(both ends at least 16.6 pp from 0 and 1), so it is not representative of all answers.\n")
        else:
            print("## All answered tasks (bounds where a side was clipped)\n")
        print("| Cohort | Arm | Answered · events | Clipped answers | Raw spread hit rate [95% CI] | "
              "Raw median width, pp | 90% band (dev-fitted) hit rate [95% CI] | Band median width, pp |")
        print("|---|---|---:|---:|---|---:|---|---:|")
        for _, label, rows in groups:
            for arm, alabel in ARMS.items():
                a = analyse(rows, arm, pad, unclipped_only=unclipped)
                lo_ci, hi_ci = a["raw_hit_ci"][0][0], a["raw_hit_ci"][1][1]
                raw_hit = (f"{span(a['raw_hit_k'][0], a['raw_hit_k'][1], str)}/{a['n']} · "
                           f"{span(*a['raw_hit'], pp)}% [{pp(lo_ci)}%, {pp(hi_ci)}%]")
                pad_hit = (f"{a['pad_hit_k']}/{a['n']} · {pp(a['pad_hit'])}% "
                           f"[{pp(a['pad_hit_ci'][0])}%, {pp(a['pad_hit_ci'][1])}%]")
                print(f"| {label} | {alabel} | {a['n']} · {a['events']} | {a['clipped']} | {raw_hit} | "
                      f"{span(*a['raw_width'], pp)} | {pad_hit} | {pp(a['pad_width'])} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
