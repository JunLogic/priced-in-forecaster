"""Minimum G3 size for H1 (v1.2 vs v1.1): the smallest N at which 1.13 x MDE < 0.07. TRAIN ONLY. Not a gate.

Used by the fallback rule in ``docs/build/G3_PREREG_DRAFT.md``. Reads ``runs/shrinkage/table_train.jsonl`` (built by
``build_table.py --split train``; git-ignored) and nothing from val, dev or December. Does not open pm.db.

1. d = KL(v1.1) - KL(v1.2) per train task, with v1.2 **out-of-fold**: the chosen option (logit, base rate, per
   stratum) refit inside each of the 5 event-grouped folds of ``cv.py`` (seed 0). Checked against
   ``eval/shrinkage/train_cv.json``.
2. SD of d and rho_boot (``g3_power.describe``: the intra-event correlation the G1/G2 event-clustered bootstrap
   implies, deff = 1 + (m_eff - 1) rho). ANOVA ICC p90 is the pessimistic sensitivity.
3. Projection (``G3_POWER_AND_CROSS_EVENT.md`` method): half-width = 1.96 SD / sqrt(N) sqrt(1 + (m_eff - 1) rho);
   MDE = (z_0.975 + z_0.8) / 1.96 x half-width (2.8016 SE, 95% CI lower bound > 0 at 80% power); x 1.13 for the
   percentile bootstrap. Event-balanced sampling: N tasks spread as equally as possible over E events, so
   m_eff ~ N / E. Reported for several E, because a short supply can mean fewer events as well as fewer tasks.

    python scripts/shrinkage/g3_min_n.py      -> eval/shrinkage/g3_min_n.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "posthoc"))
sys.path.insert(0, str(REPO / "scripts" / "shrinkage"))

from cv import N_FOLDS, fit, folds, klv, load, predict  # noqa: E402
from g3_power import ALPHAS, analytic_hw, describe, market_of, mde  # noqa: E402

TARGET = 0.07
BOOT_FACTOR = 1.13
RNG_SEED = 20261201
CHOSEN = ("logit", "base_rate", "per_stratum")
EVENTS = (237, 220, 200, 180, 150, 120, 100)  # 237 = dev-window builder at 3,200 tasks (g3_power.json supply)
N_MAX = 20000


def balanced(n: int, e: int) -> list:
    e = min(e, n)
    return [n // e + (1 if i < n % e else 0) for i in range(e)]


def threshold(sd: float, rho: float, sizes) -> float:
    return BOOT_FACTOR * mde(analytic_hw(sd, rho, sizes), ALPHAS["one_arm_a0.05"])


def min_n(sd: float, rho: float, e: int, step: int = 4) -> int | None:
    """Smallest N (a multiple of 4: equal strata) with 1.13 x MDE < TARGET, event-balanced over e events."""
    for n in range(step, N_MAX + 1, step):
        if threshold(sd, rho, balanced(n, e)) < TARGET:
            return n
    return None


def asymptote(sd: float, rho: float, e: int) -> float:
    """1.13 x MDE as N -> infinity with e events: 1.13 x 2.8016 x SD x sqrt(rho / e)."""
    k = mde(1.96, ALPHAS["one_arm_a0.05"])  # = z_0.975 + z_0.8
    return BOOT_FACTOR * k * sd * math.sqrt(rho / e)


def main() -> None:
    t0 = time.perf_counter()
    T = load("train")
    n = len(T["y"])
    fold = folds(T["event"])
    pred = np.empty(n)
    for k in range(N_FOLDS):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        pred[te] = predict(T, te, *CHOSEN, fit(T, tr, *CHOSEN))
    d = klv(T["y"], T["q"]) - klv(T["y"], pred)
    ref = json.load(open(REPO / "eval/shrinkage/train_cv.json", encoding="utf-8"))
    ref_mean = ref["train_breakdown_oof_chosen"]["overall"]["mean"]
    assert abs(float(d.mean()) - ref_mean) < 1e-9, (float(d.mean()), ref_mean)

    ev = list(T["event"])
    mk = [market_of(r["task_id"]) for r in T["rows"]]
    desc = describe(d, ev, mk, np.random.default_rng(RNG_SEED))
    sd, rho, rho_p90 = desc["sd_d"], desc["rho_boot"], max(0.0, desc["icc_p90"])

    rows = []
    for e in EVENTS:
        rows.append({"events": e,
                     "min_n_rho_boot": min_n(sd, rho, e), "asymptote_rho_boot": asymptote(sd, rho, e),
                     "min_n_icc_p90": min_n(sd, rho_p90, e), "asymptote_icc_p90": asymptote(sd, rho_p90, e)})
    at = {str(N): {"1.13xMDE_rho_boot": threshold(sd, rho, balanced(N, 237)),
                   "1.13xMDE_icc_p90": threshold(sd, rho_p90, balanced(N, 237))}
          for N in (400, 800, 1600, 3200)}
    # Sensitivity only (not the primary input): SD and rho_boot of the same d on the design sets, as already reported in
    # eval/shrinkage/valdev_report.json. No val/dev task file is opened here.
    vd = json.load(open(REPO / "eval/shrinkage/valdev_report.json", encoding="utf-8"))["splits"]
    design = {}
    for s in ("val", "dev"):
        p = vd[s]["power"]["overall"]
        design[s] = {"sd_d": p["sd_d"], "rho_boot": p["rho_boot"],
                     "min_n": {str(e): min_n(p["sd_d"], p["rho_boot"], e) for e in EVENTS},
                     "asymptote": {str(e): asymptote(p["sd_d"], p["rho_boot"], e) for e in EVENTS},
                     "1.13xMDE_at_237_events": {str(N): threshold(p["sd_d"], p["rho_boot"], balanced(N, 237))
                                                for N in (400, 800, 1600, 3200)}}
    out = {"label": "TRAIN ONLY, out-of-fold; a power projection for the G3 fallback rule, not a result",
           "definition": "d = KL(v1.1) - KL(v1.2 OOF) per train task; target: 1.13 x MDE < %.2f nats, MDE = 2.8016 SE "
                         "(95%% CI lower bound > 0, 80%% power), event-balanced sampling" % TARGET,
           "train": {"n": n, "events": desc["events"], "mean_d": float(d.mean()), "sd_d": sd,
                     "m_eff": desc["tasks_per_event_m_eff"], "halfwidth_clustered": desc["halfwidth_clustered"],
                     "halfwidth_iid": desc["halfwidth_iid"], "design_effect": desc["design_effect_boot"],
                     "rho_boot": rho, "icc_anova": desc["icc_anova"], "icc_p10": desc["icc_p10"],
                     "icc_p90": desc["icc_p90"]},
           "min_n_by_events": rows, "threshold_at_237_events": at,
           "sensitivity_design_sets": design,
           "seeds": {"folds": 0, "icc_resampling": RNG_SEED}, "seconds": time.perf_counter() - t0}
    path = REPO / "eval/shrinkage/g3_min_n.json"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["train"], indent=1))
    for r in rows:
        print(r)
    print(json.dumps(at, indent=1))
    print(json.dumps(design, indent=1))


if __name__ == "__main__":
    main()
