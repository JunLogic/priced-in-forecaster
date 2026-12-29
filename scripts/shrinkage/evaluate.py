"""Step 2 report for heuristic v1.2 (D-45). DESCRIPTIVE: val and dev are design sets (D-37), looked at once.

Reads ``runs/shrinkage/table_{val,dev}.jsonl`` (``build_table.py --split val|dev``, which refuses unless the shrink is
frozen and re-checks that v1.1 reproduces the G1/G2 scorer's heuristic records) and the train CV output.

- delta = KL(v1.1) - KL(v1.2) per task (positive = v1.2 better), 95% event-clustered bootstrap (gates.cluster_bootstrap,
  2,000 draws, seed 0): overall, per stratum, siblings + hidden-event, per v1.1 spec kind, per |logit q| decile (decile
  edges from TRAIN q, frozen in eval/shrinkage/train_cv.json).
- SFT (cached G1/G2 predictions, no generation): the same frozen transform applied to p_sft by stratum (the chosen
  scope is per stratum, so it does not depend on the spec). Reported vs v1.1 and vs v1.2.
- Power read (``G3_POWER_AND_CROSS_EVENT.md`` method): SD of delta and rho_boot at 800 tasks; analytic half-width under
  the realistic December supply (B, builder event sizes from runs/posthoc/g3_supply.json) and under event-balanced
  sampling; MDE for one arm at alpha 0.05 = 2.80 SE, times 1.13 (bootstrap correction). Also the proportional-events
  task count N* at which 1.13 x MDE equals the observed gain.

    python scripts/shrinkage/evaluate.py     -> eval/shrinkage/valdev_report.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "posthoc"))
sys.path.insert(0, str(REPO / "scripts" / "shrinkage"))

from cv import breakdown, klv, load  # noqa: E402
from freeze import assert_frozen  # noqa: E402
from g3_power import ALPHAS, SIZES, analytic_hw, december_sizes, describe, market_of, mde  # noqa: E402
from posthoc_common import check_pm_db  # noqa: E402

from implied.forecaster.gates import BOOT_SEED, N_BOOT, cluster_bootstrap  # noqa: E402
from implied.forecaster.shrinkage import SHRINK_CONFIGS, shrink_prob  # noqa: E402

BOOT_FACTOR = 1.13
RNG_SEED = 20261201
GROUPS = ("overall", "siblings+hidden-event", "siblings", "hidden-event", "isolated", "ladder")


def v12_transform(p, strata):
    cfg = SHRINK_CONFIGS["v1.2"]
    lam, br = dict(cfg.params), dict(cfg.base_rates)
    return np.array([shrink_prob(x, br[s], lam[s], "logit") for x, s in zip(p, strata)])


def in_group(s, g):
    return g == "overall" or s == g or (g == "siblings+hidden-event" and s in ("siblings", "hidden-event"))


def power_read(T, delta, supply, rng) -> dict:
    out = {}
    for g in GROUPS:
        m = np.array([in_group(s, g) for s in T["stratum"]])
        d = delta[m]
        ev = [e for e, k in zip(T["event"], m) if k]
        mk = [market_of(r["task_id"]) for r, k in zip(T["rows"], m) if k]
        desc = describe(d, ev, mk, rng)
        gain = float(d.mean())
        cells = {}
        for n in SIZES:
            for w in ("dev", "val"):
                sizes = december_sizes(supply, w, n, g) if g != "overall" else december_sizes(supply, w, n, "overall")
                built = int(sum(sizes))
                eq = [built // len(sizes) + (1 if i < built % len(sizes) else 0) for i in range(len(sizes))]
                for label, sz in (("B", sizes), ("B_event_balanced", eq)):
                    hw = analytic_hw(desc["sd_d"], desc["rho_boot"], sz)
                    mm = mde(hw, ALPHAS["one_arm_a0.05"])
                    cells[f"{n}|{w}|{label}"] = {"tasks_buildable": built, "events": len(sz), "halfwidth": hw,
                                                 "mde": mm, "mde_x1.13": BOOT_FACTOR * mm,
                                                 "passes": bool(gain > BOOT_FACTOR * mm)}
        # proportional events (scenario A analytic): hw scales as 1/sqrt(N)
        hw800 = desc["halfwidth_clustered"] * np.sqrt(len(d) / (800 * len(d) / len(delta)))
        m800 = BOOT_FACTOR * mde(hw800, ALPHAS["one_arm_a0.05"])
        n_star = 800 * (m800 / gain) ** 2 if gain > 0 else None
        out[g] = {"n_tasks_here": int(len(d)), "events": desc["events"], "gain": gain, "sd_d": desc["sd_d"],
                  "share_d_zero": desc["share_d_zero"], "rho_boot": desc["rho_boot"],
                  "halfwidth_observed": desc["halfwidth_clustered"],
                  "proportional_events_total_tasks_needed": n_star, "december": cells}
    return out


def main() -> None:
    frozen = assert_frozen()
    before = check_pm_db()
    t0 = time.perf_counter()
    cvres = json.load(open(REPO / "eval/shrinkage/train_cv.json", encoding="utf-8"))
    edges = cvres["abs_logit_q_decile_edges_train"]
    supply = json.load(open(REPO / "runs/posthoc/g3_supply.json", encoding="utf-8"))
    rng = np.random.default_rng(RNG_SEED)
    res = {"label": "DESCRIPTIVE: val and dev are design sets (D-37), each looked at once after the freeze; only G3 "
                    "December is a test.", "freeze_commit": frozen,
           "definition": "delta = KL(v1.1) - KL(v1.2) per task, positive = v1.2 better",
           "bootstrap": {"draws": N_BOOT, "seed": BOOT_SEED, "cluster": "event"}, "power_rng_seed": RNG_SEED,
           "power_boot_factor": BOOT_FACTOR, "splits": {}}
    for split in ("val", "dev"):
        T = load(split)
        rows = T["rows"]
        q12 = np.array([r["q_v12"] for r in rows])
        # the vectorised frozen transform must reproduce the executor's v1.2 prediction
        exp = np.where(T["fallback"], T["q"], v12_transform(T["q"], T["stratum"]))
        assert np.max(np.abs(exp - q12)) < 1e-9, "v1.2 executor != frozen transform"
        k11, k12 = klv(T["y"], T["q"]), klv(T["y"], q12)
        assert np.max(np.abs(k11 - np.array([r["kl_heuristic_record"] for r in rows]))) < 1e-9
        delta = k11 - k12
        ev = np.array(T["event"], dtype=object)
        out = {"n": len(rows), "events": len(set(T["event"])), "mean_kl_v11": float(k11.mean()),
               "mean_kl_v12": float(k12.mean()), "kinds": {k: int((T["kind"] == k).sum()) for k in set(T["kind"])},
               "v12_vs_v11": breakdown(T, delta, edges)}
        m = np.isin(T["stratum"], ["siblings", "hidden-event"])
        out["v12_vs_v11"]["siblings+hidden-event"] = cluster_bootstrap(delta[m], ev[m], N_BOOT, BOOT_SEED)
        # SFT, descriptive
        ps = np.array([r["p_sft"] for r in rows])
        ksft = klv(T["y"], ps)
        assert np.max(np.abs(ksft - np.array([r["kl_sft"] for r in rows]))) < 1e-9
        ksft12 = klv(T["y"], v12_transform(ps, T["stratum"]))
        out["sft"] = {
            "sft_raw_vs_v11": breakdown(T, k11 - ksft, edges),
            "sft_shrunk_vs_v11": breakdown(T, k11 - ksft12, edges),
            "sft_shrunk_vs_v12": breakdown(T, k12 - ksft12, edges),
            "sft_raw_vs_v12": breakdown(T, k12 - ksft, edges),
        }
        out["power"] = power_read(T, delta, supply, rng)
        res["splits"][split] = out
        o = out["v12_vs_v11"]
        print(split, {k: f"{v['mean']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]" for k, v in o.items()
                      if k == "overall" or k.startswith("stratum") or k.startswith("siblings")}, flush=True)
    res["seconds"] = time.perf_counter() - t0
    res["pm_db_sha256"] = {"before": before, "after": check_pm_db()}
    p = REPO / "eval/shrinkage/valdev_report.json"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    print(f"done {res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
