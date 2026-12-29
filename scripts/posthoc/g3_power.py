"""PART 1, POST-HOC, DESCRIPTIVE, not a gate: G3 power analysis from the saved val/dev per-task records.

d = kl_heuristic - kl_arm per task (positive = arm better), as in G1/G2. Statistic and CI exactly as G1/G2:
``gates.cluster_bootstrap`` (event-clustered percentile bootstrap, 2,000 draws, seed 0).

1. Dispersion per arm x group: SD of d, events, tasks per event (mean and m_eff = sum n_e^2 / N), intra-event
   correlation (one-way ANOVA ICC; its 10-90% range over 200 event resamples, seed RNG_SEED), the bootstrap design
   effect (clustered / iid CI width, squared), and the within-event pair correlation split by same market vs
   different market.
2. Expected 95% CI half-width at 800 / 1,600 / 3,200 / 6,400 tasks:
   A. "proportional events" (as asked): events scale with tasks, same tasks-per-event mix. R_SIM datasets per
      cell, each a with-replacement draw of round(E x N / 800) whole events from the arm's records, each run
      through ``cluster_bootstrap`` exactly as G1/G2; mean half-width reported.
   B. "realistic December": the event-size mix the registered TaskBuilder actually produces on a month window
      when asked for N tasks (``runs/posthoc/g3_supply.json``: events saturate near 240). Analytic design-effect
      SE = SD / sqrt(N) x sqrt(1 + (m_eff - 1) x rho). Central rho = rho_boot, the value the G1/G2 bootstrap itself
      implies at 800 tasks ((deff - 1) / (m_eff - 1), floored at 0); pessimistic: the ANOVA ICC and its 90th
      percentile, floored at 0. Checked against scenario A, where both methods apply. Plus a two-stage resample (events, then tasks within the event, both
      with replacement), which overstates within-event correlation (pessimistic).
3. MDE for "CI lower bound > 0" at 80% power: (z_{1-a/2} + z_0.8) x SE, SE = half-width / 1.96; a = 0.05 (one arm)
   and a = 0.025 (Holm across two arms, worst step = Bonferroni). Empirical check: shift d by the MDE and count how
   often the bootstrap lower bound clears 0 (SFT dev overall, scenario A).
4. Ceiling comparison: the oracle-router ceilings of ROUTER_AND_FAILURES.md (eval/posthoc/oracle_ceiling.json),
   UPPER BOUNDS that use the outcome. Power at the ceiling = P(LB > 0) for an arm whose true mean is the ceiling,
   using the perfect router's own per-task gains max(d, 0) as its dispersion (the most favourable case).

Arms: SFT val, SFT dev (primary); SFT + partition-only guard (val, dev), GRPO dev, and the perfect SFT router
max(d, 0) (val, dev) as sensitivity.

    python scripts/posthoc/g3_power.py      -> eval/posthoc/g3_power.json
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from statistics import NormalDist

import numpy as np
from posthoc_common import REPO, STRATA, arm_records, check_pm_db, cluster_bootstrap, db_path, load_event_map, out_json

SIZES = (800, 1600, 3200, 6400)
BASE_N = 800
R_SIM = 100  # datasets per cell, scenario A
R_TWO_STAGE = 50
R_ICC = 200
R_POWER = 200
RNG_SEED = 20261201
Z = NormalDist().inv_cdf
Z80 = Z(0.8)
ALPHAS = {"one_arm_a0.05": 0.05, "holm_two_arms_a0.025": 0.025}
GROUPS = ("overall", *STRATA, "siblings+hidden-event")
ARMS = (("sft", "val"), ("sft", "dev"), ("sft_pguard", "val"), ("sft_pguard", "dev"), ("grpo", "dev"),
        ("sft_oracle_router", "val"), ("sft_oracle_router", "dev"))


def in_group(r: dict, g: str) -> bool:
    return g == "overall" or r["stratum"] == g or (g == "siblings+hidden-event" and r["stratum"] in ("siblings", "hidden-event"))


def market_of(task_id: str) -> str:
    return ":".join(task_id.split(":")[1:3])


def icc_anova(d: np.ndarray, ev: list) -> float:
    by = defaultdict(list)
    for x, e in zip(d, ev):
        by[e].append(x)
    k, n = len(by), len(d)
    if k < 2 or n <= k:
        return float("nan")
    mu = d.mean()
    sizes = np.array([len(v) for v in by.values()])
    means = np.array([np.mean(v) for v in by.values()])
    ssb = float((sizes * (means - mu) ** 2).sum())
    ssw = float(sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in by.values()))
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    den = msb + (n0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else float("nan")


def pair_corr(d: np.ndarray, ev: list, mk: list) -> dict:
    """Moment estimate of the within-event pair correlation, split by same market (other day) vs other market."""
    mu, var = d.mean(), d.var()
    by = defaultdict(list)
    for i, e in enumerate(ev):
        by[e].append(i)
    acc = {"same_market": [0.0, 0], "other_market": [0.0, 0]}
    for idx in by.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                key = "same_market" if mk[i] == mk[j] else "other_market"
                acc[key][0] += (d[i] - mu) * (d[j] - mu)
                acc[key][1] += 1
    return {k: {"pairs": n, "corr": (s / n / var) if n and var > 0 else None} for k, (s, n) in acc.items()}


def halfwidth(d, ev, level=0.95) -> float:
    b = cluster_bootstrap(d, ev, 2000, 0, level)
    return (b["hi"] - b["lo"]) / 2


def describe(d: np.ndarray, ev: list, mk: list, rng) -> dict:
    sizes = np.array(list(_sizes(ev).values()))
    hw_c = halfwidth(d, ev)
    hw_i = halfwidth(d, list(range(len(d))))
    evs = list(_sizes(ev))
    by = defaultdict(list)
    for i, e in enumerate(ev):
        by[e].append(i)
    iccs = []
    for _ in range(R_ICC):
        pick = rng.integers(0, len(evs), len(evs))
        idx = [i for p in pick for i in by[evs[p]]]
        iccs.append(icc_anova(d[idx], [f"{k}:{evs[p]}" for k, p in enumerate(pick) for _ in by[evs[p]]]))
    iccs = np.array([x for x in iccs if np.isfinite(x)])
    return {"n": len(d), "events": len(sizes), "tasks_per_event_mean": float(sizes.mean()),
            "tasks_per_event_m_eff": float((sizes ** 2).sum() / sizes.sum()), "tasks_per_event_max": int(sizes.max()),
            "mean_d": float(d.mean()), "sd_d": float(d.std(ddof=1)), "share_d_zero": float((np.abs(d) <= 1e-9).mean()),
            "icc_anova": icc_anova(d, ev), "icc_p10": float(np.quantile(iccs, 0.1)), "icc_p90": float(np.quantile(iccs, 0.9)),
            "halfwidth_clustered": hw_c, "halfwidth_iid": hw_i, "design_effect_boot": (hw_c / hw_i) ** 2 if hw_i else None,
            "rho_boot": rho_boot(hw_c, hw_i, sizes), "pair_corr": pair_corr(d, ev, mk)}


def rho_boot(hw_c: float, hw_i: float, sizes) -> float:
    """Intra-event correlation implied by the G1/G2 bootstrap itself: deff = 1 + (m_eff - 1) rho, floored at 0.
    Used as the central value for projections because it reproduces the observed 800-task CI width exactly; the
    ANOVA ICC is unstable under the heavy-tailed d (it can be negative or dominated by one event)."""
    sizes = np.asarray(sizes, float)
    m_eff = (sizes ** 2).sum() / sizes.sum()
    if not hw_i or m_eff <= 1:
        return 0.0
    return float(max(0.0, ((hw_c / hw_i) ** 2 - 1) / (m_eff - 1)))


def _sizes(ev):
    c = defaultdict(int)
    for e in ev:
        c[e] += 1
    return c


def scenario_a(d, ev, n_target, rng, shift=0.0, level=0.95, reps=R_SIM, return_lb=False):
    by = defaultdict(list)
    for i, e in enumerate(ev):
        by[e].append(i)
    evs = list(by)
    E = max(2, round(len(evs) * n_target / len(d)))
    out = []
    for _ in range(reps):
        pick = rng.integers(0, len(evs), E)
        idx = [i for p in pick for i in by[evs[p]]]
        cl = [k for k, p in enumerate(pick) for _ in by[evs[p]]]
        b = cluster_bootstrap(d[idx] + shift, cl, 2000, 0, level)
        out.append(b["lo"] if return_lb else (b["hi"] - b["lo"]) / 2)
    return np.array(out), E


def analytic_hw(sd, icc, sizes) -> float:
    sizes = np.asarray(sizes, float)
    n = sizes.sum()
    m_eff = (sizes ** 2).sum() / n
    return 1.96 * sd / np.sqrt(n) * np.sqrt(max(0.0, 1 + (m_eff - 1) * icc))


def two_stage(d, ev, sizes, rng, reps=R_TWO_STAGE) -> float:
    by = defaultdict(list)
    for i, e in enumerate(ev):
        by[e].append(i)
    evs = list(by)
    out = []
    for _ in range(reps):
        vals, cl = [], []
        for k, s in enumerate(sizes):
            members = by[evs[int(rng.integers(len(evs)))]]
            vals.extend(d[rng.choice(members, s, replace=True)])
            cl.extend([k] * s)
        out.append(halfwidth(np.array(vals), cl))
    return float(np.mean(out))


def mde(hw: float, alpha: float) -> float:
    return (Z(1 - alpha / 2) + Z80) * hw / 1.96


def power_at(mu: float, hw: float, alpha: float) -> float:
    se = hw / 1.96
    return float(NormalDist().cdf(mu / se - Z(1 - alpha / 2))) if se > 0 else 1.0


def december_sizes(supply: dict, window: str, n: int, g: str) -> list:
    b = supply["builder"][window][str(n)]
    if g == "siblings+hidden-event":
        return b["siblings"]["event_sizes"] + b["hidden-event"]["event_sizes"]
    return b[g]["event_sizes"]


def main() -> None:
    before = check_pm_db()
    t0 = time.perf_counter()
    rng = np.random.default_rng(RNG_SEED)
    event_of = load_event_map(db_path())
    supply = json.load(open(REPO / "runs/posthoc/g3_supply.json", encoding="utf-8"))
    ceiling = json.load(open(REPO / "eval/posthoc/oracle_ceiling.json", encoding="utf-8"))
    res = {"label": "POST-HOC, DESCRIPTIVE, not a gate; val and dev are design sets (D-37). Ceilings are oracle UPPER "
                    "BOUNDS (they use the outcome).",
           "definition": "d = kl_heuristic - kl_arm per task, positive = arm better; G1/G2 statistic: event-clustered "
                         "percentile bootstrap (gates.cluster_bootstrap, 2000 draws, seed 0)",
           "seeds": {"rng": RNG_SEED, "bootstrap": 0}, "reps": {"scenario_A": R_SIM, "two_stage": R_TWO_STAGE,
                                                                "icc_resamples": R_ICC, "power_check": R_POWER},
           "mde_multiplier": {k: Z(1 - a / 2) + Z80 for k, a in ALPHAS.items()},
           "supply": {"monthly_eligible": supply["monthly"], "including_sports": supply["including_sports"],
                      "builder": {w: {n: {g: {k: v for k, v in x.items() if k != "event_sizes"} | {
                          "m_eff": sum(s * s for s in x["event_sizes"]) / max(1, x["built"])} for g, x in by.items()}
                          for n, by in ws.items()} for w, ws in supply["builder"].items()}},
           "arms": {}}
    data = {}
    for arm, split in ARMS:
        base = "sft" if arm == "sft_oracle_router" else arm
        recs = arm_records(base, split, event_of)
        if arm == "sft_oracle_router":
            for r in recs:
                r["d"] = max(r["d"], 0.0)
        data[(arm, split)] = recs
        out = {}
        for g in GROUPS:
            rs = [r for r in recs if in_group(r, g)]
            d = np.array([r["d"] for r in rs])
            ev = [r["event"] for r in rs]
            mk = [market_of(r["task_id"]) for r in rs]
            desc = describe(d, ev, mk, rng)
            frac = len(rs) / BASE_N
            proj = {}
            for n in SIZES:
                ng = round(n * frac)
                hws, E = scenario_a(d, ev, ng, rng)
                hw_a = float(hws.mean())
                cell = {"tasks": ng, "A_proportional": {"events": E, "halfwidth": hw_a,
                                                        "halfwidth_analytic_rho_boot": analytic_hw(
                                                            desc["sd_d"], desc["rho_boot"], list(_sizes(ev).values()))
                                                        * np.sqrt(len(rs) / ng)}}
                cell["A_proportional"]["mde"] = {k: mde(hw_a, a) for k, a in ALPHAS.items()}
                for w in ("dev", "val"):
                    sizes = december_sizes(supply, w, n, g)
                    built = int(sum(sizes))
                    hw_c = analytic_hw(desc["sd_d"], desc["rho_boot"], sizes)
                    hw_an = analytic_hw(desc["sd_d"], max(0.0, desc["icc_anova"]), sizes)
                    hw_hi = analytic_hw(desc["sd_d"], max(0.0, desc["icc_p90"]), sizes)
                    c = {"tasks_buildable": built, "events": len(sizes),
                         "m_eff": float(sum(s * s for s in sizes) / built),
                         "halfwidth_rho_boot": hw_c, "halfwidth_icc_anova": hw_an, "halfwidth_icc_p90": hw_hi,
                         "mde": {k: mde(hw_c, a) for k, a in ALPHAS.items()},
                         "mde_icc_anova": {k: mde(hw_an, a) for k, a in ALPHAS.items()},
                         "mde_icc_p90": {k: mde(hw_hi, a) for k, a in ALPHAS.items()}}
                    # design option: same tasks and events, but equal tasks per event (event-first sampling)
                    eq = [built // len(sizes) + (1 if i < built % len(sizes) else 0) for i in range(len(sizes))]
                    hw_eq = analytic_hw(desc["sd_d"], desc["rho_boot"], eq)
                    c["halfwidth_rho_boot_equal_event_sizes"] = hw_eq
                    c["mde_equal_event_sizes"] = {k: mde(hw_eq, a) for k, a in ALPHAS.items()}
                    if (arm, split) in (("sft", "dev"), ("sft", "val"), ("sft_pguard", "dev")) and w == "dev":
                        c["halfwidth_two_stage_pessimistic"] = two_stage(d, ev, sizes, rng)
                    cell[f"B_december_like_{w}_window"] = c
                proj[str(n)] = cell
            desc["projection"] = proj
            out[g] = desc
            print(f"{arm}/{split} {g:22s} n {len(rs)} E {desc['events']} sd {desc['sd_d']:.3f} icc {desc['icc_anova']:+.3f} "
                  f"deff {desc['design_effect_boot']:.2f} hw800 {desc['halfwidth_clustered']:.3f} "
                  f"A6400 {proj['6400']['A_proportional']['halfwidth']:.3f} "
                  f"rho {desc['rho_boot']:.3f} B6400 {proj['6400']['B_december_like_dev_window']['halfwidth_rho_boot']:.3f} "
                  f"[{time.perf_counter() - t0:.0f}s]", flush=True)
        res["arms"][f"{arm}/{split}"] = out
    # empirical power check of the normal MDE formula (SFT dev overall, scenario A)
    recs = data[("sft", "dev")]
    d = np.array([r["d"] for r in recs]); d0 = d - d.mean()  # centre: true mean 0, then shift by the MDE
    ev = [r["event"] for r in recs]
    chk = {}
    for n in (800, 3200):
        for k, a in ALPHAS.items():
            m = res["arms"]["sft/dev"]["overall"]["projection"][str(n)]["A_proportional"]["mde"][k]
            lbs, _ = scenario_a(d0, ev, n, rng, shift=m, level=1 - a, reps=R_POWER, return_lb=True)
            chk[f"{n}:{k}"] = {"mde": m, "empirical_power": float((lbs > 0).mean())}
    res["power_check_sft_dev_overall"] = chk
    # ceiling comparison
    ceil = {}
    for key, arms_ in (("sft/val", "sft/val"), ("sft/dev", "sft/dev"), ("grpo/dev", "grpo/dev"),
                       ("sft_pguard/dev", "sft_pguard/dev")):
        a = ceiling["arms"][arms_]
        ceil[key] = {g: a["overall" if g == "overall" else f"stratum:{g}"]["oracle_gain"]["mean"] for g in ("overall", *STRATA)}
    ceil["dev_best_of_heuristic_sft_grpo"] = {g: ceiling["dev:oracle_best_of_heuristic_sft_grpo"][
        "overall" if g == "overall" else f"stratum:{g}"]["mean"] for g in ("overall", *STRATA)}
    pw = {}
    for cname, cv in ceil.items():
        for g in ("overall", "siblings", "hidden-event"):
            split = "val" if cname == "sft/val" else "dev"
            src = res["arms"][f"sft_oracle_router/{split}"][g]["projection"]
            for n in SIZES:
                hw_a = src[str(n)]["A_proportional"]["halfwidth"]
                hw_b = src[str(n)]["B_december_like_dev_window"]["halfwidth_rho_boot"]
                pw[f"{cname}|{g}|{n}"] = {"ceiling": cv[g], **{
                    f"power_{sc}_{k}": power_at(cv[g], hw, a) for sc, hw in (("A", hw_a), ("B", hw_b))
                    for k, a in ALPHAS.items()}}
    # power at the ceiling with a REAL arm's dispersion (an arm with that mean but SFT-like / guarded-like spread)
    pw2 = {}
    for cname in ("sft/val", "sft/dev", "sft_pguard/dev", "grpo/dev", "dev_best_of_heuristic_sft_grpo"):
        for disp in ("sft", "sft_pguard"):
            split = "val" if cname == "sft/val" else "dev"
            for g in ("overall", "siblings", "hidden-event"):
                src = res["arms"][f"{disp}/{split}"][g]["projection"]
                for n in SIZES:
                    hw_a = src[str(n)]["A_proportional"]["halfwidth"]
                    hw_b = src[str(n)]["B_december_like_dev_window"]["halfwidth_rho_boot"]
                    pw2[f"{cname}|disp={disp}/{split}|{g}|{n}"] = {"ceiling": ceil[cname][g], **{
                        f"power_{sc}_{k}": power_at(ceil[cname][g], hw, a) for sc, hw in (("A", hw_a), ("B", hw_b))
                        for k, a in ALPHAS.items()}}
    res["power_at_ceiling_real_arm_dispersion"] = pw2
    # normal-formula MDE vs empirical: factor that brings the empirical power to ~0.8 (rough, from the check above)
    res["empirical_mde_factor_note"] = ("at the normal-formula MDE the bootstrap LB > 0 in ~70% of datasets (not 80%); "
                                        "(z_a + z_0.8) / (z_a + Phi^-1(0.70)) = about 1.13 is the rough correction")
    res["ceilings_upper_bounds"] = ceil
    res["power_at_ceiling_perfect_router_dispersion"] = pw
    res["seconds"] = time.perf_counter() - t0
    res["pm_db_sha256"] = {"before": before, "after": check_pm_db()}
    out_json("eval/posthoc/g3_power.json", res)
    print(json.dumps(chk), f"{res['seconds']:.0f} s")


if __name__ == "__main__":
    main()
