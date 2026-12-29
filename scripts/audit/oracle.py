"""Q4 (oracle half): the most a perfectly curated spec-writer could gain over v1.2 on train. UPPER BOUNDS (use the truth).

    .venv/Scripts/python scripts/audit/oracle.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import EVAL, STRATA, check_db, ci, out_json  # noqa: E402
from cand_matrix import Table, load_rows  # noqa: E402

import numpy as np  # noqa: E402

GROUPS = ("overall", "siblings+hidden-event", *STRATA)


def mask(T, g):
    if g == "overall":
        return np.ones(T.n, bool)
    if g == "siblings+hidden-event":
        return np.isin(T.st, ("siblings", "hidden-event"))
    return T.st == g


def main() -> None:
    before = check_db()
    T = Table(load_rows())
    res = {"label": "TRAIN ONLY. ORACLE = per-task best candidate by train truth: an UPPER BOUND, not a model.",
           "gain_definition": "mean(KL_v1.2 - KL_oracle) >= 0, 95% event-clustered bootstrap (2,000 draws, seed 0)",
           "h2_thresholds_mc_spike": {"overall": 0.0126, "siblings+hidden-event": 0.0188,
                                      "source": "MC_SPIKE.md sec. 5 (1.13 x MDE, 3,200 tasks, event-balanced, M4s)"},
           "kinds": {}}
    for kind in ("all", "structured", "menu"):
        best, names, ncand = T.oracle(kind)
        gain = T.kl["v1.2"] - best
        out = {"mean_candidates_per_task": float(ncand.mean()), "groups": {}}
        for g in GROUPS:
            m = mask(T, g)
            e = [x for x, k in zip(T.ev, m) if k]
            out["groups"][g] = {"n": int(m.sum()), "events": len(set(e)), "mean_kl_v1.2": float(T.kl["v1.2"][m].mean()),
                                "mean_kl_oracle": float(best[m].mean()), "oracle_gain_vs_v1.2": ci(gain[m], e),
                                "share_tasks_oracle_beats_v1.2_by_>0.01": float((gain[m] > 0.01).mean()),
                                "share_tasks_v1.2_is_best": float((gain[m] <= 1e-12).mean())}
        wc = Counter()
        for nm, g_ in zip(names, gain):
            if g_ > 1e-12:
                wc[("copy:*" if nm.startswith("copy:") else nm.split("|")[0].split(":")[0]) + ("|s" if nm.endswith("|s") else "|raw")] += 1
        out["winner_kind_among_tasks_where_oracle_beats_v1.2"] = dict(wc.most_common())
        res["kinds"][kind] = out
        print(kind, {g: round(out["groups"][g]["oracle_gain_vs_v1.2"]["mean"], 4) for g in GROUPS}, flush=True)
    # share of the 'all' oracle gain that a copy of a single market supplies, per stratum
    b_all, n_all, _ = T.oracle("all")
    b_str, _, _ = T.oracle("structured")
    res["copy_lottery_share_of_all_oracle_gain"] = {
        g: float(((T.kl["v1.2"] - b_all)[mask(T, g)].mean() - (T.kl["v1.2"] - b_str)[mask(T, g)].mean()) / max(1e-12, (T.kl["v1.2"] - b_all)[mask(T, g)].mean()))
        for g in GROUPS}
    res["placebo_all_oracle_gain_vs_v1.2"] = placebo(T, 0)
    print("placebo", {g: round(v["mean"], 4) for g, v in res["placebo_all_oracle_gain_vs_v1.2"].items()})
    res["placebo_curve_gain_by_K_random_candidates"] = placebo_curve(T, seed=0)
    print("curve", {k: round(v["overall"], 4) for k, v in res["placebo_curve_gain_by_K_random_candidates"].items()})
    res["pm_db_sha256_before"], res["pm_db_sha256_after"] = before, check_db()
    out_json(EVAL / "q4_oracle.json", res)



def placebo(T, seed: int = 0) -> dict:
    """Noise floor of the 'all' oracle. Replace every task's real single-market copies by the same number of PLACEBO
    copies: prices of random context markets of other tasks of the same stratum from OTHER events (no relation to this
    task). The non-copy candidates (v1.1, nearest, base, ladder, partition) stay real. If a real-copy oracle gain is not
    clearly above the placebo gain, it is mostly the luck of taking a minimum over many candidates."""
    from audit_common import V12_BASE, V12_LAMBDA, kl_vec, shrink
    from cand_matrix import full_candidates

    rng = np.random.default_rng(seed)
    pool = {s: ([], []) for s in STRATA}
    for r in T.rows:
        for c in r["ctx"]:
            pool[r["stratum"]][0].append(c["p"])
            pool[r["stratum"]][1].append(r["event"])
    pool = {s: (np.array(p), np.array(e)) for s, (p, e) in pool.items()}
    best = np.full(T.n, np.inf)
    for i, r in enumerate(T.rows):
        cand = {k: v for k, v in full_candidates(r).items() if not k.startswith("copy:")}
        cand["base"] = V12_BASE[r["stratum"]]
        n_copy = len(r["ctx"])
        P, E = pool[r["stratum"]]
        ok = np.flatnonzero(E != r["event"])
        pick = P[rng.choice(ok, size=n_copy, replace=False)]
        raw = np.concatenate([np.array(list(cand.values())), pick])
        sh = shrink(raw, [r["stratum"]] * len(raw), V12_LAMBDA, V12_BASE)
        best[i] = min(kl_vec(r["y"], raw).min(), kl_vec(r["y"], sh).min())
    gain = np.maximum(T.kl["v1.2"] - best, 0)
    out = {}
    for g in GROUPS:
        m = mask(T, g)
        out[g] = ci(gain[m], [x for x, k in zip(T.ev, m) if k])
    return out



def placebo_curve(T, ks=(1, 2, 4, 8, 16, 32, 64), seed: int = 0) -> dict:
    """Oracle gain over v1.2 from K PLACEBO candidates alone (random context prices of other-event, same-stratum tasks, each
    raw and v1.2-shrunk, so 2K candidates). The pure luck of a minimum over candidates, as a function of K."""
    from audit_common import V12_BASE, V12_LAMBDA, kl_vec, shrink

    rng = np.random.default_rng(seed)
    pool = {s: ([], []) for s in STRATA}
    for r in T.rows:
        for c in r["ctx"]:
            pool[r["stratum"]][0].append(c["p"])
            pool[r["stratum"]][1].append(r["event"])
    pool = {s: (np.array(p), np.array(e)) for s, (p, e) in pool.items()}
    out = {}
    for K in ks:
        gain = np.zeros(T.n)
        for i, r in enumerate(T.rows):
            P, E = pool[r["stratum"]]
            ok = np.flatnonzero(E != r["event"])
            raw = P[rng.choice(ok, size=K, replace=False)]
            sh = shrink(raw, [r["stratum"]] * K, V12_LAMBDA, V12_BASE)
            gain[i] = max(0.0, T.kl["v1.2"][i] - min(kl_vec(r["y"], raw).min(), kl_vec(r["y"], sh).min()))
        out[str(K)] = {g: ci(gain[mask(T, g)], [x for x, k in zip(T.ev, mask(T, g)) if k])["mean"] for g in GROUPS}
    return out


if __name__ == "__main__":
    main()
