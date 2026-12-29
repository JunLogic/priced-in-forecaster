"""Train-only selection for the MC spike: event-grouped CV, the frozen configuration and the kill-rule MDEs.

    .venv/Scripts/python src/spikes/mc/fit.py

Reads runs/mc/preds_train.jsonl (build.py). Writes eval/mc/train_cv.json and eval/mc/frozen.json.

* M3 / M4: the config with the lowest mean KL. Out-of-fold (OOF): chosen on 4 folds, scored on the 5th; frozen: chosen
  on all train.
* M3s / M4s: for every config, one lambda per stratum (grid 0..1 by 0.05) for the logit temper toward the stratum base
  rate b_s (the frozen v1.2 anchors); the config with the lowest post-shrink KL. OOF as above; frozen: refit on all
  train.
* MDE for H2 (learned arm vs v1.2), per method and group, from the OOF d = KL(M2) - KL(method) on train: SD and
  rho_boot (G3_POWER_AND_CROSS_EVENT.md 1.1), projected to the planned G3 design (D-45: 3,200 tasks, event-balanced,
  dev-window event supply from eval/posthoc/g3_power.json), one arm at alpha 0.05 (fixed-sequence testing, D-45),
  80% power, times 1.13.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from implied.forecaster.exclusions import check_rows  # noqa: E402
from mc_common import (BOOT_FACTOR, EVAL, GROUPS, LAMBDA_GRID, LEARNED, NAMED_GROUPS, REPO, RUNS, STRATA,  # noqa: E402
                       USES_STRATUM_LABEL, V12_BASE, V12_BASE_6DP, V12_LAMBDA, analytic_mde, balanced_m_eff, boot_ci,
                       event_folds, fit_lambda, in_group, kl_vec, out_json, rho_boot, shrink)
from panel import EMB_MODEL, LOGIT_CLIP, M3_GRID, M3_TAU, M4_GRID, W_MAX, cfg_key  # noqa: E402

PLANNED_N = 3200  # D-45: pre-registration sized at >= 3,200 tasks, event-balanced
SUPPLY_WINDOW = "dev"  # dev-window builder event supply (as SHRINKAGE.md section 6)


def load_preds(split: str) -> dict:
    rows = [json.loads(x) for x in open(RUNS / f"preds_{split}.jsonl", encoding="utf-8")]
    m3k = [cfg_key(c) for c in M3_GRID]
    m4k = [cfg_key(c) for c in M4_GRID]
    return {"rows": rows, "y": np.array([r["y"] for r in rows]), "strata": np.array([r["stratum"] for r in rows]),
            "events": [r["event"] for r in rows], "p_m0": np.array([r["p_m0"] for r in rows]),
            "p_m1": np.array([r["p_m1"] for r in rows]), "M3": np.array([[r["m3"][k] for k in m3k] for r in rows]),
            "M4": np.array([[r["m4"][k] for k in m4k] for r in rows]), "m3_keys": m3k, "m4_keys": m4k}


def select_raw(y, P, train_mask) -> int:
    K = kl_vec(y[train_mask][:, None], P[train_mask])
    return int(np.argmin(K.mean(0)))


def select_shrunk(y, P, strata, train_mask) -> tuple[int, dict]:
    best, best_c, best_lam = np.inf, 0, None
    for c in range(P.shape[1]):
        lam = fit_lambda(y[train_mask], P[train_mask, c], strata[train_mask], V12_BASE)
        v = kl_vec(y[train_mask], shrink(P[train_mask, c], strata[train_mask], lam, V12_BASE)).mean()
        if v < best - 1e-12:
            best, best_c, best_lam = v, c, lam
    return best_c, best_lam


def cv_method(T, fam: str, shrunk: bool, folds) -> dict:
    y, P, st = T["y"], T[fam], T["strata"]
    keys = T["m3_keys"] if fam == "M3" else T["m4_keys"]
    oof = np.zeros(len(y))
    per_fold = []
    for f in range(folds.max() + 1):
        tr, te = folds != f, folds == f
        if shrunk:
            c, lam = select_shrunk(y, P, st, tr)
            oof[te] = shrink(P[te, c], st[te], lam, V12_BASE)
            per_fold.append({"config": keys[c], "lambda": lam})
        else:
            c = select_raw(y, P, tr)
            oof[te] = P[te, c]
            per_fold.append({"config": keys[c]})
    all_mask = np.ones(len(y), bool)
    if shrunk:
        c, lam = select_shrunk(y, P, st, all_mask)
        frozen = {"config": keys[c], "lambda": lam}
        insample = shrink(P[:, c], st, lam, V12_BASE)
    else:
        c = select_raw(y, P, all_mask)
        frozen = {"config": keys[c]}
        insample = P[:, c]
    return {"oof": oof, "per_fold": per_fold, "frozen": frozen, "insample": insample}


def supply_cells() -> dict:
    sup = json.load(open(REPO / "eval/posthoc/g3_power.json", encoding="utf-8"))["supply"]["builder"][SUPPLY_WINDOW]
    b = sup[str(PLANNED_N)]
    out = {"overall": (b["overall"]["built"], b["overall"]["events"], b["overall"]["m_eff"])}
    for s in STRATA:
        out[s] = (b[s]["built"], b[s]["events"], b[s]["m_eff"])
    n_sh = b["siblings"]["built"] + b["hidden-event"]["built"]
    m_sh = (b["siblings"]["m_eff"] * b["siblings"]["built"] + b["hidden-event"]["m_eff"] * b["hidden-event"]["built"]) / n_sh
    out["siblings+hidden-event"] = (n_sh, b["siblings"]["events"] + b["hidden-event"]["events"], m_sh)
    return out


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    T = load_preds("train")
    check_rows(T["rows"], "matrix-completion fit")  # predictions built before the guard (D-56)
    y, st, ev = T["y"], T["strata"], T["events"]
    folds = event_folds(ev)
    preds = {"M0": T["p_m0"], "M1": T["p_m1"], "M2": shrink(T["p_m1"], st, V12_LAMBDA, V12_BASE),
             "M2c": np.array([V12_BASE[s] for s in st])}
    m2_6dp = shrink(T["p_m1"], st, V12_LAMBDA, V12_BASE_6DP)
    cv = {}
    for name, fam, sh in (("M3", "M3", False), ("M3s", "M3", True), ("M4", "M4", False), ("M4s", "M4", True)):
        cv[name] = cv_method(T, fam, sh, folds)
        preds[name] = cv[name]["oof"]
        print(name, cv[name]["frozen"], f"OOF KL {kl_vec(y, cv[name]['oof']).mean():.4f}", flush=True)
    K = {m: kl_vec(y, p) for m, p in preds.items()}
    # descriptive train table (OOF for learned methods; M2 / M2c constants were chosen on train in-sample)
    table = {}
    for g in GROUPS:
        mk = np.array([in_group(s, g) for s in st])
        evg = [e for e, k in zip(ev, mk) if k]
        table[g] = {"n": int(mk.sum()), "events": len(set(evg)), "mean_kl": {m: float(K[m][mk].mean()) for m in K},
                    "delta_vs_M2": {m: boot_ci(K["M2"][mk] - K[m][mk], evg) for m in (*LEARNED, "M2c", "M1", "M0")},
                    "delta_vs_M1": {m: boot_ci(K["M1"][mk] - K[m][mk], evg) for m in (*LEARNED, "M2", "M2c", "M0")}}
    # MDE for H2 against M2 at the planned design
    cells = supply_cells()
    mde = {}
    for m in LEARNED:
        mde[m] = {}
        for g in GROUPS:
            mk = np.array([in_group(s, g) for s in st])
            evg = [e for e, k in zip(ev, mk) if k]
            d = K["M2"][mk] - K[m][mk]
            desc = rho_boot(d, evg)
            n, E, m_eff_b = cells[g]
            m_eff_bal = balanced_m_eff(n, E)
            mde[m][g] = {"train_oof": desc, "planned": {"n_tasks": n, "events": E, "window": SUPPLY_WINDOW},
                         "event_balanced": {"m_eff": m_eff_bal, **analytic_mde(desc["sd_d"], desc["rho_boot"], n, m_eff_bal)},
                         "B_builder_mix": {"m_eff": m_eff_b, **analytic_mde(desc["sd_d"], desc["rho_boot"], n, m_eff_b)}}
    base_rate_train = {s: float(y[st == s].mean()) for s in STRATA}
    frozen = {
        "label": "MC spike frozen configuration: chosen on train only (event-grouped 5-fold CV, seed 0)",
        "embedding_model": EMB_MODEL, "panel": {"W_max_days": W_MAX, "logit_clip": LOGIT_CLIP},
        "grids": {"M3": [cfg_key(c) for c in M3_GRID], "M3_tau": M3_TAU, "M4": [cfg_key(c) for c in M4_GRID],
                  "lambda": list(LAMBDA_GRID)},
        "M2_v12": {"lambda": V12_LAMBDA, "base": V12_BASE}, "M2c_base": V12_BASE,
        "methods": {m: cv[m]["frozen"] for m in LEARNED},
        "uses_stratum_label": USES_STRATUM_LABEL,
        "kill_rule": {
            "named_groups": list(NAMED_GROUPS),
            "threshold_x1.13_event_balanced": {m: {g: mde[m][g]["event_balanced"]["mde_x1.13"] for g in NAMED_GROUPS}
                                               for m in LEARNED},
            "holm_family": [f"{m}|{g}" for m in LEARNED for g in GROUPS], "alpha": 0.05},
    }
    res = {"label": "TRAIN ONLY. Out-of-fold for M3/M3s/M4/M4s; M2 and M2c constants were chosen on train (in-sample).",
           "n": len(y), "events": len(set(ev)), "fold_sizes": [int((folds == f).sum()) for f in range(folds.max() + 1)],
           "base_rate_train": base_rate_train, "base_rate_frozen_6dp": V12_BASE_6DP,
           "m2_rounding_check": {"max_abs_dp_3dp_vs_6dp": float(np.abs(preds["M2"] - m2_6dp).max()),
                                 "mean_kl_3dp": float(K["M2"].mean()), "mean_kl_6dp": float(kl_vec(y, m2_6dp).mean())},
           "m1_fallbacks": int(sum(r["m1_fallback"] for r in T["rows"])),
           "cv": {m: {"per_fold": cv[m]["per_fold"], "frozen": cv[m]["frozen"],
                      "oof_mean_kl": float(K[m].mean()), "insample_mean_kl": float(kl_vec(y, cv[m]["insample"]).mean())}
                  for m in LEARNED},
           "grid_mean_kl_all_train": {
               "M3": dict(zip(T["m3_keys"], kl_vec(y[:, None], T["M3"]).mean(0).round(5).tolist())),
               "M4": dict(zip(T["m4_keys"], kl_vec(y[:, None], T["M4"]).mean(0).round(5).tolist()))},
           "table": table, "mde_h2": mde,
           "seconds": round(time.perf_counter() - t0, 1), "cpu_seconds": round(time.process_time() - c0, 1)}
    out_json(EVAL / "train_cv.json", res)
    out_json(EVAL / "frozen.json", frozen)
    print(json.dumps({"frozen": frozen["methods"], "kill_thresholds": frozen["kill_rule"]["threshold_x1.13_event_balanced"],
                      "base_rate_train": base_rate_train, "m2_rounding": res["m2_rounding_check"],
                      "mean_kl_overall": table["overall"]["mean_kl"]}, indent=1))


if __name__ == "__main__":
    main()
