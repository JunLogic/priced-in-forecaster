"""Val / dev report for the MC spike: ONE look each, after the freeze. DESCRIPTIVE (D-37: both are design sets).

    .venv/Scripts/python src/spikes/mc/evaluate.py --split train            (in-sample dry run of this code; no look)
    .venv/Scripts/python src/spikes/mc/evaluate.py --split val              (one look; applies the kill rule)
    .venv/Scripts/python src/spikes/mc/evaluate.py --split dev --allow-dev  (one look, after val; descriptive only)

Applies eval/mc/frozen.json to runs/mc/preds_{split}.jsonl. Delta = KL(reference) - KL(method), positive = method
better, with 95% event-clustered bootstrap CIs (gates.cluster_bootstrap, 2,000 draws, seed 0). Holm step-down over
every learned-method x group comparison against M2 (24), from 20,000 draws, seed 0.

Kill rule (docs/build/MC_SPIKE.md, committed before val): a learned method is admitted only if, on a named group
(overall or siblings + hidden-event), its val gain vs M2 >= 1.13 x the G3 H2 MDE (frozen.json) AND its Holm-adjusted
lower bound is > 0. Otherwise: park.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from mc_common import (EVAL, GROUPS, LEARNED, NAMED_GROUPS, STRATA, V12_BASE, V12_LAMBDA, assert_frozen,  # noqa: E402
                       boot_ci, check_db, claim_look, holm, in_group, kl_vec, out_json, shrink)
from fit import load_preds  # noqa: E402

VS_M2 = (*LEARNED, "M2c", "M1", "M0")
VS_M1 = (*LEARNED, "M2", "M2c", "M0")


def method_preds(T: dict, frozen: dict) -> dict:
    st = T["strata"]
    lam12 = {s: float(frozen["M2_v12"]["lambda"][s]) for s in STRATA}
    base = {s: float(frozen["M2_v12"]["base"][s]) for s in STRATA}
    assert lam12 == V12_LAMBDA and base == V12_BASE, "frozen.json v1.2 constants differ from the spike's constants"
    P = {"M0": T["p_m0"], "M1": T["p_m1"], "M2": shrink(T["p_m1"], st, lam12, base),
         "M2c": np.array([float(frozen["M2c_base"][s]) for s in st])}
    for m in LEARNED:
        fam = "M3" if m.startswith("M3") else "M4"
        keys = T["m3_keys"] if fam == "M3" else T["m4_keys"]
        cfg = frozen["methods"][m]
        p = T[fam][:, keys.index(cfg["config"])]
        P[m] = shrink(p, st, {s: float(cfg["lambda"][s]) for s in STRATA}, base) if "lambda" in cfg else p
    return P


def report(T: dict, frozen: dict) -> dict:
    y, st, ev = T["y"], T["strata"], T["events"]
    P = method_preds(T, frozen)
    K = {m: kl_vec(y, p) for m, p in P.items()}
    table, comps = {}, {}
    for g in GROUPS:
        mk = np.array([in_group(s, g) for s in st])
        evg = [e for e, k in zip(ev, mk) if k]
        table[g] = {"n": int(mk.sum()), "events": len(set(evg)), "mean_kl": {m: float(K[m][mk].mean()) for m in K},
                    "delta_vs_M2": {m: boot_ci(K["M2"][mk] - K[m][mk], evg) for m in VS_M2},
                    "delta_vs_M1": {m: boot_ci(K["M1"][mk] - K[m][mk], evg) for m in VS_M1}}
        for m in LEARNED:
            comps[f"{m}|{g}"] = (K["M2"][mk] - K[m][mk], evg)
    hm = holm(comps)
    thr = frozen["kill_rule"]["threshold_x1.13_event_balanced"]
    verdict = {}
    for m in LEARNED:
        cells = {}
        for g in NAMED_GROUPS:
            gain = table[g]["delta_vs_M2"][m]["mean"]
            cells[g] = {"gain": gain, "threshold_x1.13": thr[m][g], "gain_ge_threshold": bool(gain >= thr[m][g]),
                        "lb_holm": hm[f"{m}|{g}"]["lb_holm"], "holm_lb_above_0": hm[f"{m}|{g}"]["lb_above_0_after_holm"]}
            cells[g]["admit"] = cells[g]["gain_ge_threshold"] and cells[g]["holm_lb_above_0"]
        verdict[m] = {"groups": cells, "admit": any(c["admit"] for c in cells.values())}
    return {"n": len(y), "events": len(set(ev)), "table": table, "holm": hm, "kill_rule": verdict,
            "any_admitted": any(v["admit"] for v in verdict.values()),
            "recommendation": "admit " + ", ".join(m for m in LEARNED if verdict[m]["admit"])
            if any(v["admit"] for v in verdict.values()) else "park: no learned method passes the kill rule"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "val", "dev"), required=True)
    ap.add_argument("--allow-dev", action="store_true")
    a = ap.parse_args()
    if a.split == "dev" and not a.allow_dev:
        raise SystemExit("dev needs --allow-dev (descriptive look, after val)")
    commit = None
    if a.split != "train":
        commit = assert_frozen()
        claim_look(a.split, "evaluate")
    before = check_db()
    frozen = json.load(open(EVAL / "frozen.json", encoding="utf-8"))
    T = load_preds(a.split)
    res = report(T, frozen)
    res.update({"split": a.split, "freeze_commit": commit, "pm_db_sha256_before": before, "pm_db_sha256_after": check_db(),
                "label": "DESCRIPTIVE: val and dev are design sets (D-37), each looked at once after the freeze; only the "
                         "sealed G3 window is a test" if a.split != "train" else "TRAIN IN-SAMPLE DRY RUN of the "
                         "report code (frozen configs were chosen on these tasks)"})
    if a.split == "dev":
        res["kill_rule_note"] = "dev is descriptive: the kill rule is applied on val only"
    out_json(EVAL / (f"report_{a.split}.json" if a.split != "train" else "report_train_dryrun.json"), res)
    t = res["table"]
    for g in GROUPS:
        print(g, t[g]["n"], {m: round(v, 4) for m, v in t[g]["mean_kl"].items()})
        print("   vs M2", {m: f"{v['mean']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]" for m, v in t[g]["delta_vs_M2"].items()})
    print(json.dumps({m: v["admit"] for m, v in res["kill_rule"].items()}), res["recommendation"])


if __name__ == "__main__":
    main()
