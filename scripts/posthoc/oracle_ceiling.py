"""PART 1, POST-HOC, DESCRIPTIVE, not a gate: oracle-router ceiling over the heuristic, from saved records only.

Per task d_i = kl_heuristic - kl_model (positive = model better). For each arm and split, overall and per stratum:
- mean d with the event-clustered bootstrap CI (must reproduce the scorer's / post-hoc reports; checked here),
- oracle router gain = mean(max(d_i, 0)): a PERFECT router that picks the model exactly where it beats the heuristic.
  This is an upper bound that no deployable router reaches (it uses the outcome),
- share of tasks with d_i > 0.01 nats and their mean d.
Also on dev: a 4-way oracle over {heuristic, nearest, SFT, GRPO} (per task, the lowest loss).

Bootstrap: 2,000 draws, seed 0, clustered by event (``gates.cluster_bootstrap``).

    python scripts/posthoc/oracle_ceiling.py        -> eval/posthoc/oracle_ceiling.json
"""

from __future__ import annotations

import json

import numpy as np
from posthoc_common import (MISSING, REPO, SPLITS, STRATA, WIN, arm_records, boot, check_pm_db, db_path, load_event_map,
                    out_json)

ARMS = ("nearest", "sft", "grpo", "sft_pguard")
REFERENCE = {  # arm, split -> (file, key path) of the previously reported mean d, for the reproduction check
    ("sft", "val"): ("runs/g1g2/score_val_sft/summary.json", ("summary", "{g}", "vs_heuristic")),
    ("sft", "dev"): ("runs/g1g2/score_dev_sft_G1/summary.json", ("summary", "{g}", "vs_heuristic")),
    ("grpo", "dev"): ("runs/g1g2/score_dev_grpo_G2/summary.json", ("summary", "{g}", "vs_heuristic")),
}
PGUARD_REF = "eval/results/train-v1/posthoc_guardrail_partition_only.json"


def group_stats(rs: list[dict]) -> dict:
    d = np.array([r["d"] for r in rs])
    ev = [r["event"] for r in rs]
    win = d > WIN
    return {"n": len(rs), "events": len(set(ev)),
            "mean_d": boot(d, ev),
            "oracle_gain": boot(np.maximum(d, 0.0), ev),
            "share_beats_by_0.01": float(win.mean()),
            "mean_d_on_beats_by_0.01": float(d[win].mean()) if win.any() else None,
            "share_d_pos": float((d > 1e-9).mean()), "share_d_neg": float((d < -1e-9).mean()),
            "sum_pos_d": float(d[d > 0].sum()), "sum_neg_d": float(d[d < 0].sum())}


def groups(recs: list[dict]) -> dict:
    out = {"overall": group_stats(recs)}
    for s in STRATA:
        out[f"stratum:{s}"] = group_stats([r for r in recs if r["stratum"] == s])
    return out


def reference_mean(arm: str, split: str, g: str):
    """The previously reported mean-d CI for this arm/split/group, or None."""
    if (arm, split) in REFERENCE:
        f, path = REFERENCE[(arm, split)]
        node = json.load(open(REPO / f, encoding="utf-8"))
        for k in path:
            node = node.get(k.format(g=g)) if isinstance(node, dict) else None
            if node is None:
                return None
        return node
    if arm == "sft_pguard":
        ref = json.load(open(REPO / PGUARD_REF, encoding="utf-8"))
        grp = ref["arms"][{"val": "sft_val", "dev": "sft_dev_G1"}[split]]["groups"].get(g)
        return grp["guarded"]["vs_heuristic"] if grp else None
    return None


def main() -> None:
    before = check_pm_db()
    event_of = load_event_map(db_path())
    result = {"label": "POST-HOC, DESCRIPTIVE, not a gate; val and dev are design sets (D-37)",
              "definition": "d = kl_heuristic - kl_model (positive = model better); oracle gain = mean(max(d, 0)), "
                            "an upper bound for a perfect router (uses the outcome)",
              "bootstrap": {"draws": 2000, "seed": 0, "cluster": "event", "level": 0.95},
              "missing": {f"{a}/{s}": why for (a, s), why in MISSING.items()}, "arms": {}, "reproduction": {}}
    per_split: dict = {}
    for split in SPLITS:
        for arm in ARMS:
            recs = arm_records(arm, split, event_of)
            if recs is None:
                continue
            per_split.setdefault(split, {})[arm] = recs
            g = groups(recs)
            result["arms"][f"{arm}/{split}"] = g
            checks = {}
            for key in g:
                ref = reference_mean(arm, split, key)
                if ref:
                    mine = g[key]["mean_d"]
                    checks[key] = {"reference": [ref["mean"], ref["lo"], ref["hi"]],
                                   "here": [mine["mean"], mine["lo"], mine["hi"]],
                                   "match": all(abs(a - b) < 1e-12 for a, b in
                                                zip((ref["mean"], ref["lo"], ref["hi"]), (mine["mean"], mine["lo"], mine["hi"])))}
            result["reproduction"][f"{arm}/{split}"] = checks or "no stored reference"
    # dev: 4-way oracle over heuristic / nearest / SFT / GRPO, and 3-way without nearest
    dev = per_split["dev"]
    by = {a: {r["task_id"]: r for r in dev[a]} for a in ("nearest", "sft", "grpo")}
    for name, arms in (("oracle_best_of_heuristic_sft_grpo", ("sft", "grpo")),
                       ("oracle_best_of_heuristic_nearest_sft_grpo", ("nearest", "sft", "grpo"))):
        rows = [{"event": r["event"], "stratum": r["stratum"],
                 "d": max(0.0, *(by[a][r["task_id"]]["d"] for a in arms))} for r in dev["sft"]]
        result[f"dev:{name}"] = {"overall": boot([x["d"] for x in rows], [x["event"] for x in rows]),
                                 **{f"stratum:{s}": boot([x["d"] for x in rows if x["stratum"] == s],
                                                         [x["event"] for x in rows if x["stratum"] == s])
                                    for s in STRATA}}
    result["pm_db_sha256"] = {"before": before, "after": check_pm_db()}
    out_json("eval/posthoc/oracle_ceiling.json", result)
    for k, g in result["arms"].items():
        o = g["overall"]
        print(f"{k:16s} mean d {o['mean_d']['mean']:+.3f} [{o['mean_d']['lo']:+.3f},{o['mean_d']['hi']:+.3f}]  "
              f"oracle {o['oracle_gain']['mean']:+.3f} [{o['oracle_gain']['lo']:+.3f},{o['oracle_gain']['hi']:+.3f}]  "
              f">0.01 {o['share_beats_by_0.01']:.1%} mean {o['mean_d_on_beats_by_0.01']}")
    print(json.dumps(result["reproduction"], indent=0)[:3000])


if __name__ == "__main__":
    main()
