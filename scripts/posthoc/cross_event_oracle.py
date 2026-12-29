"""PART 2, POST-HOC, DESCRIPTIVE, not a gate: room for a narrowed LLM job, cross-event market selection.

Val and dev (design sets, D-37), ``isolated`` and ``hidden-event`` tasks only. There, the context (k = 20, as the
registered scorer built it) holds no same-event market: isolated targets have no open sibling and hidden-event
siblings are hidden (checked below via ``markets.series``). The heuristic is copy-nearest on every one of these
tasks (task table), so "vs heuristic" and "vs nearest" are the same number here.

Selectors (prices are the candidates' as-of prices, read through ``forecaster.world.View`` by ``build_context``;
the truth is ``task.truth``, the target's price at as_of + 7 d, used only for scoring):
- ORACLE (UPPER BOUNDS: they pick with the outcome):
  * ``oracle_copy``: best single ``copy`` (complement false) over all context markets;
  * ``oracle_copy_pm``: best ``copy`` with complement true or false;
  * ``oracle_copy_pm_shrink``: as above, plus the spec language's generic ``shrink`` in {0, 0.1, ..., 0.9}
    (logit p times (1 - shrink): shrink toward 0.5. The engine has no shrink toward any other prior);
  * ``oracle_nearest_shrink``: the nearest market only, best shrink: how much of the above is shrink, not choice;
  * ``oracle_top2`` / ``oracle_top3``: best equal-weight ``linear`` (logit average, intercept 0) over every pair /
    triple of context markets (complement false); ``oracle_upto3`` = best of copy, pairs and triples.
- DUMB (no LLM, no outcome): ``top1_tfidf`` = the highest TF-IDF similarity market = nearest = the heuristic;
  ``top3_tfidf`` / ``top5_tfidf``: equal-weight logit average of the 3 / 5 most similar markets.
- DUMB, shrink only: ``nearest_fixed_shrink_s`` = copy-nearest with one fixed ``shrink`` s in {0.1, ..., 1.0} on
  every task (no outcome per task; 1.0 is the constant 0.5; all ten are reported, none is selected here).
- ``random_pick``: the exact expectation of copying a uniformly random context market (no seed needed).
- NULL for the oracles (selection luck): truths permuted across tasks within split x stratum (seed 0); the oracle
  gain vs the heuristic recomputed on the permuted truths, and the absolute mean KL of each oracle with the real vs the
  permuted truth (``mean_kl_real_vs_permuted_truth``). What an oracle "gains" with an unrelated truth is the
  part of its ceiling that comes from having ~20 prices to choose from, not from any market being informative.

Gains are KL(heuristic) - KL(selector), positive = selector better, event-clustered bootstrap (2,000 draws,
seed 0, ``gates.cluster_bootstrap``). Every chosen oracle spec and every top-k spec is re-run through
``validate_spec`` and the ``Executor`` and must reproduce the vectorised prediction.

    python scripts/posthoc/cross_event_oracle.py     -> eval/posthoc/cross_event_oracle.json
"""

from __future__ import annotations

import itertools
import math
import time

import numpy as np
from posthoc_common import REPO, RECORDS, boot, check_pm_db, db_path, load_event_map, load_records, out_json, sha256_file

from implied.data import MarketStore
from implied.forecaster.executor import Executor
from implied.forecaster.gates import check_tasks_in_split
from implied.forecaster.reward import kl
from implied.forecaster.spec import validate_spec
from implied.forecaster.splits import TRAIN_V1_TASKS_DIR
from implied.forecaster.tasks import build_context, load_tasks
from implied.forecaster.world import World

K = 20
STRATA = ("isolated", "hidden-event")
SHRINKS = tuple(round(0.1 * i, 1) for i in range(10))
FIXED_SHRINKS = tuple(round(0.1 * i, 1) for i in range(1, 11))
EPS = 1e-4
TASK_SHA256 = {"val": "7d82076fd680f9de6a9eda782f7d50ad2a664779f4de81d6fd75e4850f636d18",
               "dev": "04160cf8d9d6e7bbdab1a5d5a284ba573f82aee2a019c02719b65cc596157993"}
SEED = 0


def lg(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sg(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def klv(y: float, p) -> np.ndarray:
    """Vectorised ``reward.kl`` (same clipping)."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = min(max(y, 0.0), 1.0)
    out = np.zeros_like(p)
    if y > 0:
        out += y * np.log(y / p)
    if y < 1:
        out += (1 - y) * np.log((1 - y) / (1 - p))
    return out


def selectors(y: float, p: np.ndarray, order: np.ndarray) -> tuple[dict, dict]:
    """Loss of every selector for one task, and the arg of each oracle (for the executor check)."""
    n = len(p)
    L, arg = {}, {}
    kc = klv(y, p)
    kcomp = klv(y, 1 - p)
    L["top1_tfidf"] = float(kc[order[0]])
    for k in (3, 5):
        idx = order[:min(k, n)]
        L[f"top{k}_tfidf"] = float(klv(y, sg(lg(p[idx]).mean()))[()])
        arg[f"top{k}_tfidf"] = [int(i) for i in idx]
    L["random_pick"] = float(kc.mean())
    i = int(kc.argmin()); L["oracle_copy"], arg["oracle_copy"] = float(kc[i]), (i, False, 0.0)
    both = np.concatenate([kc, kcomp]); j = int(both.argmin())
    L["oracle_copy_pm"], arg["oracle_copy_pm"] = float(both[j]), (j % n, j >= n, 0.0)
    best = (math.inf, None)
    lp, lq = lg(p), lg(1 - p)
    for s in SHRINKS:
        ks = klv(y, sg((1 - s) * np.concatenate([lp, lq])))
        j = int(ks.argmin())
        if ks[j] < best[0] - 1e-15:
            best = (float(ks[j]), (j % n, j >= n, s))
    L["oracle_copy_pm_shrink"], arg["oracle_copy_pm_shrink"] = best
    kn = [float(klv(y, sg((1 - s) * lp[order[0]]))[()]) for s in SHRINKS]
    L["oracle_nearest_shrink"] = min(kn)
    for s in FIXED_SHRINKS:  # DUMB: one fixed shrink on nearest for every task (no outcome); 1.0 = constant 0.5
        L[f"nearest_fixed_shrink_{s}"] = float(klv(y, sg((1 - s) * lp[order[0]]))[()])
    for r in (2, 3):
        if n >= r:
            combos = np.array(list(itertools.combinations(range(n), r)))
            kk = klv(y, sg(lp[combos].mean(1)))
            j = int(kk.argmin())
            L[f"oracle_top{r}"], arg[f"oracle_top{r}"] = float(kk[j]), [int(x) for x in combos[j]]
        else:
            L[f"oracle_top{r}"] = L["oracle_copy"]
    L["oracle_upto3"] = min(L["oracle_copy"], L["oracle_top2"], L["oracle_top3"])
    return L, arg


def gains(rows: list[dict], key: str, base: str = "heuristic") -> dict:
    return boot([r["loss"][base] - r["loss"][key] for r in rows], [r["event"] for r in rows])


def main() -> None:
    before = check_pm_db()
    t0 = time.perf_counter()
    w = World(MarketStore(db_path(), readonly=True))
    ex = Executor(w)
    series = load_event_map(db_path())
    rng = np.random.default_rng(SEED)
    result = {"label": "POST-HOC, DESCRIPTIVE, not a gate; val and dev are design sets (D-37). ORACLE rows use the "
                       "outcome to choose and are UPPER BOUNDS.",
              "definition": "gain = KL(heuristic) - KL(selector), positive = selector better; heuristic = copy-nearest "
                            "on every task here, so vs heuristic = vs nearest",
              "shrink": "spec-language generic shrink: logit p * (1 - shrink), toward 0.5; grid " + str(list(SHRINKS)),
              "bootstrap": {"draws": 2000, "seed": 0, "cluster": "event", "level": 0.95},
              "permutation_seed": SEED, "context_k": K, "splits": {}}
    n_exec = 0
    for split in ("val", "dev"):
        path = str(REPO / TRAIN_V1_TASKS_DIR / f"{split}_masked.jsonl")
        if sha256_file(path) != TASK_SHA256[split]:
            raise SystemExit(f"{path} does not match the registered SHA-256")
        tasks = load_tasks(path)
        check_tasks_in_split(tasks, split)
        recs = {r["task_id"]: r for r in load_records(str(REPO / RECORDS[("sft", split)]))}
        rows = []
        for t in tasks:
            if t.stratum not in STRATA:
                continue
            ctx = build_context(w, t, k=K)
            cands = ctx.candidates
            tser = series.get(t.target_id)
            if any(c.same_event for c in cands) or any(tser and series.get(c.market_id) == tser for c in cands):
                raise SystemExit(f"{t.task_id}: a same-event market is in the context")
            p = np.array([c.price for c in cands], float)
            sims = np.array([c.similarity for c in cands], float)
            order = np.array(sorted(range(len(cands)), key=lambda i: (-sims[i], i)))
            nearest = max(cands, key=lambda c: c.similarity)  # tie-break as reward.baseline / HeuristicPolicy
            if cands[order[0]].market_id != nearest.market_id:
                order = np.array([cands.index(nearest)] + [i for i in order if cands[i] is not nearest])
            r = recs[t.task_id]
            y = float(t.truth)
            if not (r["heuristic_copy_nearest"] and abs(kl(y, nearest.price) - r["kl_nearest"]) < 1e-12
                    and abs(r["kl_heuristic"] - r["kl_nearest"]) < 1e-12):
                raise SystemExit(f"{t.task_id}: nearest / heuristic loss does not reproduce the record")
            L, arg = selectors(y, p, order)
            L["heuristic"] = r["kl_heuristic"]
            assert abs(L["top1_tfidf"] - L["heuristic"]) < 1e-12
            # executor check: every chosen oracle spec and every top-k spec reproduces its loss
            ids = [c.market_id for c in cands]
            checks = []
            for key in ("oracle_copy", "oracle_copy_pm", "oracle_copy_pm_shrink"):
                i, comp, s = arg[key]
                spec = {"family": "copy", "input": ids[i], "complement": comp, **({"shrink": s} if s else {})}
                checks.append((key, spec))
            for key in ("oracle_top2", "oracle_top3", "top3_tfidf", "top5_tfidf"):
                if key in arg:
                    sel = arg[key]
                    checks.append((key, {"family": "linear", "inputs": [ids[i] for i in sel],
                                         "weights": [1 / len(sel)] * len(sel), "intercept": 0.0}))
            for key, spec in checks:
                v = validate_spec(spec, ctx.allowed_ids, "masked", t.target_id)
                pe = ex.predict(v, t)
                n_exec += 1
                if abs(kl(y, pe) - L[key]) > 1e-9:
                    raise SystemExit(f"{t.task_id} {key}: executor loss {kl(y, pe)} != vectorised {L[key]}")
            sel_i = arg["oracle_copy"][0]
            rank = int(np.where(order == sel_i)[0][0]) + 1
            rows.append({"task_id": t.task_id, "event": t.meta.get("event") or t.target_id, "stratum": t.stratum,
                         "y": y, "p": p, "order": order, "n_context": len(cands), "loss": L,
                         "oracle_copy_rank": rank, "oracle_copy_pm_complement": bool(arg["oracle_copy_pm"][1]),
                         "oracle_shrink": arg["oracle_copy_pm_shrink"][2]})
        # permutation null: truths shuffled within stratum
        for s in STRATA:
            idx = [i for i, r in enumerate(rows) if r["stratum"] == s]
            perm = rng.permutation(len(idx))
            for a, b in zip(idx, perm):
                r, y2 = rows[a], rows[idx[b]]["y"]
                L2, _ = selectors(y2, r["p"], r["order"])
                r["null"] = {k: L2["top1_tfidf"] - L2[k] for k in ("oracle_copy", "oracle_copy_pm", "oracle_copy_pm_shrink",
                                                                   "oracle_upto3", "top3_tfidf")}
                r["null_abs"] = {k: L2[k] for k in ("top1_tfidf", "oracle_copy", "oracle_copy_pm_shrink", "oracle_upto3")}
        keys = ["top3_tfidf", "top5_tfidf", *[f"nearest_fixed_shrink_{x}" for x in FIXED_SHRINKS], "random_pick", "oracle_nearest_shrink", "oracle_copy", "oracle_copy_pm",
                "oracle_copy_pm_shrink", "oracle_top2", "oracle_top3", "oracle_upto3"]
        out = {}
        for g in ("pooled", *STRATA):
            rs = rows if g == "pooled" else [r for r in rows if r["stratum"] == g]
            ev = [r["event"] for r in rs]
            ranks = np.array([r["oracle_copy_rank"] for r in rs])
            gk = {k: gains(rs, k) for k in keys}
            gap = {f"{o}_minus_{d}": boot([r["loss"][d] - r["loss"][o] for r in rs], ev)
                   for o in ("oracle_copy", "oracle_copy_pm_shrink", "oracle_upto3") for d in ("top1_tfidf", "top3_tfidf")}
            null = {k: boot([r["null"][k] for r in rs], ev) for k in rs[0]["null"]}
            # absolute mean KL with the real truth vs with a permuted (unrelated) truth; the oracle's "luck floor"
            abs_kl = {k: {"real": float(np.mean([r["loss"][k] for r in rs])),
                          "permuted_truth": float(np.mean([r["null_abs"][k] for r in rs])),
                          "permuted_minus_real": boot([r["null_abs"][k] - r["loss"][k] for r in rs], ev)}
                      for k in rs[0]["null_abs"]}
            dc = np.array([r["loss"]["heuristic"] - r["loss"]["oracle_copy"] for r in rs])
            out[g] = {
                "n": len(rs), "events": len(set(ev)),
                "context_size_mean": float(np.mean([r["n_context"] for r in rs])),
                "heuristic": {"uses_cross_event_market_share": 1.0, "family": "copy-nearest on every task",
                              "mean_kl": float(np.mean([r["loss"]["heuristic"] for r in rs])),
                              "vs_nearest": 0.0},
                "gain_vs_heuristic": gk, "gap_oracle_minus_dumb": gap, "permutation_null_gain_vs_heuristic": null,
                "mean_kl_real_vs_permuted_truth": abs_kl,
                "oracle_copy_best_is_nearest_share": float((ranks == 1).mean()),
                "oracle_copy_best_in_top3_share": float((ranks <= 3).mean()),
                "oracle_copy_best_in_top5_share": float((ranks <= 5).mean()),
                "oracle_copy_rank_median": float(np.median(ranks)),
                "oracle_copy_gain_gt_0.01_share": float((dc > 0.01).mean()),
                "oracle_copy_pm_uses_complement_share": float(np.mean([r["oracle_copy_pm_complement"] for r in rs])),
                "oracle_shrink_distribution": {str(s): int(sum(r["oracle_shrink"] == s for r in rs)) for s in SHRINKS},
            }
            print(split, g, {k: round(v["mean"], 3) for k, v in gk.items()}, flush=True)
        result["splits"][split] = out
    result["executor_checks"] = n_exec
    result["seconds"] = time.perf_counter() - t0
    result["pm_db_sha256"] = {"before": before, "after": check_pm_db()}
    out_json("eval/posthoc/cross_event_oracle.json", result)
    print(f"done, {n_exec} executor checks, {result['seconds']:.0f} s")


if __name__ == "__main__":
    main()
