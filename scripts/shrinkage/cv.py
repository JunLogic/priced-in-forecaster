"""Choose the v1.2 shrink on TRAIN ONLY (D-45) by 5-fold event-grouped CV. DESCRIPTIVE tooling, not a gate.

Input: ``runs/shrinkage/table_train.jsonl`` (``build_table.py --split train``). Nothing from val, dev, November or
December is read.

Candidate options (fixed before the run):
- form: ``logit`` (q' = sigmoid(lam logit q + (1 - lam) logit b)) | ``linear`` (q' = (1 - w) q + w b);
  parameter grid 0, 0.05, ..., 1 (lam = 1 / w = 0 is "unchanged");
- anchor b: ``half`` (0.5) | ``base_rate`` (mean train target price per stratum, fitted on the training folds) |
  ``sibling_mean`` (mean as-of price of visible same-event candidates; 0.5 when there are none);
- scope: ``all`` (one parameter, every task) | ``cross_event`` (one parameter, only tasks where the heuristic copies
  a market of another event) | ``per_stratum`` (one parameter per stratum, every task).
  18 options. Comparators (not selectable): v1.1 (no shrink) and plain clipping to [eps, 1 - eps], eps chosen by the
  same CV from {1e-4 (= none), 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25}.
- Fitting inside a fold: per scope key, the grid value with the lowest mean KL on the training folds (ties -> the
  value closest to "unchanged"). Tasks where the v1.1 spec failed and the scorer fell back to nearest are left
  unchanged (the wrapped spec would fail the same way).
- Folds: events shuffled with seed 0, then assigned largest-first to the fold with the fewest tasks (5 folds).
- Selection, 1-SE rule: best = lowest CV mean KL; SE = SD of the 5 fold mean losses of the best option / sqrt(5);
  eligible = options with CV mean KL <= best + SE; pick the SIMPLEST eligible by the key
  (fitted numbers, scope rank, anchor rank, form rank) with fitted numbers = shrink parameters (1 for all /
  cross_event, 4 for per_stratum) + anchor numbers (4 base rates for base_rate, else 0); scope rank all <
  cross_event < per_stratum; anchor rank half < sibling_mean < base_rate; form rank logit < linear (logit is
  expressible in the spec language). Sensitivity (reported, does not decide): the same rule with a paired SE (event-
  clustered bootstrap SE of the per-task OOF loss difference to the best option).
- Refit the chosen option on all of train.

Statistics: per-task delta = KL(v1.1) - KL(option), positive = option better; 95% event-clustered percentile
bootstrap (``gates.cluster_bootstrap``, 2,000 draws, seed 0).

    python scripts/shrinkage/cv.py    -> eval/shrinkage/train_cv.json
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "train_v1"))

from implied.forecaster.exclusions import check_rows  # noqa: E402
from implied.forecaster.gates import BOOT_SEED, N_BOOT, cluster_bootstrap  # noqa: E402
from implied.forecaster.shrinkage import ANCHORS, FORMS, SCOPES, STRATA, shrink_prob  # noqa: E402

GRID = tuple(round(0.05 * i, 2) for i in range(21))
CLIP_GRID = (1e-4, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25)
N_FOLDS = 5
FOLD_SEED = 0
EPS = 1e-4
SCOPE_RANK = {"all": 0, "cross_event": 1, "per_stratum": 2}
ANCHOR_RANK = {"half": 0, "sibling_mean": 1, "base_rate": 2}
FORM_RANK = {"logit": 0, "linear": 1}
TABLE = "runs/shrinkage/table_{split}.jsonl"
KIND_ORDER = ("ladder", "partition", "copy_within", "copy_cross", "prior")


def klv(y, p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.clip(np.asarray(y, float), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0.0)
        b = np.where(y < 1, (1 - y) * np.log(np.where(y < 1, 1 - y, 1) / (1 - p)), 0.0)
    return a + b


def load(split: str) -> dict:
    rows = [json.loads(x) for x in open(REPO / TABLE.format(split=split), encoding="utf-8") if x.strip()]
    return {"rows": rows, "y": np.array([r["y"] for r in rows]), "q": np.array([r["q"] for r in rows]),
            "stratum": np.array([r["stratum"] for r in rows]), "kind": np.array([r["kind"] for r in rows]),
            "event": [r["event"] for r in rows], "fallback": np.array([r["fallback"] for r in rows]),
            "sib": np.array([0.5 if r["sib_mean"] is None else r["sib_mean"] for r in rows])}


def option_name(form, anchor, scope) -> str:
    return f"{form}|{anchor}|{scope}"


def n_fitted(anchor, scope) -> int:
    return (4 if scope == "per_stratum" else 1) + (4 if anchor == "base_rate" else 0)


def complexity(form, anchor, scope) -> tuple:
    return (n_fitted(anchor, scope), SCOPE_RANK[scope], ANCHOR_RANK[anchor], FORM_RANK[form])


def scope_keys(T: dict, scope: str) -> np.ndarray:
    """Scope key per task ('' = untouched)."""
    n = len(T["y"])
    if scope == "all":
        k = np.full(n, "all", dtype=object)
    elif scope == "cross_event":
        k = np.where(T["kind"] == "copy_cross", "copy_cross", "").astype(object)
    else:
        k = T["stratum"].astype(object)
    k[T["fallback"]] = ""
    return k


def base_rates(T: dict, idx: np.ndarray) -> dict:
    return {s: float(T["y"][idx][T["stratum"][idx] == s].mean()) for s in STRATA}


def anchors_for(T: dict, anchor: str, br: dict | None) -> np.ndarray:
    if anchor == "half":
        return np.full(len(T["y"]), 0.5)
    if anchor == "sibling_mean":
        return T["sib"]
    return np.array([br[s] for s in T["stratum"]])


def unchanged(form) -> float:
    return 1.0 if form == "logit" else 0.0


def fit(T: dict, idx: np.ndarray, form: str, anchor: str, scope: str) -> dict:
    """Fitted parameters on the tasks ``idx``: {"params": {key: value}, "base_rates": {...} | None}."""
    br = base_rates(T, idx) if anchor == "base_rate" else None
    b = anchors_for(T, anchor, br)
    keys = scope_keys(T, scope)
    params = {}
    for key in sorted({k for k in keys[idx] if k}):
        sel = idx[keys[idx] == key]
        best = None
        for v in sorted(GRID, key=lambda x: abs(x - unchanged(form))):  # ties -> closest to unchanged
            loss = float(klv(T["y"][sel], shrink_prob(T["q"][sel], b[sel], v, form)).mean())
            if best is None or loss < best[0] - 1e-15:
                best = (loss, v)
        params[key] = best[1]
    return {"params": params, "base_rates": br}


def predict(T: dict, idx: np.ndarray, form: str, anchor: str, scope: str, fitted: dict) -> np.ndarray:
    b = anchors_for(T, anchor, fitted["base_rates"])
    keys = scope_keys(T, scope)
    out = T["q"][idx].copy()
    for key, v in fitted["params"].items():
        m = keys[idx] == key
        out[m] = shrink_prob(T["q"][idx][m], b[idx][m], v, form)
    return out


def folds(events: list) -> np.ndarray:
    by = defaultdict(list)
    for i, e in enumerate(events):
        by[e].append(i)
    evs = sorted(by)
    rng = np.random.default_rng(FOLD_SEED)
    evs = [evs[i] for i in rng.permutation(len(evs))]
    evs.sort(key=lambda e: -len(by[e]))  # stable: shuffled order breaks size ties
    fold = np.zeros(len(events), int)
    load_ = [0] * N_FOLDS
    for e in evs:
        f = int(np.argmin(load_))
        fold[by[e]] = f
        load_[f] += len(by[e])
    return fold


def boot(x, ev) -> dict:
    return cluster_bootstrap(list(map(float, x)), list(ev), N_BOOT, BOOT_SEED)


def boot_se(x, ev, n_boot=N_BOOT, seed=BOOT_SEED) -> float:
    x = np.asarray(x, float)
    by = defaultdict(list)
    for i, e in enumerate(ev):
        by[e].append(i)
    g = list(by.values())
    sums = np.array([x[i].sum() for i in g]); cnt = np.array([len(i) for i in g])
    pick = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    return float((sums[pick].sum(1) / cnt[pick].sum(1)).std(ddof=1))


def logit_deciles_edges(q) -> list:
    a = np.abs(np.log(np.clip(q, EPS, 1 - EPS) / (1 - np.clip(q, EPS, 1 - EPS))))
    return [float(x) for x in np.quantile(a, np.linspace(0.1, 0.9, 9))]


def breakdown(T: dict, delta: np.ndarray, edges: list) -> dict:
    ev = np.array(T["event"], dtype=object)
    out = {"overall": boot(delta, ev)}
    for s in STRATA:
        m = T["stratum"] == s
        out[f"stratum:{s}"] = boot(delta[m], ev[m])
    for k in KIND_ORDER:
        m = T["kind"] == k
        if m.any():
            out[f"kind:{k}"] = boot(delta[m], ev[m])
    a = np.abs(np.log(np.clip(T["q"], EPS, 1 - EPS) / (1 - np.clip(T["q"], EPS, 1 - EPS))))
    dec = np.searchsorted(edges, a, side="right")
    for d in range(10):
        m = dec == d
        if m.any():
            out[f"abs_logit_q_decile:{d + 1}"] = boot(delta[m], ev[m]) | {
                "abs_logit_range": [edges[d - 1] if d else 0.0, edges[d] if d < 9 else None]}
    return out


def by_quarter(T: dict, delta: np.ndarray) -> dict:
    """Report only (added after the freeze; does not enter the selection): OOF delta by as-of quarter."""
    ev = np.array(T["event"], dtype=object)
    qq = np.array([f"{m[:4]}Q{(int(m[5:7]) - 1) // 3 + 1}" for m in (r["task_id"].split(":")[3] for r in T["rows"])])
    return {x: boot(delta[qq == x], ev[qq == x]) for x in sorted(set(qq))}


def reliability(T: dict, p: np.ndarray, mask: np.ndarray, bins=(0, .02, .05, .1, .2, .35, .5, .65, .8, .9, .95, .98, 1.0001)) -> list:
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = mask & (p >= lo) & (p < hi)
        if m.any():
            out.append({"bin": [lo, min(hi, 1.0)], "n": int(m.sum()), "mean_pred": float(p[m].mean()),
                        "mean_truth": float(T["y"][m].mean()), "mean_kl": float(klv(T["y"][m], p[m]).mean())})
    return out


def main() -> None:
    t0 = time.perf_counter()
    T = load("train")
    check_rows(T["rows"], "shrinkage fit")  # a table built before the guard (D-56)
    n = len(T["y"])
    ev = np.array(T["event"], dtype=object)
    fold = folds(T["event"])
    base_loss = klv(T["y"], T["q"])
    options = {option_name(f, a, s): (f, a, s) for f, a, s in product(FORMS, ANCHORS, SCOPES)}
    oof = {}
    fold_params = {}
    for name, (f, a, s) in options.items():
        pred = np.empty(n)
        fp = []
        for k in range(N_FOLDS):
            tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
            fitted = fit(T, tr, f, a, s)
            pred[te] = predict(T, te, f, a, s, fitted)
            fp.append(fitted["params"])
        oof[name] = pred
        fold_params[name] = fp
    # clipping comparator
    clip_pred = np.empty(n)
    clip_eps = []
    for k in range(N_FOLDS):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        e = min(CLIP_GRID, key=lambda x: (float(klv(T["y"][tr], np.clip(T["q"][tr], x, 1 - x)).mean()), x))
        clip_pred[te] = np.clip(T["q"][te], e, 1 - e)
        clip_eps.append(e)

    def fold_means(loss):
        return [float(loss[fold == k].mean()) for k in range(N_FOLDS)]

    table = {}
    for name, pred in {**oof, "v1.1 (no shrink)": T["q"], "clip": clip_pred}.items():
        loss = klv(T["y"], pred)
        fm = fold_means(loss)
        table[name] = {"cv_mean_kl": float(loss.mean()), "fold_mean_kl": fm,
                       "fold_se": float(np.std(fm, ddof=1) / np.sqrt(N_FOLDS)),
                       "delta_vs_v11": boot(base_loss - loss, ev), "_loss": loss}
    best = min(options, key=lambda k: table[k]["cv_mean_kl"])
    thr = table[best]["cv_mean_kl"] + table[best]["fold_se"]
    eligible = [k for k in options if table[k]["cv_mean_kl"] <= thr]
    chosen = min(eligible, key=lambda k: complexity(*options[k]))
    # sensitivity: paired SE vs the best option
    paired = {k: boot_se(table[k]["_loss"] - table[best]["_loss"], ev) for k in options}
    elig_p = [k for k in options if table[k]["cv_mean_kl"] - table[best]["cv_mean_kl"] <= paired[k]]
    chosen_p = min(elig_p, key=lambda k: complexity(*options[k]))
    f, a, s = options[chosen]
    full = fit(T, np.arange(n), f, a, s)
    insample = predict(T, np.arange(n), f, a, s, full)
    edges = logit_deciles_edges(T["q"])
    res = {
        "label": "TRAIN ONLY (D-45). Descriptive tooling; no val/dev/Nov/Dec data read.",
        "n": n, "events": len(set(T["event"])), "folds": {"k": N_FOLDS, "seed": FOLD_SEED,
                                                          "tasks_per_fold": [int((fold == k).sum()) for k in range(N_FOLDS)],
                                                          "events_per_fold": [len(set(ev[fold == k])) for k in range(N_FOLDS)]},
        "grid": list(GRID), "clip_grid": list(CLIP_GRID), "clip_eps_per_fold": clip_eps,
        "kinds": {k: int((T["kind"] == k).sum()) for k in KIND_ORDER},
        "fallbacks_left_unchanged": int(T["fallback"].sum()),
        "bootstrap": {"draws": N_BOOT, "seed": BOOT_SEED, "cluster": "event", "level": 0.95},
        "rule": "1-SE: SE = SD(fold means of best)/sqrt(5); simplest eligible by (fitted numbers, scope, anchor, form)",
        "best": best, "threshold": thr, "eligible": eligible, "chosen": chosen,
        "sensitivity_paired_se": {"eligible": elig_p, "chosen": chosen_p,
                                  "paired_se_vs_best": paired},
        "options": {k: {kk: vv for kk, vv in v.items() if kk != "_loss"} | (
            {"form": options[k][0], "anchor": options[k][1], "scope": options[k][2],
             "complexity": complexity(*options[k]), "fold_params": fold_params[k]} if k in options else {})
                    for k, v in table.items()},
        "chosen_refit_full_train": {"form": f, "anchor": a, "scope": s, "params": full["params"],
                                    "base_rates": full["base_rates"]},
        "abs_logit_q_decile_edges_train": edges,
        "train_breakdown_oof_chosen": breakdown(T, base_loss - table[chosen]["_loss"], edges),
        "train_breakdown_insample_refit": breakdown(T, base_loss - klv(T["y"], insample), edges),
        "train_oof_chosen_by_quarter": by_quarter(T, base_loss - table[chosen]["_loss"]),
        "reliability_train": {
            grp: {"v1.1": reliability(T, T["q"], m), "v1.2_refit": reliability(T, insample, m)}
            for grp, m in (("copy_cross", T["kind"] == "copy_cross"), ("other", T["kind"] != "copy_cross"),
                           *((f"kind:{k}", T["kind"] == k) for k in KIND_ORDER if (T["kind"] == k).any()))},
        "seconds": time.perf_counter() - t0,
    }
    out = REPO / "eval/shrinkage/train_cv.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    for k in sorted(table, key=lambda k: table[k]["cv_mean_kl"]):
        v = table[k]
        d = v["delta_vs_v11"]
        print(f"{k:32s} cv {v['cv_mean_kl']:.4f} se {v['fold_se']:.4f} d {d['mean']:+.4f} [{d['lo']:+.4f},{d['hi']:+.4f}]"
              f"{'  ELIG' if k in eligible else ''}{'  <-- CHOSEN' if k == chosen else ''}")
    print("best", best, "chosen", chosen, "paired-SE chosen", chosen_p, "refit", res["chosen_refit_full_train"],
          f"{res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
