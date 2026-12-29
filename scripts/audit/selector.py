"""Q4 (realistic half) and Q5 (learning curve). TRAIN ONLY, DESCRIPTIVE.

    .venv/Scripts/python scripts/audit/selector.py cv          # Q4: event-grouped 5-fold OOF selector vs v1.2
    .venv/Scripts/python scripts/audit/selector.py curve       # Q5: training folds at 25/50/75/100% of events, 3 seeded repeats

SELECTOR (R, primary). Menu of 30 candidates (v1.2 itself = v1.1|s is the default and the baseline):
  raw:     v1.1, rank1/rank2/rank3 (copy of the 1st/2nd/3rd most similar context market), se_top (most similar same-event
           market), sib_maxp (highest-priced same-event market), 5 ladder variants, 4 partition variants   (15)
  shrunk:  the same 14 with the v1.2 per-stratum shrink (v1.1|s is v1.2, excluded)                          (14)
  base:    the stratum base-rate constant                                                                    (1)
For each candidate one HistGradientBoostingRegressor predicts g = KL(v1.2) - KL(candidate) (clipped to [-1, 1], the D-4
reward clip) from task features known as of the as-of date; the selector picks the candidate with the highest predicted
gain if it exceeds tau (primary tau = 0, fixed here before running), else keeps v1.2. Features include the stratum label
(v1.2 itself uses it; the G3 task files carry it). Selector C (sensitivity): one multiclass HistGradientBoostingClassifier
predicting the best menu candidate (v1.2 included as a class).
Folds: events shuffled with seed 0, largest-first into 5 folds (mc_common.event_folds: the spike's folds).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import EVAL, REPO, STRATA, V12_BASE, V12_LAMBDA, check_db, ci, event_folds, kl_vec, logit, out_json, shrink  # noqa: E402
from cand_matrix import LADDER_MENU, PART_MENU, Table, load_rows, menu_raw  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa: E402

warnings.filterwarnings("ignore")
GROUPS = ("overall", "siblings+hidden-event", *STRATA)
TAU_PRIMARY = 0.0
TAU_SENS = (0.0, 0.01, 0.02, 0.05)
RAW_ITEMS = ["v1.1", "rank1", "rank2", "rank3", "se_top", "sib_maxp", *LADDER_MENU, *PART_MENU]
ITEMS = [*RAW_ITEMS, "base", *[k + "|s" for k in RAW_ITEMS if k != "v1.1"]]  # 32; v1.2 = v1.1|s is the baseline
THEME = {"politics": 0, "geopolitics": 1, "crypto": 2, "finance/macro": 3, "tech/business": 4, "culture/science/other": 5}
HGB = dict(max_depth=3, max_iter=80, learning_rate=0.06, min_samples_leaf=30, l2_regularization=1.0, random_state=0)


def mask(T, g):
    if g == "overall":
        return np.ones(T.n, bool)
    if g == "siblings+hidden-event":
        return np.isin(T.st, ("siblings", "hidden-event"))
    return T.st == g


def features(T: Table):
    """Task features (known as of the as-of date, from the visible context only) and the candidate KL gain matrix."""
    from q1_q3 import THEME_OF

    rows = T.rows
    F, names = [], None
    P = np.full((T.n, len(ITEMS)), np.nan)
    for i, r in enumerate(rows):
        ctx = sorted(r["ctx"], key=lambda c: -c["sim"])
        pr = [c["p"] for c in ctx]
        se = [c for c in ctx if c["same_event"]]
        mr = menu_raw(r)
        sh = lambda p: float(shrink(np.array([p]), [r["stratum"]], V12_LAMBDA, V12_BASE)[0])  # noqa: E731
        for j, it in enumerate(ITEMS):
            if it == "base":
                P[i, j] = V12_BASE[r["stratum"]]
            elif it.endswith("|s"):
                if it[:-2] in mr:
                    P[i, j] = sh(mr[it[:-2]])
            elif it in mr:
                P[i, j] = mr[it]
        lad = [r["spec_cands"][k] for k in LADDER_MENU[:3] if k in r["spec_cands"]]
        top5 = pr[:5]
        f = {"st_ladder": r["stratum"] == "ladder", "st_siblings": r["stratum"] == "siblings", "st_isolated": r["stratum"] == "isolated",
             "st_hidden": r["stratum"] == "hidden-event", "n_ctx": len(ctx), "n_same_event": len(se), "n_rungs": r["n_rungs"],
             "ladder_dim_date": r["ladder_dim"] == "date", "ladder_dim_threshold": r["ladder_dim"] == "threshold",
             "sim1": ctx[0]["sim"] if ctx else np.nan, "sim2": ctx[1]["sim"] if len(ctx) > 1 else np.nan,
             "sim3": ctx[2]["sim"] if len(ctx) > 2 else np.nan, "p1": pr[0] if pr else np.nan, "p2": pr[1] if len(pr) > 1 else np.nan,
             "p3": pr[2] if len(pr) > 2 else np.nan, "lg_p1": float(logit(pr[0])) if pr else np.nan,
             "mean_top5": float(np.mean(top5)) if top5 else np.nan, "std_top5": float(np.std(top5)) if top5 else np.nan,
             "se_sum": float(sum(c["p"] for c in se)) if se else np.nan, "se_max": max((c["p"] for c in se), default=np.nan),
             "se_min": min((c["p"] for c in se), default=np.nan), "se_top_sim": se[0]["sim"] if se else np.nan,
             "p_v11": r["p_m1"], "lg_v11": float(logit(r["p_m1"])), "p_v12": float(T.p_v12[i]),
             "abs_v11_minus_base": abs(r["p_m1"] - V12_BASE[r["stratum"]]), "m1_family_" + r["m1_family"]: True,
             "target_close_gap_d": r["target_close_gap_d"] if r["target_close_gap_d"] is not None else np.nan,
             "target_has_numbers": r["target_has_numbers"], "target_has_date": r["target_has_date"],
             "theme": THEME.get(THEME_OF.get((r["category"] or "").lower(), ""), 6),
             "ladder_spread": (max(lad) - min(lad)) if lad else np.nan,
             "part_complete": r["spec_cands"].get("partition:complete", np.nan),
             "n_same_template": sum(c["same_template"] for c in ctx), "mean_d7": float(np.nanmean([c["d7"] for c in ctx if c["d7"] is not None])) if any(c["d7"] is not None for c in ctx) else np.nan}
        F.append(f)
    cols = sorted({k for f in F for k in f})
    X = np.array([[float(f.get(k, 0.0)) if not (isinstance(f.get(k, 0.0), float) and np.isnan(f.get(k, 0.0))) else np.nan for k in cols] for f in F])
    G = T.kl["v1.2"][:, None] - kl_vec(T.y[:, None], P)  # NaN stays NaN (missing candidate)
    G = np.where(np.isnan(P), np.nan, G)
    return X, cols, P, G


def fit_predict_R(X, G, tr, te, seed=0):
    """Regressor per candidate on the training rows where it exists; predicted gain for the test rows (NaN if missing)."""
    out = np.full((te.sum(), G.shape[1]), np.nan)
    Xtr, Xte = X[tr], X[te]
    for j in range(G.shape[1]):
        ok = ~np.isnan(G[tr, j])
        if ok.sum() < 60:
            continue
        m = HistGradientBoostingRegressor(**{**HGB, "random_state": seed}).fit(Xtr[ok], np.clip(G[tr][ok, j], -1, 1))
        out[:, j] = m.predict(Xte)
    return out


def choose(pred, avail, tau):
    """Index of the chosen candidate per row (-1 = keep v1.2)."""
    pr = np.where(avail, pred, -np.inf)
    j = pr.argmax(1)
    best = pr[np.arange(len(j)), j]
    return np.where(best > tau, j, -1)


def realised(G, P, T, te_idx, pick):
    """KL of the selector's choice on the test rows (v1.2's KL where it keeps v1.2)."""
    k12 = T.kl["v1.2"][te_idx].copy()
    g = np.zeros(len(te_idx))
    sel = pick >= 0
    g[sel] = G[te_idx[sel], pick[sel]]
    return k12 - g  # KL of the chosen candidate


def table(T, d, label):
    out = {}
    for g in GROUPS:
        m = mask(T, g)
        out[g] = ci(d[m], [x for x, k in zip(T.ev, m) if k])
    return out


def cv(T, X, P, G):
    folds = event_folds(T.ev)
    t0 = time.perf_counter()
    avail = ~np.isnan(P)
    pred = np.full(P.shape, np.nan)
    for f in range(folds.max() + 1):
        tr, te = folds != f, folds == f
        pred[te] = fit_predict_R(X, G, tr, te)
        print(f"R fold {f} [{time.perf_counter() - t0:.0f}s]", flush=True)
    res = {"folds": "event_folds seed 0 (5 folds, largest-first)", "items": ITEMS, "n_items": len(ITEMS), "R": {}}
    idx = np.arange(T.n)
    for tau in TAU_SENS:
        pick = choose(pred, avail, tau)
        kl_sel = realised(G, P, T, idx, pick)
        d = T.kl["v1.2"] - kl_sel
        chosen_p = np.where(pick >= 0, P[idx, np.maximum(pick, 0)], T.p_v12)
        changed = np.abs(chosen_p - T.p_v12) > 1e-9  # a pick that equals v1.2's own prediction is not an override
        res["R"][f"tau={tau}"] = {"gain_vs_v1.2": table(T, d, ""),
                                  "share_prediction_changed_vs_v1.2": {g: float(changed[mask(T, g)].mean()) for g in GROUPS},
                                  "share_of_changed_that_improved": float((changed & (d > 1e-12)).sum() / max(1, changed.sum())),
                                  "mean_gain_on_changed_tasks": float(d[changed].mean()) if changed.any() else 0.0,
                                  "mean_kl_selector_overall": float(kl_sel.mean()),
                                  "chosen_mix": {ITEMS[j]: int((pick == j).sum()) for j in np.unique(pick[pick >= 0])}}
        print(f"tau={tau}: overall {d.mean():+.4f}  changed {changed.mean():.3f}", flush=True)
    # does the regressor predict the gain at all? out-of-fold correlation of predicted vs actual gain, per candidate
    from scipy.stats import spearmanr

    diag = {}
    for j, it in enumerate(ITEMS):
        ok = ~np.isnan(G[:, j]) & ~np.isnan(pred[:, j]) & (np.abs(P[:, j] - T.p_v12) > 1e-9)
        if ok.sum() > 100:
            diag[it] = {"n": int(ok.sum()), "spearman_pred_vs_actual_gain": float(spearmanr(pred[ok, j], G[ok, j])[0]),
                        "mean_actual_gain": float(G[ok, j].mean()), "mean_pred_gain": float(pred[ok, j].mean())}
    res["oof_predictability_per_candidate"] = diag
    # sensitivity: classifier
    oof = np.full(T.n, -2)
    cls_items = ["v1.2"] + ITEMS
    Pfull = np.concatenate([T.p_v12[:, None], P], 1)
    Kfull = kl_vec(T.y[:, None], Pfull)
    Kfull = np.where(np.isnan(Pfull), np.inf, Kfull)
    lab = Kfull.argmin(1)
    for f in range(folds.max() + 1):
        tr, te = folds != f, folds == f
        m = HistGradientBoostingClassifier(**{**HGB, "max_iter": 40}).fit(X[tr], lab[tr])
        pp = m.predict_proba(X[te])
        cl = m.classes_
        av = ~np.isnan(Pfull[te])[:, cl]
        oof[te] = cl[np.where(av, pp, -1).argmax(1)]
        print(f"C fold {f} [{time.perf_counter() - t0:.0f}s]", flush=True)
    kl_c = Kfull[np.arange(T.n), oof]
    d_c = T.kl["v1.2"] - kl_c
    res["C_classifier_sensitivity"] = {"gain_vs_v1.2": table(T, d_c, ""), "share_not_v1.2": float((oof != 0).mean()),
                                      "chosen_mix": {cls_items[j]: int((oof == j).sum()) for j in np.unique(oof)}}
    print("C overall", float(d_c.mean()), flush=True)
    # what the regressors learned: oracle-by-menu vs selector, and agreement
    res["menu_oracle_for_reference"] = "see q4_oracle.json kinds.menu"
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


def curve(T, X, P, G):
    sys.path.insert(0, str(REPO / "src" / "spikes" / "mc"))
    from fit import load_preds, select_shrunk  # the spike's own M4s selection (config + per-stratum lambda)

    S = load_preds("train")
    pos = {r["task_id"]: i for i, r in enumerate(S["rows"])}  # the spike's file is ordered by date: align by task id
    order = np.array([pos[r["task_id"]] for r in T.rows])
    y, st, M4 = S["y"][order], S["strata"][order], S["M4"][order]
    assert np.allclose(y, T.y) and (st == T.st).all()
    folds = event_folds(T.ev)
    avail = ~np.isnan(P)
    ev_arr = np.array(T.ev)
    res = {"sizes": {}, "design": "event-grouped 5-fold (seed 0 folds); the training folds' EVENTS are subsampled to the fraction; "
                                  "3 seeded repeats (seed = 1000 + repeat) at 25/50/75%; at 100% the training set is the same every "
                                  "time (everything is seeded and deterministic), so one run stands for the 3 repeats. Test fold: never subsampled."}
    for frac in (0.25, 0.5, 0.75, 1.0):
        reps = []
        for rep in range(3 if frac < 1 else 1):
            rng = np.random.default_rng(1000 + rep)
            d_m4s, d_sel = np.zeros(T.n), np.zeros(T.n)
            for f in range(folds.max() + 1):
                te = folds == f
                tr_events = sorted(set(ev_arr[~te]))
                keep = set(rng.permutation(tr_events)[: max(1, int(round(frac * len(tr_events))))]) if frac < 1 else set(tr_events)
                tr = (~te) & np.isin(ev_arr, list(keep))
                # M4s: config + lambda per stratum chosen on the (subsampled) training rows, scored on the test fold
                c, lam = select_shrunk(y, M4, st, tr)
                kl_m4s = kl_vec(y[te], shrink(M4[te, c], st[te], lam, V12_BASE))
                d_m4s[te] = T.kl["v1.2"][te] - kl_m4s
                # selector R (tau = 0)
                pr = fit_predict_R(X, G, tr, te)
                pick = choose(pr, avail[te], TAU_PRIMARY)
                kl_s = realised(G, P, T, np.flatnonzero(te), pick)
                d_sel[te] = T.kl["v1.2"][te] - kl_s
            reps.append({"M4s": d_m4s, "selector_R": d_sel})
            print(f"frac {frac} rep {rep}: M4s {d_m4s.mean():+.4f} selector {d_sel.mean():+.4f}", flush=True)
        out = {}
        for meth in ("M4s", "selector_R"):
            dbar = np.mean([r[meth] for r in reps], 0)  # per-task gain averaged over the repeats
            out[meth] = {"mean_gain_per_repeat_overall": [float(r[meth].mean()) for r in reps], "gain_averaged_over_repeats": table(T, dbar, "")}
        res["sizes"][str(frac)] = {"training_events_per_fold_mean": float(np.mean([len(set(ev_arr[folds != f])) for f in range(5)]) * frac),
                                   **out}
    return res


def main() -> None:
    mode = sys.argv[1]
    before = check_db()
    T = Table(load_rows())
    X, cols, P, G = features(T)
    print("features", X.shape, "items", len(ITEMS), "avail share", float((~np.isnan(P)).mean()), flush=True)
    res = cv(T, X, P, G) if mode == "cv" else curve(T, X, P, G)
    res.update({"label": "TRAIN ONLY. Out-of-fold, event-grouped. DESCRIPTIVE.", "features": cols, "hgb_params": HGB, "tau_primary": TAU_PRIMARY})
    res["pm_db_sha256_before"], res["pm_db_sha256_after"] = before, check_db()
    out_json(EVAL / f"q4_selector_cv.json" if mode == "cv" else EVAL / "q5_learning_curve.json", res)


if __name__ == "__main__":
    main()
