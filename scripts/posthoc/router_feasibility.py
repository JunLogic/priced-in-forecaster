"""PART 2, POST-HOC, DESCRIPTIVE, not a gate: can a realistic router (features known before the outcome) pick the model
over the heuristic where it wins? FEASIBILITY only, not a G3 candidate. Fitted on val, evaluated on dev; BOTH are
design sets (D-37), so the dev number is optimistic for anything chosen after reading these reports.

Router: "use the model's prediction if the classifier says it beats the heuristic, else the heuristic's".
Label (val only): y = d > 1e-9, with d = kl_heuristic - kl_model.
Features (all known at the task's as-of, before the outcome; NO outcome-derived feature):
    stratum (one-hot), n same-event siblings in the context, n context markets, model family == heuristic family,
    model spec crosses events (any input's series != target's), n model inputs, |p_model - p_heuristic|, spec valid.
Models (fixed seed 0): logistic regression (standardised features, C = 1) and a small gradient-boosted tree
(100 trees, depth 2, learning rate 0.05, subsample 0.8).
Threshold: chosen on val only, from 5-fold event-grouped out-of-fold probabilities, as the cut that maximises the
val mean improvement of the routed arm over the heuristic (candidates: every distinct OOF probability, plus "never
route"). The final classifier is then refit on all of val and applied once to dev with that threshold.
Arms: SFT and SFT with the partition-only guardrail (D-39). GRPO has no val records, so it cannot be fitted.

    python scripts/posthoc/router_feasibility.py      -> eval/posthoc/router_feasibility.json
"""

from __future__ import annotations

import numpy as np
from posthoc_common import (REPO, STRATA, TASK_TABLE, TIE, arm_records, boot, check_pm_db, db_path, load_event_map, out_json,
                    read_jsonl)
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
FEATURES = [*(f"stratum={s}" for s in STRATA), "n_siblings", "n_context", "same_family_as_heuristic",
            "crosses_events", "n_inputs", "abs_p_model_minus_p_heuristic", "spec_valid"]


def make_models() -> dict:
    return {"logistic": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)),
            "gbt": GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8,
                                              random_state=SEED)}


def features(arm: str, split: str, event_of: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    recs = arm_records(arm, split, event_of)
    table = {r["task_id"]: r for r in read_jsonl(TASK_TABLE.format(split=split))}
    X, rows = [], []
    for r in recs:
        t = table[r["task_id"]]
        spec = t["models"]["sft"]["spec"]
        inputs = t["models"]["sft"]["inputs"]
        fam = r["family"] if r["valid"] else None
        if arm == "sft_pguard" and r["guard_fired"]:  # the guarded arm executed copy-nearest
            inputs, fam = [t["nearest_id"]], "copy"
        elif spec is None:
            inputs = []
        cross = any(event_of[m] != r["event"] for m in inputs)
        X.append([*(float(r["stratum"] == s) for s in STRATA), t["n_siblings"], t["n_context"],
                  float(fam is not None and fam == r["heuristic_family"]), float(cross), len(inputs),
                  abs(r["p_model"] - r["p_heuristic"]), float(bool(r["valid"]))])
        rows.append(r)
    return np.array(X, float), np.array([r["d"] for r in rows]), rows


def disagree_auc(X: np.ndarray, y: np.ndarray, prob: np.ndarray) -> dict:
    m = X[:, FEATURES.index("abs_p_model_minus_p_heuristic")] > TIE
    return {"n": int(m.sum()), "positive_rate": float(y[m].mean()), "auc": float(roc_auc_score(y[m], prob[m]))}


def routed_gain(d: np.ndarray, route: np.ndarray) -> float:
    return float(np.where(route, d, 0.0).mean())


def choose_threshold(prob: np.ndarray, d: np.ndarray) -> dict:
    cands = np.unique(prob)
    best = {"threshold": float("inf"), "val_oof_gain": 0.0, "val_oof_share_routed": 0.0}  # never route
    for c in cands:
        route = prob >= c
        g = routed_gain(d, route)
        if g > best["val_oof_gain"] + 1e-15:
            best = {"threshold": float(c), "val_oof_gain": g, "val_oof_share_routed": float(route.mean())}
    return best


def evaluate(d: np.ndarray, route: np.ndarray, rows: list[dict]) -> dict:
    ev = [r["event"] for r in rows]
    gain = np.where(route, d, 0.0)
    out = {"router_vs_heuristic": boot(gain, ev), "share_routed": float(route.mean()), "n_routed": int(route.sum()),
           "routed_share_beats": float((d[route] > TIE).mean()) if route.any() else None,
           "routed_share_loses": float((d[route] < -TIE).mean()) if route.any() else None,
           "always_model_vs_heuristic": boot(d, ev), "oracle_vs_heuristic": boot(np.maximum(d, 0), ev),
           "by_stratum": {}}
    for s in STRATA:
        m = np.array([r["stratum"] == s for r in rows])
        out["by_stratum"][s] = {"router_vs_heuristic": boot(gain[m], [e for e, k in zip(ev, m) if k]),
                                "share_routed": float(route[m].mean())}
    return out


def main() -> None:
    before = check_pm_db()
    event_of = load_event_map(db_path())
    result = {"label": "POST-HOC, DESCRIPTIVE, not a gate; feasibility only, not a G3 candidate. Fit and threshold on "
                       "val, evaluated once on dev; both are design sets (D-37).",
              "features": FEATURES, "label_definition": "y = (kl_heuristic - kl_model) > 1e-9",
              "seed": SEED, "cv": "GroupKFold(5) by event on val (out-of-fold probabilities for the threshold)",
              "bootstrap": {"draws": 2000, "seed": 0, "cluster": "event"},
              "not_fitted": {"grpo": "no GRPO val records (only dev, G2)"}, "arms": {}}
    for arm in ("sft", "sft_pguard"):
        Xv, dv, rv = features(arm, "val", event_of)
        Xd, dd, rd = features(arm, "dev", event_of)
        yv, yd = dv > TIE, dd > TIE
        groups = [r["event"] for r in rv]
        arm_out = {"val_n": len(rv), "val_positive_rate": float(yv.mean()), "dev_positive_rate": float(yd.mean()),
                   "models": {}}
        for name, model in make_models().items():
            oof = np.zeros(len(yv))
            for tr, te in GroupKFold(n_splits=5).split(Xv, yv, groups):
                m = make_models()[name].fit(Xv[tr], yv[tr])
                oof[te] = m.predict_proba(Xv[te])[:, 1]
            thr = choose_threshold(oof, dv)
            model.fit(Xv, yv)
            pd_ = model.predict_proba(Xd)[:, 1]
            route_dev = pd_ >= thr["threshold"]
            route_val_in = model.predict_proba(Xv)[:, 1] >= thr["threshold"]
            if name == "logistic":
                coef = model[-1].coef_[0]
                importance = {"standardised_coefficient": dict(zip(FEATURES, map(float, coef)))}
            else:
                importance = {"impurity": dict(zip(FEATURES, map(float, model.feature_importances_)))}
            perm = permutation_importance(model, Xv, yv, scoring="roc_auc", n_repeats=20, random_state=SEED)
            importance["permutation_auc_drop_val"] = dict(zip(FEATURES, map(float, perm.importances_mean)))
            arm_out["models"][name] = {
                "threshold": thr,
                "val_auc_oof": float(roc_auc_score(yv, oof)),
                "dev_auc": float(roc_auc_score(yd, pd_)),
                # ties (|p_model - p_heuristic| = 0) make the AUC look good; this is winners vs losers where they differ
                "val_auc_oof_disagreeing": disagree_auc(Xv, yv, oof),
                "dev_auc_disagreeing": disagree_auc(Xd, yd, pd_),
                "val_in_sample_refit": {"gain": routed_gain(dv, route_val_in), "share_routed": float(route_val_in.mean())},
                "dev": evaluate(dd, route_dev, rd),
                "importance": importance,
            }
        result["arms"][arm] = arm_out
    result["pm_db_sha256"] = {"before": before, "after": check_pm_db()}
    out_json("eval/posthoc/router_feasibility.json", result)

    def f(c):
        return f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"
    for arm, a in result["arms"].items():
        for name, m in a["models"].items():
            dv = m["dev"]
            print(f"{arm:10s} {name:8s} thr {m['threshold']['threshold']:.3f} val-oof gain {m['threshold']['val_oof_gain']:+.4f} "
                  f"routed {m['threshold']['val_oof_share_routed']:.1%} | AUC oof {m['val_auc_oof']:.3f} dev {m['dev_auc']:.3f} "
                  f"disagreeing oof {m['val_auc_oof_disagreeing']} dev {m['dev_auc_disagreeing']} | "
                  f"DEV router {f(dv['router_vs_heuristic'])} routed {dv['share_routed']:.1%} "
                  f"(beats {dv['routed_share_beats']}, loses {dv['routed_share_loses']}) | always {f(dv['always_model_vs_heuristic'])} "
                  f"oracle {f(dv['oracle_vs_heuristic'])}")
            print("   ", {s: (f(v['router_vs_heuristic']), round(v['share_routed'], 3)) for s, v in dv["by_stratum"].items()})
            print("   ", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in m["importance"].items()})


if __name__ == "__main__":
    main()
