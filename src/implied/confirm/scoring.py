"""The scorer of the Kalshi confirmation: the only place that reads truth prices and settlement facts.

It refuses to run unless the runner's done marker exists and the predictions file still has the SHA-256 the marker
recorded (predictions are written and hashed before any truth is read). It also refuses a second look: the one-look
guard file is created before the first truth is read and never overwritten. In PR 6 it runs on synthetic data only.

Definitions (fixed here, before any score exists):

* shrink: ``q = sigmoid(lam * logit(p) + (1 - lam) * logit(b))``, ``lam_HP = 0.56``, ``lam_HP0 = 0.55`` (no refit),
  ``b`` the per-stratum Kalshi base rate B (``b_fit.json``). A fallback prediction is ``b`` itself.
* loss: ``KL(truth || q)`` in nats per task (``reward.kl``, truth the price at as-of + 7 d).
* gain = KL(reference) - KL(arm); event-clustered percentile bootstrap, 2,000 draws, seed 0.
* PRIMARY (both, intersection-union): G1 = KL(B) - KL(shrunk HP), G2 = KL(V) - KL(shrunk HP); lower 95% bound > 0.
* M2: direction rate of raw HP0 on moved tasks (|p - b| >= 0.02): share with sign(p - b) = sign(truth - b); flag if its
  lower 95% bound (same bootstrap) > 0.72. M3: the G1 mean on as-of >= 2026-10-15 has the sign of the whole-cohort G1.
* a fallback rate above 10% in an arm gives "inconclusive: fallbacks".

Added before the freeze (D-67d, D-67e; synthetic data only):

* SENSITIVITY, reported, never GO (D-67d): the prediction distribution (deciles of shrunk HP, shrunk HP0 and B, per
  stratum and overall); G1, G2 and the clue increment with the Polymarket train B (``PM_TRAIN_B``) in the shrink step
  only (the reference B and the arms' raw predictions are unchanged; a fallback's raw value is the Kalshi B, shrunk
  like any other prediction); G1, G2 and the clue increment with the same bootstrap clustered by situation cluster
  (``cohort.json``) instead of event.
* M1 is combined in code (D-67e): :func:`final_reading` takes the analysis (``scored.json``) and the M1 result
  (``memory_probe_result.json``; M1 flags iff the post-cutoff AUC lower 95% bound > 0.65) and applies the reading
  rule with M1, M2 and M3. It refuses if either input is missing. ``analyse`` alone gives only
  ``reading_before_M1``, which is never the final reading.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from implied.data.kalshi_scorer import KalshiScorer
from implied.forecaster.gates import BOOT_SEED, N_BOOT, cluster_bootstrap
from implied.forecaster.reward import kl
from implied.forecaster.shrinkage import shrink_prob

from .runner import sha256_file

LAMBDA = {"HP": 0.56, "HP0": 0.55}
MOVED = 0.02
M2_THRESHOLD = 0.72
LATE_FROM = "2026-10-15"
FALLBACK_MAX = 0.10
DAY = 86400
M1_FLAG_LOWER_BOUND = 0.65  # D-67e / v3 MEMORY SCREEN: flag iff the post-cutoff AUC lower 95% bound is above this
PM_TRAIN_B = {"ladder": 0.255, "siblings": 0.249, "isolated": 0.163, "hidden-event": 0.255}  # D-67d sensitivity only
DECILES = tuple(range(0, 101, 10))
READINGS = {
    "inconclusive": "inconclusive: fallbacks",
    "confirmed": "confirmed: Haiku 5.5 extracts clue signal zero-shot",
    "confounded": "confounded: possible memory; only the HP-vs-HP0 increment is interpretable",
    "not_confirmed": "not confirmed; the exploratory Haiku result does not replicate",
}


class ScoringRefused(RuntimeError):
    pass


def require_done(done_path, predictions_path) -> dict:
    done_path, predictions_path = Path(done_path), Path(predictions_path)
    if not done_path.exists():
        raise ScoringRefused(f"no done marker at {done_path}: the forecast run has not finished")
    marker = json.loads(done_path.read_text(encoding="utf-8"))
    if sha256_file(predictions_path) != marker.get("predictions_sha256"):
        raise ScoringRefused("the predictions file differs from the hash in the done marker")
    return marker


def claim_one_look(guard_path, marker: dict) -> None:
    """Created before the first truth is read; a second look is refused (it would be post-hoc)."""
    guard_path = Path(guard_path)
    try:
        with open(guard_path, "x", encoding="utf-8") as f:
            json.dump({"predictions_sha256": marker["predictions_sha256"]}, f)
    except FileExistsError:
        raise ScoringRefused(f"{guard_path} exists: the one look at the cohort has been used") from None


def load_truths(world, rows: dict) -> dict:
    """Price at as-of + 7 d, at most 2 days old (as the task builder). Raises if one is missing."""
    out = {}
    for tid, r in rows.items():
        y = world.cache.at(r["target_id"], r["as_of"] + 7 * DAY, max_age=2 * DAY)
        if y is None:
            raise ScoringRefused(f"{tid}: no truth price")
        out[tid] = float(y)
    return out


def sealed_flags(db_path, rows: dict) -> dict:
    scorer = KalshiScorer(db_path)
    try:
        flags = {}
        for tid, r in rows.items():
            rec = scorer.record(r["target_id"])
            flags[tid] = None if rec is None else bool(rec.sealed)
        return flags
    finally:
        scorer.close()


# ------------------------------------------------------------------ pure analysis (synthetic data in tests)
def _ci(diff, events) -> dict:
    return cluster_bootstrap(np.asarray(diff, float), list(events), n_boot=N_BOOT, seed=BOOT_SEED)


def _slice(ids, rows, g1, g2, inc, events) -> dict:
    idx = [i for i, t in enumerate(ids) if t in rows]
    if not idx:
        return {"n": 0}
    ev = [events[i] for i in idx]
    return {"n": len(idx), "events": len(set(ev)), "G1": _ci(g1[idx], ev), "G2": _ci(g2[idx], ev),
            "HP0_minus_HP": _ci(inc[idx], ev)}


def _deciles(x) -> list:
    return [round(float(v), 6) for v in np.percentile(np.asarray(x, float), DECILES)]


def prediction_distribution(ids: list, rows: dict, series: dict) -> dict:
    """D-67d: deciles (0th, 10th, ..., 100th percentile) of each named prediction series, overall and per stratum."""
    strata = {"all": list(range(len(ids)))}
    for i, t in enumerate(ids):
        strata.setdefault(rows[t]["stratum"], []).append(i)
    return {"percentiles": list(DECILES),
            **{s: {"n": len(idx), **{name: _deciles(np.asarray(v)[idx]) for name, v in series.items()}}
               for s, idx in sorted(strata.items())}}


def analyse(rows: dict, preds: dict, base: dict, truth: dict, sealed: dict | None = None,
            pm_base: dict | None = None, clusters: dict | None = None) -> dict:
    """``rows``: contexts rows; ``preds``: {"HP": {tid: {"p", "fallback"}}, "HP0": ...}; ``base``: {stratum: B};
    ``truth``: {tid: price}; ``sealed``: {tid: bool or None}. D-67d sensitivities: ``pm_base`` {stratum: Polymarket
    train B} for the shrink-step sensitivity; ``clusters`` {event: situation cluster} for the cluster bootstrap. Each
    is computed only when given (``score_confirm.py`` always gives both)."""
    ids = sorted(rows)
    events = [rows[t]["event"] for t in ids]
    b = np.array([base[rows[t]["stratum"]] for t in ids])
    y = np.array([truth[t] for t in ids])
    raw = {a: np.array([preds[a][t]["p"] for t in ids]) for a in LAMBDA}
    fb = {a: np.array([bool(preds[a][t]["fallback"]) for t in ids]) for a in LAMBDA}
    q = {a: np.array([shrink_prob(p, bb, LAMBDA[a], "logit") for p, bb in zip(raw[a], b)]) for a in LAMBDA}
    v = np.array([rows[t]["v"]["p"] for t in ids])
    loss = lambda p: np.array([kl(float(yy), float(pp)) for yy, pp in zip(y, p)])  # noqa: E731
    kl_b, kl_v = loss(b), loss(v)
    kl_hp, kl_hp0 = loss(q["HP"]), loss(q["HP0"])
    kl_hp_raw, kl_hp0_raw = loss(raw["HP"]), loss(raw["HP0"])
    g1, g2, inc = kl_b - kl_hp, kl_v - kl_hp, kl_hp0 - kl_hp
    out = {"n_tasks": len(ids), "n_events": len(set(events)),
           "mean_kl": {"B": float(kl_b.mean()), "V": float(kl_v.mean()), "HP_shrunk": float(kl_hp.mean()),
                       "HP0_shrunk": float(kl_hp0.mean()), "HP_raw": float(kl_hp_raw.mean()),
                       "HP0_raw": float(kl_hp0_raw.mean())},
           "G1": _ci(g1, events), "G2": _ci(g2, events)}
    out["G1"]["pass"] = bool(out["G1"]["lo"] is not None and out["G1"]["lo"] > 0)
    out["G2"]["pass"] = bool(out["G2"]["lo"] is not None and out["G2"]["lo"] > 0)
    out["primary_pass"] = out["G1"]["pass"] and out["G2"]["pass"]
    out["secondary"] = {
        "HP0_shrunk_minus_HP_shrunk": _ci(inc, events),
        "B_minus_HP_raw": _ci(kl_b - kl_hp_raw, events), "V_minus_HP_raw": _ci(kl_v - kl_hp_raw, events)}
    # direction rate on moved tasks
    out["direction"] = {}
    for a in LAMBDA:
        moved = np.abs(raw[a] - b) >= MOVED
        right = ((raw[a] - b) * (y - b) > 0)[moved].astype(float)
        mv_events = [e for e, m in zip(events, moved) if m]
        out["direction"][a] = {"moved": int(moved.sum()), "rate": float(right.mean()) if len(right) else None,
                               "ci": _ci(right, mv_events) if len(right) else None}
    m2 = out["direction"]["HP0"]["ci"]
    late = np.array([rows[t]["as_of_date"] >= LATE_FROM for t in ids])
    g1_late = float(g1[late].mean()) if late.any() else None
    out["memory"] = {
        "M2_HP0_direction_rate": out["direction"]["HP0"]["rate"], "M2_lower_95": None if not m2 else m2["lo"],
        "M2_flag": bool(m2 and m2["lo"] is not None and m2["lo"] > M2_THRESHOLD),
        "M3_G1_late_mean": g1_late, "M3_late_tasks": int(late.sum()),
        "M3_flag": bool(g1_late is not None and out["G1"]["mean"] is not None
                        and math.copysign(1, g1_late) != math.copysign(1, out["G1"]["mean"])),
        "M1": "combined by final_reading() from memory_probe_result.json (D-67e); not part of 'flag' here"}
    out["memory"]["flag"] = out["memory"]["M2_flag"] or out["memory"]["M3_flag"]
    out["fallback"] = {a: {"n": int(fb[a].sum()), "rate": float(fb[a].mean())} for a in LAMBDA}
    out["fallback"]["fallback_guard_tripped"] = any(out["fallback"][a]["rate"] > FALLBACK_MAX for a in LAMBDA)
    # slices
    arr = lambda key: np.array([rows[t][key] for t in ids])  # noqa: E731
    sl: dict = defaultdict(dict)
    groupings = {
        "stratum": {t: rows[t]["stratum"] for t in ids},
        "structure_class": {t: rows[t].get("structure_class") for t in ids},
        "as_of_month": {t: rows[t]["as_of_date"][:7] for t in ids},
        "crypto": {t: "crypto" if rows[t]["crypto"] else "no crypto" for t in ids},
        "sealed_vs_settled": {t: {True: "sealed", False: "settled", None: "unknown"}[(sealed or {}).get(t)] for t in ids}}
    for name, mapping in groupings.items():
        for value in sorted({str(x) for x in mapping.values()}):
            members = {t for t in ids if str(mapping[t]) == value}
            sl[name][value] = _slice(ids, members, g1, g2, inc, events)
    nc = {t for t in ids if not rows[t]["crypto"]}
    sl["without_crypto_all"] = _slice(ids, nc, g1, g2, inc, events)
    out["slices"] = dict(sl)
    # D-67d: SENSITIVITY, reported only, never part of GO
    sens: dict = {"note": "SECONDARY / sensitivity (D-67d); never part of GO"}
    sens["prediction_distribution"] = prediction_distribution(
        ids, rows, {"HP_shrunk": q["HP"], "HP0_shrunk": q["HP0"], "B": b})
    if pm_base is not None:
        b_pm = np.array([pm_base[rows[t]["stratum"]] for t in ids])
        q_pm = {a: np.array([shrink_prob(p, bb, LAMBDA[a], "logit") for p, bb in zip(raw[a], b_pm)]) for a in LAMBDA}
        kl_hp_pm, kl_hp0_pm = loss(q_pm["HP"]), loss(q_pm["HP0"])
        sens["polymarket_b_in_shrink"] = {
            "pm_base": dict(pm_base), "rule": "shrink toward the Polymarket train B; reference B, V and raw "
            "predictions unchanged", "mean_kl": {"HP_shrunk_pm": float(kl_hp_pm.mean()),
                                                 "HP0_shrunk_pm": float(kl_hp0_pm.mean())},
            "G1": _ci(kl_b - kl_hp_pm, events), "G2": _ci(kl_v - kl_hp_pm, events),
            "HP0_shrunk_minus_HP_shrunk": _ci(kl_hp0_pm - kl_hp_pm, events)}
    if clusters is not None:
        missing = sorted({e for e in events if e not in clusters})
        if missing:
            raise ScoringRefused(f"no situation cluster for {len(missing)} events, e.g. {missing[:3]}")
        cl = [clusters[e] for e in events]
        sens["situation_cluster_bootstrap"] = {
            "clusters": len(set(cl)), "G1": _ci(g1, cl), "G2": _ci(g2, cl), "HP0_shrunk_minus_HP_shrunk": _ci(inc, cl)}
    out["sensitivity"] = sens
    out["reading_before_M1"] = reading(out)
    out["reading_note"] = ("reading_before_M1 combines M2 and M3 only and is NOT the final reading; the final reading "
                           "comes from final_reading(scored, memory_probe_result) (D-67e)")
    return out


def reading(out: dict, m1_flag: bool = False) -> str:
    """The v3 reading rule. ``m1_flag`` is False only inside :func:`analyse` (``reading_before_M1``)."""
    if out["fallback"]["fallback_guard_tripped"]:
        return READINGS["inconclusive"]
    if out["primary_pass"]:
        if out["memory"]["M2_flag"] or out["memory"]["M3_flag"] or m1_flag:
            return READINGS["confounded"]
        return READINGS["confirmed"]
    return READINGS["not_confirmed"]


# ------------------------------------------------------------------ the final reading, with M1 (D-67e)
def m1_reading(probe: dict | None, sets_sha256: str | None = None) -> dict:
    """M1 from ``memory_probe_result.json`` (``score_probe.py``): flag iff the post-cutoff AUC lower 95% bound is above
    0.65. Recomputed from the bound and checked against the file's own ``flag``. A post-cutoff set with one outcome
    class has no AUC: it cannot flag, and this is reported. ``sets_sha256``: the frozen probe sets' hash to check."""
    if probe is None:
        raise ScoringRefused("no M1 result (memory_probe_result.json): no final reading without M1 (D-67e)")
    post = (probe.get("sets") or {}).get("post_cutoff")
    if not isinstance(post, dict):
        raise ScoringRefused("the M1 result has no post_cutoff set")
    if sets_sha256 is not None and str(probe.get("sets_sha256", "")).upper() != sets_sha256.upper():
        raise ScoringRefused("the M1 result was scored on other probe sets than the frozen memory_probe_sets.json")
    lo = post.get("lo")
    computable = lo is not None and isinstance(lo, (int, float)) and math.isfinite(lo)
    flag = bool(computable and lo > M1_FLAG_LOWER_BOUND)
    if "flag" in probe and bool(probe["flag"]) != flag:
        raise ScoringRefused(f"the M1 file says flag={probe['flag']} but its post-cutoff lower bound {lo} says {flag}")
    ctrl = (probe.get("sets") or {}).get("positive_control") or {}
    return {"M1_flag": flag, "rule": f"post_cutoff AUC lower 95% bound > {M1_FLAG_LOWER_BOUND}",
            "post_cutoff_auc": post.get("auc"), "post_cutoff_lower_95": lo if computable else None,
            "post_cutoff_upper_95": post.get("hi"), "post_cutoff_scored": post.get("scored"),
            "post_cutoff_dropped_no_outcome": post.get("dropped_no_outcome"), "auc_computable": computable,
            "positive_control_auc": ctrl.get("auc"), "positive_control_lower_95": ctrl.get("lo"),
            "control_detects_memory_descriptive": probe.get("control_detects_memory"),
            "probe_predictions_sha256": probe.get("predictions_sha256"), "probe_sets_sha256": probe.get("sets_sha256")}


def final_reading(scored: dict | None, probe: dict | None, sets_sha256: str | None = None) -> dict:
    """D-67e: the final reading line from the cohort analysis (``scored.json``) and the M1 result. Refuses if either
    is missing. The rule is v3's, unchanged: fallbacks > 10% -> inconclusive; G1 and G2 pass and no memory flag (M1,
    M2, M3) -> confirmed; G1 and G2 pass with any flag -> confounded; otherwise not confirmed."""
    if scored is None:
        raise ScoringRefused("no cohort analysis (scored.json): no final reading")
    m1 = m1_reading(probe, sets_sha256)
    mem = scored["memory"]
    flags = [name for name, on in (("M1", m1["M1_flag"]), ("M2", mem["M2_flag"]), ("M3", mem["M3_flag"])) if on]
    line = reading(scored, m1_flag=m1["M1_flag"])
    return {"reading": line, "memory_flags_raised": flags, "M1": m1,
            "M2": {"M2_flag": mem["M2_flag"], "HP0_direction_rate": mem["M2_HP0_direction_rate"],
                   "lower_95": mem["M2_lower_95"], "threshold": M2_THRESHOLD},
            "M3": {"M3_flag": mem["M3_flag"], "G1_late_mean": mem["M3_G1_late_mean"], "late_tasks": mem["M3_late_tasks"],
                   "G1_mean": scored["G1"]["mean"], "late_from": LATE_FROM},
            "G1_pass": scored["G1"]["pass"], "G2_pass": scored["G2"]["pass"],
            "fallback_guard_tripped": scored["fallback"]["fallback_guard_tripped"],
            "changed_by_M1": line != scored.get("reading_before_M1", line)}


def final_reading_files(scored_path, probe_path, sets_sha256: str | None = None) -> dict:
    """:func:`final_reading` from the two files; refuses if either file does not exist."""
    scored_path, probe_path = Path(scored_path), Path(probe_path)
    for p, what in ((scored_path, "cohort analysis"), (probe_path, "M1 result")):
        if not p.exists():
            raise ScoringRefused(f"no {what} at {p}: no final reading (D-67e)")
    return final_reading(json.loads(scored_path.read_text(encoding="utf-8")),
                         json.loads(probe_path.read_text(encoding="utf-8")), sets_sha256)


# ------------------------------------------------------------------ SIGNAL_CONFIRM_RESULT_numbers.md
def _fmt(ci: dict | None) -> str:
    if not ci or ci.get("mean") is None:
        return "n/a"
    return f"{ci['mean']:+.4f} [{ci['lo']:+.4f}, {ci['hi']:+.4f}]"


def numbers_markdown(out: dict, final: dict) -> str:
    """The numbers file the scorer writes next to ``scored.json``: final reading first, then the pre-registered
    numbers; the D-67d sensitivities under their own heading. Every number comes from ``out`` and ``final``."""
    L = ["# Kalshi confirmation: numbers (written by score_confirm.py; no hand edits)", "",
         f"**Final reading (D-67e, code-combined with M1): {final['reading']}**", "",
         f"Memory flags raised: {', '.join(final['memory_flags_raised']) or 'none'}. "
         f"Reading before M1 (M2 and M3 only, not final): {out.get('reading_before_M1')}.", "",
         f"Tasks {out['n_tasks']}, events {out['n_events']}.", "", "## PRIMARY", "",
         "| gate | mean [95% CI] | pass |", "|---|---|---|",
         f"| G1 KL(B) - KL(shrunk HP) | {_fmt(out['G1'])} | {out['G1']['pass']} |",
         f"| G2 KL(V) - KL(shrunk HP) | {_fmt(out['G2'])} | {out['G2']['pass']} |", "",
         "## Memory screen", "",
         f"- M1: post-cutoff AUC {final['M1']['post_cutoff_auc']}, lower 95% {final['M1']['post_cutoff_lower_95']} "
         f"(flag if > {M1_FLAG_LOWER_BOUND}): flag {final['M1']['M1_flag']}; positive-control AUC "
         f"{final['M1']['positive_control_auc']} (descriptive).",
         f"- M2: HP0 direction rate {out['memory']['M2_HP0_direction_rate']}, lower 95% {out['memory']['M2_lower_95']} "
         f"(flag if > {M2_THRESHOLD}): flag {out['memory']['M2_flag']}.",
         f"- M3: G1 mean on as-of >= {LATE_FROM} {out['memory']['M3_G1_late_mean']} ({out['memory']['M3_late_tasks']} "
         f"tasks) vs whole {out['G1']['mean']}: flag {out['memory']['M3_flag']}.", "",
         "## Fallbacks", "", *[f"- {a}: {out['fallback'][a]['n']} ({out['fallback'][a]['rate']:.1%})" for a in LAMBDA],
         f"- guard (> {FALLBACK_MAX:.0%} in an arm) tripped: {out['fallback']['fallback_guard_tripped']}", "",
         "## Mean KL (nats)", "", *[f"- {k}: {v:.5f}" for k, v in out["mean_kl"].items()], "",
         "## SECONDARY", "", *[f"- {k}: {_fmt(v)}" for k, v in out["secondary"].items()],
         *[f"- direction rate {a} on moved tasks: {d['rate']} ({d['moved']} moved), CI {_fmt(d['ci'])}"
           for a, d in out["direction"].items()], "",
         "### Slices (G1 | G2 | HP0 - HP)", "", "| slice | value | n | events | G1 | G2 | HP0 - HP |",
         "|---|---|---|---|---|---|---|"]
    for name, vals in out["slices"].items():
        items = {"all": vals} if "n" in vals else vals
        for value, s in items.items():
            if s.get("n"):
                L.append(f"| {name} | {value} | {s['n']} | {s['events']} | {_fmt(s['G1'])} | {_fmt(s['G2'])} | "
                         f"{_fmt(s['HP0_minus_HP'])} |")
            else:
                L.append(f"| {name} | {value} | 0 | 0 | n/a | n/a | n/a |")
    sens = out.get("sensitivity", {})
    L += ["", "## SENSITIVITY (D-67d; reported only, never GO)", ""]
    if "polymarket_b_in_shrink" in sens:
        s = sens["polymarket_b_in_shrink"]
        L += [f"- Polymarket B in the shrink step: G1 {_fmt(s['G1'])}; G2 {_fmt(s['G2'])}; HP0 - HP "
              f"{_fmt(s['HP0_shrunk_minus_HP_shrunk'])}"]
    if "situation_cluster_bootstrap" in sens:
        s = sens["situation_cluster_bootstrap"]
        L += [f"- bootstrap by situation cluster ({s['clusters']} clusters): G1 {_fmt(s['G1'])}; G2 {_fmt(s['G2'])}; "
              f"HP0 - HP {_fmt(s['HP0_shrunk_minus_HP_shrunk'])}"]
    dist = sens.get("prediction_distribution")
    if dist:
        L += ["", "### Prediction distribution (percentiles " + ", ".join(map(str, dist["percentiles"])) + ")", "",
              "| stratum | n | series | percentiles |", "|---|---|---|---|"]
        for s, d in dist.items():
            if s == "percentiles":
                continue
            for name, v in d.items():
                if name != "n":
                    L.append(f"| {s} | {d['n']} | {name} | {' '.join(f'{x:.3f}' for x in v)} |")
    return "\n".join(L) + "\n"
