"""Model selection for the Qwen cohort test, on TUNE only (docs/build/QWEN_KALSHI_PREREG_DRAFT.md, section 5).

Registered before any training (``eval/qwen_test/candidates.json``): at most 5 candidate configurations (D-73), the metric,
the tie margin and the tie order. This module applies that rule to TUNE evaluation reports
(``scripts/distill/train.py evaluate``: ``{"lambda_fit": ..., "tune": evaluate(...)}``) and nothing else.

Rule:

1. Only registered candidates; at most ``max_configs``; a candidate may be "not_run" (for example the 4B did not fit
   in VRAM), which is reported, never an error.
2. Every evaluated candidate: target ``realised_t7`` (teacher targets are ablations, D-69, never eligible); lambda
   fitted on TRAIN out-of-fold predictions; the same TUNE rows (hash, tasks, events) as every other candidate; TUNE
   events pass the D-54 training guard (``forecaster.exclusions.check_events``) and hold no cohort event.
3. Metric: TUNE mean of ``KL(B) - KL(shrunk q)`` (``tune.vs_B.mean``; its event-clustered 95% interval is reported).
4. Leader = highest metric. Every candidate within ``tie_margin`` nats of the leader ties with it; among the tied,
   the order is: fewer parameters, then soft-label before text, then Kalshi-only before + Polymarket, then id.
5. Futility (D-73 item 4, a pre-registered gate): spend the cohort look only if the selected candidate's TUNE point
   estimates against B AND against v1.2 are both above 0. Otherwise record "Qwen cohort test: not run (futility on
   TUNE)" and never score the cohort for this line.
6. D-74: every report carries the "sensitivity (D-74)" block (TUNE without the Fed-rate and same-quantity count
   tasks, same lambda and bootstrap). The output says whether the selected candidate's futility check also clears on
   that block; "if the selected config clears the futility check only with those tasks included, that is recorded
   with the result" (D-74). A report without the block, or without the v1.2 comparison, is refused.

The output carries the selected candidate's adapter, head, config and data hashes and both lambdas: the block the
freeze copies. lambda_Q0 = lambda_Q (D-73 item 2); a Q0 out-of-fold fit, if an entry has one, is copied as descriptive
only. Nothing else is ever scored on the cohort.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

from implied.forecaster import exclusions

__all__ = ["SelectionRefused", "MAX_CONFIGS", "TIE_MARGIN", "load_candidates", "validate_entry", "select", "tie_key"]

MAX_CONFIGS = 5  # D-73: C6 removed, max 5 candidates
TIE_MARGIN = 0.005  # nats; proposal (open item): about a third of the expected TUNE standard error
MODE_ORDER = {"soft": 0, "text": 1}


class SelectionRefused(RuntimeError):
    pass


def load_candidates(path_or_obj, *, allow_draft: bool = False) -> dict:
    body = path_or_obj if isinstance(path_or_obj, dict) else json.loads(Path(path_or_obj).read_text(encoding="utf-8"))
    if body.get("status") != "registered" and not allow_draft:
        raise SelectionRefused(f"the candidate list has status {body.get('status')!r}: it must be 'registered' (confirmed "
                               "by the architecture chat) before a selection counts; --allow-draft gives a DRAFT result")
    cands = body["candidates"]
    if len(cands) > body.get("max_configs", MAX_CONFIGS) or len(cands) > MAX_CONFIGS:
        raise SelectionRefused(f"{len(cands)} candidates registered; at most {MAX_CONFIGS}")
    ids = [c["id"] for c in cands]
    if len(set(ids)) != len(ids):
        raise SelectionRefused("duplicate candidate ids")
    for c in cands:
        for k in ("id", "model", "params_b", "target_mode", "polymarket_train", "caps"):
            if k not in c:
                raise SelectionRefused(f"candidate {c.get('id')} lacks {k!r}")
        if c["target_mode"] not in MODE_ORDER:
            raise SelectionRefused(f"candidate {c['id']}: target_mode {c['target_mode']!r}")
    return body


def tie_key(c: dict) -> tuple:
    return (float(c["params_b"]), MODE_ORDER[c["target_mode"]], bool(c["polymarket_train"]), c["id"])


def validate_entry(entry: dict, cand: dict, cohort_events: Optional[set] = None) -> None:
    """Refuses an evaluated entry that breaks rule 2."""
    cid = cand["id"]
    man, rep = entry.get("run_manifest") or {}, entry.get("report") or {}
    cfg = man.get("config") or {}
    if cfg.get("target_source", "realised_t7") != "realised_t7":
        raise SelectionRefused(f"{cid}: target {cfg.get('target_source')!r}; teacher targets are ablations (D-69)")
    if cfg.get("target_mode") != cand["target_mode"]:
        raise SelectionRefused(f"{cid}: trained target_mode {cfg.get('target_mode')!r}, registered {cand['target_mode']!r}")
    if cand["model"] not in str(cfg.get("model_path", "")).replace("--", "/"):
        raise SelectionRefused(f"{cid}: model path {cfg.get('model_path')!r} is not the registered {cand['model']!r}")
    if bool(cfg.get("fold", -1) >= 0):
        raise SelectionRefused(f"{cid}: the manifest is a fold model; the candidate is the all-TRAIN model")
    if not man.get("adapter_sha256") or (cand["target_mode"] == "soft" and not man.get("head_sha256")):
        raise SelectionRefused(f"{cid}: adapter or head hash missing from the run manifest")
    fit = rep.get("lambda_fit") or {}
    if entry.get("lambda_source") != "train_oof" or "lam" not in fit:
        raise SelectionRefused(f"{cid}: lambda must be fitted on TRAIN out-of-fold predictions (D-71)")
    tune = rep.get("tune") or {}
    if (tune.get("vs_B") or {}).get("mean") is None:
        raise SelectionRefused(f"{cid}: no TUNE gain against B in the report")
    if (tune.get("vs_v1.2") or {}).get("mean") is None:
        raise SelectionRefused(f"{cid}: no TUNE gain against v1.2 in the report (futility, D-73.4, needs it)")
    sens = (rep.get("sensitivity (D-74)") or {}).get("result") or {}
    if (sens.get("vs_B") or {}).get("mean") is None or (sens.get("vs_v1.2") or {}).get("mean") is None:
        raise SelectionRefused(f"{cid}: the report lacks the D-74 sensitivity (vs B and vs v1.2); D-74 requires it")
    events = entry.get("tune_events")
    if not events:
        raise SelectionRefused(f"{cid}: the TUNE event list is needed for the D-54 check")
    exclusions.check_events(events, f"TUNE selection, candidate {cid}")  # raises ExcludedEventError
    if cohort_events and set(events) & cohort_events:
        raise SelectionRefused(f"{cid}: TUNE holds cohort events")
    if len(set(events)) != tune.get("events"):
        raise SelectionRefused(f"{cid}: {len(set(events))} TUNE events listed, the report says {tune.get('events')}")


def select(candidates: dict, entries: Sequence[dict], *, cohort_events: Optional[set] = None,
           tie_margin: Optional[float] = None) -> dict:
    """``entries``: one per candidate that has a result: ``{"candidate_id", "status": "evaluated" | "not_run",
    "reason", "run_manifest", "report", "lambda_source", "lambda_fit_q0", "tune_rows_sha256", "tune_events"}``."""
    reg = {c["id"]: c for c in candidates["candidates"]}
    margin = float(candidates.get("tie_margin", TIE_MARGIN) if tie_margin is None else tie_margin)
    seen = set()
    for e in entries:
        cid = e.get("candidate_id")
        if cid not in reg:
            raise SelectionRefused(f"{cid!r} is not a registered candidate; only registered configurations compete")
        if cid in seen:
            raise SelectionRefused(f"two entries for {cid}")
        seen.add(cid)
    evaluated = [e for e in entries if e.get("status") == "evaluated"]
    not_run = [{"id": e["candidate_id"], "reason": e.get("reason")} for e in entries if e.get("status") == "not_run"]
    unknown = [e["candidate_id"] for e in entries if e.get("status") not in ("evaluated", "not_run")]
    if unknown:
        raise SelectionRefused(f"entries with an unknown status: {unknown}")
    missing = sorted(set(reg) - seen)
    if not evaluated:
        raise SelectionRefused("no evaluated candidate")
    for e in evaluated:
        validate_entry(e, reg[e["candidate_id"]], cohort_events)
    shas = {e.get("tune_rows_sha256") for e in evaluated}
    sizes = {(e["report"]["tune"]["n"], e["report"]["tune"]["events"]) for e in evaluated}
    if len(shas) != 1 or None in shas or len(sizes) != 1:
        raise SelectionRefused(f"candidates were evaluated on different TUNE rows: hashes {shas}, sizes {sizes}")
    table = []
    for e in evaluated:
        t = e["report"]["tune"]
        table.append({"id": e["candidate_id"], "metric_vs_B": t["vs_B"]["mean"], "vs_B": t["vs_B"],
                      "vs_v12": t.get("vs_v1.2"), "raw_vs_B": t.get("raw_vs_B"), "mean_kl": t.get("mean_kl"),
                      "lambda_Q": e["report"]["lambda_fit"]["lam"], **{k: reg[e["candidate_id"]][k] for k in
                                                                       ("model", "params_b", "target_mode",
                                                                        "polymarket_train", "caps")}})
    leader = max(r["metric_vs_B"] for r in table)
    tied = [r for r in table if r["metric_vs_B"] >= leader - margin]
    pick = min(tied, key=lambda r: tie_key(reg[r["id"]]))
    e = next(x for x in evaluated if x["candidate_id"] == pick["id"])
    man = e["run_manifest"]
    q0 = e.get("lambda_fit_q0") or {}  # descriptive only (D-73 item 2: lambda_Q0 = lambda_Q)
    v12 = (pick.get("vs_v12") or {}).get("mean")
    spend = pick["metric_vs_B"] > 0 and v12 is not None and v12 > 0
    sens_block = e["report"]["sensitivity (D-74)"]
    sres = sens_block["result"]
    s_b, s_v = sres["vs_B"]["mean"], sres["vs_v1.2"]["mean"]
    spend_wo = s_b > 0 and s_v > 0
    d74_record = {
        "futility_clears_without_d74_tasks": bool(spend_wo),
        "futility_clears_only_with_d74_tasks": bool(spend and not spend_wo),
        "vs_B_mean": s_b, "vs_v12_mean": s_v, "n": sres.get("n"), "events": sres.get("events"),
        "excluded_tasks": sens_block.get("excluded_tasks"), "excluded_by": sens_block.get("excluded_by"),
        "rule": sens_block.get("rule"),
        "text": ("D-74: the selected config clears the futility check only with the Fed-rate and same-quantity count "
                 "tasks included." if spend and not spend_wo else
                 "D-74: the futility check gives the same answer with and without the Fed-rate and same-quantity "
                 "count tasks." if spend == spend_wo else
                 "D-74: the selected config fails the futility check with all tasks and clears it without the "
                 "Fed-rate and same-quantity count tasks; the registered check uses all tasks."),
    }
    return {
        "status": "SELECTED" if candidates.get("status") == "registered" else "DRAFT (candidate list not registered)",
        "rule": {"metric": "TUNE mean KL(B) - KL(shrunk q)", "tie_margin_nats": margin,
                 "tie_order": "params_b, soft before text, Kalshi-only before +Polymarket, id",
                 "futility": "D-73.4: spend the cohort look only if TUNE vs B and vs v1.2 means are both > 0",
                 "max_configs": int(candidates.get("max_configs", MAX_CONFIGS)),
                 "teacher_targets": "ineligible (D-69)"},
        "selected": pick["id"], "tied_with_leader": sorted(r["id"] for r in tied), "leader_metric": leader,
        "table": sorted(table, key=lambda r: -r["metric_vs_B"]), "not_run": not_run, "no_entry": missing,
        "tune_rows_sha256": shas.pop(),
        "freeze_block": {"candidate_id": pick["id"], "model": pick["model"], "target_mode": pick["target_mode"],
                         "adapter_sha256": man["adapter_sha256"], "head_sha256": man.get("head_sha256"),
                         "config_sha256": man.get("config_sha256"), "data_sha256": man.get("data_sha256"),
                         "lambda_Q": pick["lambda_Q"], "lambda_Q0": pick["lambda_Q"],
                         "max_prompt_tokens": (man.get("config") or {}).get("max_prompt_tokens"),
                         "caps": pick["caps"]},
        "lambda_Q0_rule": "D-73 item 2: lambda_Q0 = lambda_Q (no separate Q0 fit)",
        "lambda_Q0_oof_descriptive": q0.get("lam"),
        "spend_cohort_look_recommended": bool(spend),
        "futility (D-73.4)": {
            "passes": bool(spend), "vs_B_mean": pick["metric_vs_B"], "vs_v12_mean": v12,
            "text": ("the selected config's TUNE means against B and v1.2 are both > 0: the cohort look may be spent"
                     if spend else "Qwen cohort test: not run (futility on TUNE)")},
        "sensitivity (D-74)": d74_record,
        "note": "TUNE is a development set: these numbers select a model and are not evidence (winner's curse).",
    }
