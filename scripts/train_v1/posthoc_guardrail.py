"""POST-HOC, descriptive, not a gate: what a cross-event guardrail would have done to saved per-task records.

Rule (fixed before any number was computed, step-7 follow-up):
    if a VALID spec's inputs include any market from a different event than the target, replace the spec with
    copy-nearest. The replacement's loss is the record's own nearest loss (``kl_model := kl_nearest``), so its gain
    vs nearest is 0 by construction. Invalid records are untouched (they already score at nearest, D-35). The
    heuristic is not guarded.

Variant ``--rule partition`` (step-7 follow-up 2, fixed before computing): only a valid PARTITION spec with a
cross-event input becomes copy-nearest; every other family is untouched even if cross-event.

An event is ``markets.series`` (the field ``TaskBuilder`` copies into ``task.meta["event"]`` and that the step-7
cross-event counts used). It is listing metadata, known whenever the market is listed, and every spec input was
an open candidate at the task's as-of. ``--check-context`` re-derives the flag on VAL from the as-of
``SAME-EVENT`` marks in the prompt context and reports agreement; it never reads dev tasks.

No model, no GPU, no new scoring: only ``records.jsonl`` files already on disk plus ``markets(id, series)`` read from
pm.db in read-only mode.

    python scripts/train_v1/posthoc_guardrail.py --db pm.db --out eval/results/train-v1/posthoc_guardrail.json \
        --check-context
    python scripts/train_v1/posthoc_guardrail.py --db pm.db --rule partition \
        --out eval/results/train-v1/posthoc_guardrail_partition_only.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from typing import Mapping, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_common import check_db, sha256_file  # noqa: E402

from implied.forecaster.gates import STRATA, cluster_bootstrap, paired_arms, summarise_gate  # noqa: E402
from implied.forecaster.spec import spec_inputs  # noqa: E402
from implied.nl.planner import extract_json  # noqa: E402

TIE = 1e-9  # as step 7: |gain| <= 1e-9 nats is a tie (identical forecasts)
RULES = {"any": None, "partition": frozenset({"partition"})}  # rule name -> families the guardrail may replace
ARMS = {  # name -> records produced by the registered scorer (git-ignored)
    "sft_val": "runs/g1g2/score_val_sft/records.jsonl",
    "sft_dev_G1": "runs/g1g2/score_dev_sft_G1/records.jsonl",
    "grpo_dev_G2": "runs/g1g2/score_dev_grpo_G2/records.jsonl",
}
_THINK = re.compile(r"<think>.*?</think>", re.S)  # as policies.parse_completion


# ------------------------------------------------------------------ pure functions
def target_id(task_id: str) -> str:
    """``mode:<market id>:YYYY-MM-DD:h<h>`` -> market id (ids may contain ':')."""
    parts = task_id.split(":")
    if len(parts) < 4:
        raise ValueError(f"unexpected task id {task_id!r}")
    return ":".join(parts[1:-2])


def spec_from_text(text: str) -> dict:
    return extract_json(_THINK.sub("", text or ""))


def cross_event_inputs(spec: dict, target_event: str, event_of: Mapping[str, str]) -> list[str]:
    """Inputs of ``spec`` whose event differs from ``target_event``. An unknown input id is an error, not 'same'."""
    out = []
    for m in sorted(spec_inputs(spec)):
        if m not in event_of:
            raise KeyError(f"input {m!r} has no event metadata")
        if event_of[m] != target_event:
            out.append(m)
    return out


def guard_record(rec: dict, event_of: Mapping[str, str], families: frozenset | None = None) -> dict:
    """The record as the guarded arm would have scored it. Pure: returns a new dict, ``rec`` is not modified.

    ``families`` limits the rule to those spec families (None = every family). ``guard_cross`` is filled for every
    valid spec either way. Adds ``guard_inputs`` (input ids), ``guard_cross`` (cross-event input ids), ``guard_fired`` (rule applies) and
    ``guard_changed`` (fired and the spec was not already copy-nearest). Fired records take the nearest prediction
    and loss and become family ``copy`` with ``copy_nearest`` true.
    """
    out = dict(rec)
    out.update(guard_inputs=[], guard_cross=[], guard_fired=False, guard_changed=False)
    if not rec["valid"]:
        return out
    tgt = target_id(rec["task_id"])
    target_event = event_of.get(tgt)
    if target_event is None or target_event != rec["event"]:
        raise ValueError(f"{rec['task_id']}: target event {target_event!r} != record event {rec['event']!r}")
    spec = spec_from_text(rec["text"])
    if spec.get("family") != rec["family"]:
        raise ValueError(f"{rec['task_id']}: re-parsed family {spec.get('family')!r} != recorded {rec['family']!r}")
    cross = cross_event_inputs(spec, target_event, event_of)
    out.update(guard_inputs=sorted(spec_inputs(spec)), guard_cross=cross)
    if cross and (families is None or rec["family"] in families):
        out.update(guard_fired=True, guard_changed=not rec["copy_nearest"], family="copy", copy_nearest=True,
                   p_model=rec["p_nearest"], kl_model=rec["kl_nearest"])
    return out


def apply_guardrail(records: Sequence[dict], event_of: Mapping[str, str],
                    families: frozenset | None = None) -> list[dict]:
    return [guard_record(r, event_of, families) for r in records]


def cross_event_non_partition(records: Sequence[dict], guarded: Sequence[dict]) -> dict:
    """Valid, cross-event, non-partition specs of the UNGUARDED arm: gain vs heuristic and vs nearest (CI), by
    subset. ``guarded`` supplies ``guard_cross`` (filled under any rule)."""
    rows = [(r, g) for r, g in zip(records, guarded, strict=True)
            if r["valid"] and r["family"] != "partition" and g["guard_cross"]]

    def stats(rs: list) -> dict:
        ev = [r["event"] for r, _ in rs]
        return {"n": len(rs), "events": len(set(ev)),
                "vs_heuristic": cluster_bootstrap([r["kl_heuristic"] - r["kl_model"] for r, _ in rs], ev),
                "vs_nearest": cluster_bootstrap([r["kl_nearest"] - r["kl_model"] for r, _ in rs], ev),
                **{k: v for k, v in beats_ties_loses([r for r, _ in rs]).items() if k != "n"}}

    out = {"all": stats(rows), "not_copy_nearest": stats([x for x in rows if not x[0]["copy_nearest"]])}
    for fam in sorted({r["family"] for r, _ in rows}):
        out[f"family:{fam}"] = stats([x for x in rows if x[0]["family"] == fam and not x[0]["copy_nearest"]])
    for s in STRATA:
        sub = [x for x in rows if x[0]["stratum"] == s and not x[0]["copy_nearest"]]
        if sub:
            out[f"stratum:{s}"] = stats(sub)
    return out


def beats_ties_loses(records: Sequence[dict], tie: float = TIE) -> dict:
    g = np.array([r["kl_heuristic"] - r["kl_model"] for r in records])
    if len(g) == 0:
        return {"n": 0}
    return {"n": int(len(g)), "beats": float(np.mean(g > tie)), "ties": float(np.mean(np.abs(g) <= tie)),
            "loses": float(np.mean(g < -tie)), "median_gain": float(np.median(g))}


def groups(records: Sequence[dict]) -> dict:
    by: dict = defaultdict(list)
    for r in records:
        by["overall"].append(r)
        by[f"stratum:{r['stratum']}"].append(r)
        by[f"cohort:{r['cohort']}"].append(r)
    order = ["overall", *[f"stratum:{s}" for s in STRATA], "cohort:new", "cohort:continuing"]
    return {k: by[k] for k in order if k in by}


def partition_counts(guarded: Sequence[dict]) -> dict:
    """Valid partitions of the UNGUARDED arm, split into within-event and cross-event (needs guard fields)."""
    parts = [r for r in guarded if r["valid"] and _orig_family(r) == "partition"]
    cross = sum(bool(r["guard_cross"]) for r in parts)
    n = len(guarded)
    return {"n": n, "partitions": len(parts), "cross_event": cross, "within_event": len(parts) - cross,
            "partition_rate": len(parts) / n if n else None, "cross_event_partition_rate": cross / n if n else None,
            "cross_event_share_of_partitions": cross / len(parts) if parts else None}


def _orig_family(r: dict) -> str:
    return r.get("orig_family") or r["family"]


def analyse(records: Sequence[dict], event_of: Mapping[str, str], families: frozenset | None = None) -> dict:
    guarded = apply_guardrail(records, event_of, families)
    for g, r in zip(guarded, records, strict=True):
        g["orig_family"] = r["family"]
    summ = summarise_gate(guarded)
    raw = summarise_gate(records)
    effect = paired_arms(records, guarded)  # kl_unguarded - kl_guarded: positive = guardrail helps
    out = {}
    for key, rs in groups(guarded).items():
        orig = [r for r in records if key == "overall" or key == f"stratum:{r['stratum']}"
                or key == f"cohort:{r['cohort']}"]
        n = len(rs)
        out[key] = {
            "n": n, "events": summ[key]["events"],
            "fired": sum(r["guard_fired"] for r in rs) / n, "changed": sum(r["guard_changed"] for r in rs) / n,
            "changed_by_family": dict(Counter(r["orig_family"] for r in rs if r["guard_changed"]).most_common()),
            "guarded": {"vs_heuristic": summ[key]["vs_heuristic"], "vs_nearest": summ[key]["vs_nearest"],
                        "mean_kl": summ[key]["mean_kl"], **beats_ties_loses(rs)},
            "unguarded": {"vs_heuristic": raw[key]["vs_heuristic"], "vs_nearest": raw[key]["vs_nearest"],
                          **beats_ties_loses(orig)},
            "guard_effect": effect[key], "partitions": partition_counts(rs),
            "share_copy_nearest_guarded": sum(r["copy_nearest"] for r in rs) / n,
        }
    return {"groups": out, "cross_event_non_partition": cross_event_non_partition(records, guarded),
            "_guarded": guarded}


# ------------------------------------------------------------------ IO
def load_event_map(db: str) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return {mid: series for mid, series in con.execute("SELECT id, series FROM markets")}
    finally:
        con.close()


def load_records(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def context_check(db: str, guarded: Sequence[dict]) -> dict:
    """VAL only: series-based cross-event flag vs the as-of SAME-EVENT marks of the prompt context."""
    from implied.data import MarketStore
    from implied.forecaster import World, build_context, load_tasks
    from implied.forecaster.gates import check_tasks_in_split, guard_split
    from implied.forecaster.policies import parse_completion
    from implied.forecaster.splits import TRAIN_V1_TASKS_DIR

    guard_split("val")
    tasks = {t.task_id: t for t in load_tasks(os.path.join(TRAIN_V1_TASKS_DIR, "val_masked.jsonl"))}
    check_tasks_in_split(tasks.values(), "val")
    w = World(MarketStore(db, readonly=True))
    agree = disagree = inputs_mismatch = 0
    examples = []
    for r in guarded:
        if not r["valid"]:
            continue
        ctx = build_context(w, tasks[r["task_id"]], k=20)  # registered k (G1/G2 reports)
        prop = parse_completion(r["text"], ctx)
        if prop.spec is None or sorted(spec_inputs(prop.spec)) != r["guard_inputs"]:
            inputs_mismatch += 1
            continue
        same = {c.market_id for c in ctx.candidates if c.same_event}
        flag = bool(set(r["guard_inputs"]) - same)
        if flag == bool(r["guard_cross"]):
            agree += 1
        else:
            disagree += 1
            if len(examples) < 5:
                examples.append(r["task_id"])
    return {"valid_records": agree + disagree + inputs_mismatch, "agree": agree, "disagree": disagree,
            "inputs_mismatch": inputs_mismatch, "disagree_examples": examples}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule", choices=sorted(RULES), default="any",
                    help="any: every family (first post-hoc); partition: only partition specs (variant)")
    ap.add_argument("--check-context", action="store_true", help="VAL: compare with the context SAME-EVENT marks")
    args = ap.parse_args()
    db_sha = check_db(args.db)
    event_of = load_event_map(args.db)
    result = {"note": "POST-HOC, descriptive, not a gate; dev is a design set (D-37)", "db_sha256": db_sha,
              "rule": ("valid spec" if args.rule == "any" else "valid PARTITION spec")
              + " with any input whose markets.series != target's -> copy-nearest (kl := kl_nearest)",
              "rule_name": args.rule,
              "bootstrap": {"draws": 2000, "seed": 0, "cluster": "event"}, "tie": TIE, "arms": {}}
    guarded_by_arm = {}
    for name, path in ARMS.items():
        recs = load_records(path)
        a = analyse(recs, event_of, RULES[args.rule])
        guarded_by_arm[name] = a.pop("_guarded")
        result["arms"][name] = {"records": path, "records_sha256": sha256_file(path), **a}
    sft, grpo = guarded_by_arm["sft_dev_G1"], guarded_by_arm["grpo_dev_G2"]
    result["dev_guarded_grpo_minus_guarded_sft"] = paired_arms(sft, grpo)
    if args.check_context:
        result["val_context_check"] = context_check(args.db, guarded_by_arm["sft_val"])
    check_db(args.db, db_sha)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    for name, a in result["arms"].items():
        o = a["groups"]["overall"]
        print(name, f"changed {o['changed']:.3f}", "guarded vs heur", round(o["guarded"]["vs_heuristic"]["mean"], 4),
              [round(o["guarded"]["vs_heuristic"][k], 4) for k in ("lo", "hi")])


if __name__ == "__main__":
    main()
