"""PART 3, POST-HOC, DESCRIPTIVE, not a gate: what kind of mistake loses to the heuristic on within-event tasks?

Within-event = strata ``ladder`` and ``siblings``. Per task, the model's validated spec (re-parsed by
``parse_completion`` against the rebuilt context, exactly what the scorer executed) is compared with the heuristic's
spec (rebuilt by ``HeuristicPolicy``; both reproduced against the records in build_task_table.py):

    x  invalid      the model spec failed to parse/validate/execute (scored at nearest, D-35)
    a  family       different family
    b  inputs       same family, different input market SET
    c  options      same family and inputs, a non-numeric option differs (direction, dimension, extrapolation,
                    complete, complement, formula/atoms, a key present in only one spec, ...)
    d  numeric      only numeric parameters / weights differ (residual_share, weights, intercept, shrink, p, ...)
    e  identical    identical (after canonicalising input order, which no family's executor depends on)

d_i = kl_heuristic - kl_model (positive = model better). Per bucket: n, sum and mean d (event-clustered CI), gains and
losses separately, net; also split by stratum and by whether any model input is from another event (series).
Arms with records: SFT val, SFT dev, GRPO dev (no GRPO val records exist). The 5 worst tasks
per bucket, with both spec texts and market titles, go to runs/posthoc/failure_worst.md (git-ignored).

    python scripts/posthoc/failure_buckets.py         -> eval/posthoc/failure_buckets.json
"""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict

import numpy as np
from posthoc_common import (MISSING, REPO, TASK_TABLE, TIE, arm_records, boot, check_pm_db, db_path, ensure_dir,
                    load_event_map, out_json, read_jsonl)

WITHIN = ("ladder", "siblings")
BUCKETS = {"x": "invalid", "a": "different family", "b": "same family, different input set",
           "c": "same family + inputs, different options", "d": "only numeric parameters / weights differ",
           "e": "identical"}
ARMS = (("sft", "val"), ("sft", "dev"), ("grpo", "dev"))


def canonical(spec: dict) -> dict:
    """Spec without its input ids (compared separately as a set); linear weights keyed by input; shrink defaulted."""
    s = dict(spec)
    s.setdefault("shrink", 0.0)
    fam = s["family"]
    if fam == "copy":
        s.pop("input", None)
    elif fam == "linear":
        s["weights"] = dict(sorted(zip(s.pop("inputs"), s["weights"])))
    elif fam in ("ladder", "partition", "ridge"):
        s.pop("inputs", None)
    elif fam == "logic":
        s["atoms"] = dict(sorted(s["atoms"].items()))
    elif fam == "ensemble":
        s["components"] = [canonical(c) for c in s["components"]]
    elif fam == "blend":
        s["anchor"] = canonical(s["anchor"])
    return s


def flatten(x, path=()) -> dict:
    if isinstance(x, dict):
        out = {path + ("{}",): "dict"}
        for k, v in x.items():
            out.update(flatten(v, path + (str(k),)))
        return out
    if isinstance(x, list):
        out = {path + ("[]",): len(x)}
        for i, v in enumerate(x):
            out.update(flatten(v, path + (str(i),)))
        return out
    return {path: x}


def is_numeric(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def bucket(model_spec: dict | None, valid: bool, model_inputs: list, h_spec: dict, h_inputs: list) -> str:
    if not valid or model_spec is None:
        return "x"
    if model_spec["family"] != h_spec["family"]:
        return "a"
    if set(model_inputs) != set(h_inputs):
        return "b"
    fm, fh = flatten(canonical(model_spec)), flatten(canonical(h_spec))
    if set(fm) != set(fh):
        return "c"
    diff = [k for k in fm if fm[k] != fh[k]]
    if not diff:
        return "e"
    if all(is_numeric(fm[k]) and is_numeric(fh[k]) and not k[-1] in ("[]",) for k in diff):
        return "d"
    return "c"


def stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    d = np.array([r["d"] for r in rows])
    pos, neg = d[d > TIE], d[d < -TIE]
    return {"n": len(rows), "events": len({r["event"] for r in rows}),
            "net_sum_d": float(d.sum()), "mean_d": boot(d, [r["event"] for r in rows]),
            "gains": {"n": int(len(pos)), "sum": float(pos.sum()), "mean": float(pos.mean()) if len(pos) else None},
            "losses": {"n": int(len(neg)), "sum": float(neg.sum()), "mean": float(neg.mean()) if len(neg) else None},
            "ties": int(len(d) - len(pos) - len(neg))}


def main() -> None:
    before = check_pm_db()
    con = sqlite3.connect(f"file:{db_path()}?mode=ro", uri=True)
    title = dict(con.execute("SELECT id, title FROM markets"))
    con.close()
    event_of = load_event_map(db_path())
    result = {"label": "POST-HOC, DESCRIPTIVE, not a gate; val and dev are design sets (D-37)",
              "buckets": BUCKETS, "within_event_strata": WITHIN,
              "bootstrap": {"draws": 2000, "seed": 0, "cluster": "event"},
              "missing": {f"{a}/{s}": why for (a, s), why in MISSING.items()}, "arms": {}}
    worst_md = ["# Worst within-event tasks per failure bucket (POST-HOC, descriptive; git-ignored)\n"]
    for model, split in ARMS:
        recs = [r for r in arm_records(model, split) if r["stratum"] in WITHIN]
        table = {r["task_id"]: r for r in read_jsonl(TASK_TABLE.format(split=split))}
        rows = []
        for r in recs:
            t = table[r["task_id"]]
            m = t["models"][model]
            b = bucket(m["spec"], r["valid"], m["inputs"], t["heuristic_spec"], t["heuristic_inputs"])
            if b == "e" and not r["same_as_heuristic"] and m["spec"] != t["heuristic_spec"]:
                b_note = "order-only"
            else:
                b_note = ""
            cross = any(event_of[i] != r["event"] for i in m["inputs"]) if m["spec"] else False
            rows.append({**r, "bucket": b, "note": b_note, "cross_event": cross, "model_spec": m["spec"], "heuristic_spec": t["heuristic_spec"],
                         "pair": f"{r['family'] if r['valid'] else 'invalid'} <- {r['heuristic_family']}"})
        arm_out = {"n": len(rows), "overall": stats(rows), "buckets": {}}
        for b in BUCKETS:
            br = [x for x in rows if x["bucket"] == b]
            arm_out["buckets"][b] = {**stats(br),
                                     "by_stratum": {s: stats([x for x in br if x["stratum"] == s]) for s in WITHIN},
                                     "by_stratum_and_input_events": {
                                         f"{s}|{'cross' if c else 'within'}": {
                                             "n": len(sub), "sum_d": float(sum(x["d"] for x in sub))}
                                         for s in WITHIN for c in (False, True)
                                         if (sub := [x for x in br if x["stratum"] == s and x["cross_event"] == c])}}
            if b == "a":
                pairs = defaultdict(list)
                for x in br:
                    pairs[x["pair"]].append(x["d"])
                arm_out["buckets"][b]["family_pairs_model_from_heuristic"] = {
                    k: {"n": len(v), "sum_d": float(sum(v))} for k, v in sorted(pairs.items(), key=lambda kv: sum(kv[1]))}
            if b == "b":
                rel = defaultdict(list)
                for x in br:
                    mi, hi = set(table[x["task_id"]]["models"][model]["inputs"]), set(table[x["task_id"]]["heuristic_inputs"])
                    k = ("subset of heuristic" if mi < hi else "superset of heuristic" if mi > hi
                         else "partial overlap" if mi & hi else "disjoint")
                    rel[f"{x['stratum']}: {k}"].append(x["d"])
                arm_out["buckets"][b]["input_set_relation"] = {
                    k: {"n": len(v), "sum_d": float(sum(v)), "losses": int(sum(y < -TIE for y in v)),
                        "gains": int(sum(y > TIE for y in v))} for k, v in sorted(rel.items())}
            if b == "e":
                arm_out["buckets"][b]["order_only"] = sum(x["note"] == "order-only" for x in br)
            worst = sorted(br, key=lambda x: x["d"])[:5]
            worst_md.append(f"\n## {model} {split} — ({b}) {BUCKETS[b]}: n {len(br)}\n")
            for x in worst:
                tid = x["task_id"]
                tgt = ":".join(tid.split(":")[1:-2])
                worst_md.append(f"- `{tid}` ({x['stratum']}) d = {x['d']:+.3f} (kl model {x['kl_model']:.3f}, "
                                f"heuristic {x['kl_heuristic']:.3f}); p model {x['p_model']:.3f}, heuristic "
                                f"{x['p_heuristic']:.3f}\n  - target: {title.get(tgt, '?')}\n"
                                f"  - model: `{x['text'][:600] if x['bucket'] == 'x' else x['model_spec']}`\n"
                                f"  - heuristic: `{x['heuristic_spec']}`\n")
                arm_out["buckets"][b].setdefault("worst5", []).append(
                    {"task_id": tid, "stratum": x["stratum"], "d": x["d"], "pair": x["pair"]})
        result["arms"][f"{model}/{split}"] = arm_out
    result["pm_db_sha256"] = {"before": before, "after": check_pm_db()}
    out_json("eval/posthoc/failure_buckets.json", result)
    ensure_dir("runs/posthoc")
    (REPO / "runs/posthoc/failure_worst.md").write_text("".join(worst_md), encoding="utf-8")
    for k, a in result["arms"].items():
        print(f"== {k}  n {a['n']}  net {a['overall']['net_sum_d']:+.2f}  mean {a['overall']['mean_d']['mean']:+.4f}")
        for b, s in a["buckets"].items():
            if s["n"]:
                print(f"  ({b}) n {s['n']:4d}  net {s['net_sum_d']:+8.3f}  mean {s['mean_d']['mean']:+.4f} "
                      f"[{s['mean_d']['lo']:+.4f},{s['mean_d']['hi']:+.4f}]  gains {s['gains']['n']} {s['gains']['sum']:+.3f}  "
                      f"losses {s['losses']['n']} {s['losses']['sum']:+.3f}  ties {s['ties']}  "
                      f"lad/sib n {s['by_stratum']['ladder']['n']}/{s['by_stratum']['siblings']['n']}")
            else:
                print(f"  ({b}) n 0")
        print("  family pairs (a):", a["buckets"]["a"].get("family_pairs_model_from_heuristic"))
        for k, v in a["buckets"]["b"].get("input_set_relation", {}).items():
            print(f"    (b) {k:40s} n {v['n']:3d} sum {v['sum_d']:+.3f} gains {v['gains']} losses {v['losses']}")
        print("  by stratum:", {b: {st: round(s['by_stratum'][st].get('net_sum_d', 0), 2) for st in WITHIN}
                                for b, s in a["buckets"].items() if s["n"]})
        print("  stratum|input events:", {b: s.get("by_stratum_and_input_events") for b, s in a["buckets"].items()
                                           if b in "abc"})
        print("  order-only in (e):", a["buckets"]["e"].get("order_only"))


if __name__ == "__main__":
    main()
