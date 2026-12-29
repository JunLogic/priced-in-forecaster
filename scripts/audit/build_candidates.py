"""Build the per-task candidate table on TRAIN (every price read through forecaster.world.View).

    .venv/Scripts/python scripts/audit/build_candidates.py

For each of the 6,000 registered train tasks:
- context = build_context(k=20) (the registered G1/G2 context);
- v1.1 spec (HeuristicPolicy) run by the Executor (fallback to nearest on failure, as the G1/G2 scorer);
- candidate predictions (raw, before v1.2 shrink): see CANDIDATES in the report;
- context-market details for features and for the Q1 near-duplicate checks.

Writes runs/audit/cands_train.jsonl (git-ignored) and eval/audit/build_candidates.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import EVAL, RUNS, check_db, load_train, open_world, out_json  # noqa: E402

import numpy as np  # noqa: E402

from implied.data.models import to_ts  # noqa: E402
from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.policies import HeuristicPolicy, _ladder_rungs  # noqa: E402
from implied.forecaster.spec import validate_spec  # noqa: E402
from implied.forecaster.splits import is_sports  # noqa: E402
from implied.forecaster.tasks import build_context  # noqa: E402
from implied.forecaster.world import LeakError  # noqa: E402

K_CONTEXT = 20
EXTRAP = ("constant", "damped", "flat")
PART_VARIANTS = ({"complete": True}, {"complete": False, "residual_share": 0.25},
                 {"complete": False, "residual_share": 0.5}, {"complete": False, "residual_share": 0.75})


def run(ex, ctx, task, spec):
    """validate_spec + Executor through the task's own View; None if the spec cannot be built or run."""
    try:
        s = validate_spec(spec, ctx.allowed_ids, ctx.task["mode"], ctx.task["target_id"])
        return float(ex.predict(s, task))
    except LeakError:
        raise
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    before = check_db()
    t0 = time.perf_counter()
    w = open_world()
    tasks = load_train()
    ex, heur = Executor(w), HeuristicPolicy()
    preds_m = {}  # cross-check M0/M1 against the spike's committed per-task predictions
    p = Path(__file__).resolve().parents[2] / "runs" / "mc" / "preds_train.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            preds_m[r["task_id"]] = (r["p_m0"], r["p_m1"], r["m1_family"])
    RUNS.mkdir(parents=True, exist_ok=True)
    mism, n_var = 0, {"ladder": 0, "partition": 0}
    out = open(RUNS / "cands_train.jsonl", "w", encoding="utf-8", newline="\n")
    for i, t in enumerate(tasks):
        ctx = build_context(w, t, k=K_CONTEXT)
        cands = ctx.candidates
        tk = w.index.key(t.target_id)
        best = max(cands, key=lambda c: c.similarity) if cands else None
        p_m0 = float(best.price) if best else 0.5
        spec = heur.propose(ctx, 1)[0].spec
        fam = spec["family"]
        try:
            p_m1 = float(ex.predict(spec, t))
            fb = False
        except LeakError:
            raise
        except Exception:  # noqa: BLE001
            p_m1, fb = p_m0, True
        if t.task_id in preds_m and (abs(preds_m[t.task_id][0] - p_m0) > 1e-9 or abs(preds_m[t.task_id][1] - p_m1) > 1e-9):
            mism += 1
        rows = []
        for c in cands:
            ck = w.index.key(c.market_id)
            rows.append({"id": c.market_id, "p": float(c.price), "sim": float(c.similarity), "same_event": bool(c.same_event),
                         "d7": c.change_7d, "close_gap_d": (to_ts(c.close) - t.as_of) / 86400 if c.close else None,
                         "same_template": bool(ck.template == tk.template)})
        spec_cands = {}  # name -> prediction of an executable ladder / partition variant
        rungs, dim = _ladder_rungs(ctx)
        if dim:
            by_sim = sorted(rungs, key=lambda r: -next(c.similarity for c in cands if c.market_id == r))
            for sub_name, sub in (("all", rungs), ("top2", by_sim[:2]), ("top1", by_sim[:1])):
                for ex_name in EXTRAP:
                    pr = run(ex, ctx, t, {"family": "ladder", "inputs": sub, "dimension": dim, "extrapolation": ex_name})
                    if pr is not None:
                        spec_cands[f"ladder:{sub_name}:{ex_name}"] = pr
        same = [c.market_id for c in cands if c.same_event]
        if same:
            for v in PART_VARIANTS:
                pr = run(ex, ctx, t, {"family": "partition", "inputs": same, **v})
                if pr is not None:
                    spec_cands[f"partition:{'complete' if v['complete'] else 'rs' + str(v['residual_share'])}"] = pr
        n_var["ladder"] += sum(k.startswith("ladder") for k in spec_cands)
        n_var["partition"] += sum(k.startswith("partition") for k in spec_cands)
        m = w.markets[t.target_id]
        rec = {"task_id": t.task_id, "target_id": t.target_id, "event": t.meta.get("event") or t.target_id,
               "category": t.meta.get("category"), "stratum": t.stratum, "as_of": t.as_of, "y": float(t.truth),
               "sports_target": bool(is_sports(m)), "p_m0": p_m0, "p_m1": p_m1, "m1_family": fam, "m1_fallback": fb,
               "target_close_gap_d": (m.close_time - t.as_of) / 86400 if m.close_time else None,
               "target_has_numbers": bool(tk.numbers), "target_has_date": tk.date is not None,
               "ladder_dim": dim, "n_rungs": len(rungs), "ctx": rows, "spec_cands": spec_cands}
        out.write(json.dumps(rec) + "\n")
        if i % 1000 == 0:
            print(f"{i}/{len(tasks)} [{time.perf_counter() - t0:.0f}s]", flush=True)
    out.close()
    after = check_db()
    summ = {"tasks": len(tasks), "m0_m1_mismatches_vs_spike_preds": mism, "spike_preds_found": len(preds_m),
            "variant_counts": n_var, "wall_seconds": round(time.perf_counter() - t0, 1),
            "pm_db_sha256_before": before, "pm_db_sha256_after": after}
    out_json(EVAL / "build_candidates.json", summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
