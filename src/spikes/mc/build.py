"""Per-task predictions of M0, M1 and every M3 / M4 hyperparameter config, plus the step-0 cold-start check.

    .venv/Scripts/python src/spikes/mc/build.py --split train          (fitting set, opened freely)
    .venv/Scripts/python src/spikes/mc/build.py --split val            (refused before the freeze; one look)
    .venv/Scripts/python src/spikes/mc/build.py --split dev --allow-dev (refused before the freeze and before val)

Writes runs/mc/preds_{split}.jsonl (git-ignored) and eval/mc/build_{split}.json. The truth y (target price at
as_of + 7 d) is copied from the task file for scoring only; no predictor reads it.

M0 = nearest market (reward.baseline on the k = 20 context); M1 = heuristic v1.1 (HeuristicPolicy + Executor on the
k = 20 context, falling back to nearest when the spec fails, as the G1/G2 scorer does). M2, M2c, M3s, M4s are
post-hoc transforms computed in fit.py / evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from mc_common import (EVAL, K_CONTEXT, RUNS, assert_frozen, check_db, claim_look, event_of, load_split,  # noqa: E402
                       open_world, out_json)
from panel import (M3_GRID, M4_GRID, build_date_panel, cfg_key, embeddings, extra_rows, fold_in, m3_predict,  # noqa: E402
                   m4_predict, norm_title, panel_factors, ridge_eig, sibling_counts, struct_features)

from implied.forecaster.exclusions import check_context, check_tasks  # noqa: E402
from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.policies import HeuristicPolicy  # noqa: E402
from implied.forecaster.reward import baseline  # noqa: E402
from implied.forecaster.tasks import build_context  # noqa: E402
from implied.forecaster.world import LeakError  # noqa: E402

WK = sorted({(c[0], c[1]) for c in M4_GRID})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "val", "dev"), required=True)
    ap.add_argument("--allow-dev", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N as-of dates only (smoke test; train only)")
    a = ap.parse_args()
    if a.split == "dev" and not a.allow_dev:
        raise SystemExit("dev needs --allow-dev (descriptive look, after val)")
    if a.split != "train":
        if a.limit:
            raise SystemExit("--limit is for train smoke tests only")
        assert_frozen()
        claim_look(a.split, "build")
    before = check_db()
    t0, c0 = time.perf_counter(), time.process_time()
    w = open_world()
    idx, emb, emb_info = embeddings(w, str(RUNS))
    tasks = load_split(a.split)
    if a.split == "train":  # the fitting set (D-54, D-56)
        check_tasks(tasks, "matrix-completion fit", w)
    by_date = defaultdict(list)
    for t in tasks:
        by_date[t.as_of].append(t)
    dates = sorted(by_date)[: a.limit] if a.limit else sorted(by_date)
    ex, heur = Executor(w), HeuristicPolicy()
    rows, step0 = [], defaultdict(lambda: defaultdict(int))
    n_reads_panel = 0
    for di, t_asof in enumerate(dates):
        group = by_date[t_asof]
        union = frozenset().union(*({t.target_id, *t.hidden} for t in group))
        panel = build_date_panel(w, t_asof, union)
        n_reads_panel += panel.P.size
        base_factors = {wk: panel_factors(panel, *wk) for wk in WK}
        for t in group:
            ctx = build_context(w, t, k=K_CONTEXT)
            if a.split == "train":
                check_context(w, ctx, "matrix-completion fit")
            p_m0 = float(baseline(w, t, ctx)[1])
            spec = heur.propose(ctx, 1)[0].spec
            fallback = False
            try:
                p_m1 = float(ex.predict(spec, t))
            except LeakError:
                raise
            except Exception:  # noqa: BLE001 - as the G1/G2 scorer: a failing heuristic spec falls back to nearest
                p_m1, fallback = p_m0, True
            x_ids, x_P = extra_rows(w, t, panel)
            ids = panel.ids + x_ids
            P = np.vstack([panel.P, x_P]) if len(x_ids) else panel.P
            # ---- step 0: cold start. The target is never a row; hidden siblings are never rows.
            if t.target_id in ids:
                raise SystemExit(f"{t.task_id}: target found among panel rows")
            if set(t.hidden) & set(ids):
                raise SystemExit(f"{t.task_id}: a hidden market is a panel row")
            ttl = norm_title(w.markets[t.target_id].title)
            same_title = sum(norm_title(w.markets[m].title) == ttl for m in ids)
            s0 = step0[t.stratum]
            s0["tasks"] += 1
            s0["target_rows"] += ids.count(t.target_id)  # 0 by the check above
            s0["target_price_cells"] += int(sum(np.isfinite(P[i]).sum() for i, m in enumerate(ids) if m == t.target_id))
            s0["tasks_with_same_title_row"] += int(same_title > 0)
            s0["rows_total"] += len(ids)
            s0["extra_rows_total"] += len(x_ids)
            s0["tasks_with_same_event_row"] += int(any(w.markets[m].series and w.markets[m].series ==
                                                       w.markets[t.target_id].series for m in ids))
            row = {"task_id": t.task_id, "event": event_of(t), "stratum": t.stratum, "as_of": t.as_of,
                   "y": float(t.truth), "p_m0": p_m0, "p_m1": p_m1, "m1_family": spec["family"],
                   "m1_fallback": fallback, "n_rows": len(ids), "n_extra": len(x_ids), "same_title_rows": same_title}
            if not ids:
                row["m3"] = {cfg_key(c): 0.5 for c in M3_GRID}
                row["m4"] = {cfg_key(c): 0.5 for c in M4_GRID}
                rows.append(row)
                continue
            E = emb[[idx[m] for m in ids]]
            e_t = emb[idx[t.target_id]]
            sims = E @ e_t
            row["m3"] = m3_predict(sims, P[:, -1])
            Fs, fs_t = struct_features(w, t.target_id, ids, sibling_counts(w, ids))
            eig = ridge_eig(np.hstack([E, Fs]))
            factors = {}
            for wk, (c, U, d, V) in base_factors.items():
                Zr = U * d
                if len(x_ids):
                    W = wk[0]
                    Zx = np.array([fold_in(x[-W:], c, V) for x in x_P])
                    Zr = np.vstack([Zr, Zx])
                factors[wk] = (c, Zr, V)
            row["m4"] = m4_predict(eig, np.concatenate([e_t, fs_t]), factors, len(ids))
            rows.append(row)
        if di % 50 == 0:
            print(f"{a.split} date {di + 1}/{len(dates)} tasks {len(rows)} rows/panel {len(panel.ids)} "
                  f"[{time.perf_counter() - t0:.0f}s]", flush=True)
    out = RUNS / (f"preds_{a.split}.jsonl" if not a.limit else f"preds_{a.split}_smoke.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    after = check_db()
    summary = {"split": a.split, "tasks": len(rows), "dates": len(dates), "events": len({r["event"] for r in rows}),
               "embedding": emb_info, "m1_fallbacks": sum(r["m1_fallback"] for r in rows),
               "m1_families": {f: sum(r["m1_family"] == f for r in rows) for f in sorted({r["m1_family"] for r in rows})},
               "panel_cells_read": int(n_reads_panel),
               "step0_cold_start": {s: dict(v) for s, v in step0.items()},
               "wall_seconds": round(time.perf_counter() - t0, 1), "cpu_seconds": round(time.process_time() - c0, 1),
               "pm_db_sha256_before": before, "pm_db_sha256_after": after}
    if not a.limit:
        out_json(EVAL / f"build_{a.split}.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
