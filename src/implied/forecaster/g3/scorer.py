"""The G3 scorer (§2, §3, §6, §7, §8.3): four arms, H1 with its 95% lower bound, strata, slices and everything in §6.2.

Order of work, which the guards enforce (tests/test_g3_scorer.py checks it):

1. guards (``guards.check_repo_state``, snapshot / task-file / truth-file hashes against the manifest AND the committed
   TEST_LOG records, ``decide_look``): any failure stops the run before a snapshot row is read;
2. predictions for ALL tasks (contexts through ``forecaster.world.View``; no truth is loaded: the task file carries none),
   written to ``predictions.jsonl`` and hashed;
3. the TEST_LOG "scoring started" row (with the predictions hash), appended before any truth is parsed;
4. truth is parsed from its own file (hash checked against the manifest);
5. the "statistics started" marker (file + log row);
6. statistics, results file (exclusive create), "scoring completed" row.

Arms (§3): candidate v1.2 (``HeuristicPolicy("v1.2")``), baseline v1.1 (``HeuristicPolicy()``), nearest (``reward.baseline``)
and the stratum base-rate constant b_s. If the v1.1 spec fails to execute, both heuristic arms fall back to nearest for
that task, identically; the count is reported.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ...data import MarketStore
from ...data.models import to_ts
from ..executor import Executor
from ..gates import BOOT_SEED, N_BOOT, cluster_bootstrap
from ..policies import HeuristicPolicy
from ..reward import baseline, kl
from ..shrinkage import SHRINK_CONFIGS, spec_kind
from ..spec import spec_inputs
from ..splits import is_sports
from ..tasks import build_context, load_tasks
from ..world import LeakError, World
from . import guards as G
from .builder import MANIFEST_FILE, TASKS_FILE, TRUTH_FILE
from .common import CONTEXT_K, NEW_EVENT_FROM, STRATA, event_key, sha256_file, slice_flags

RELIABILITY_BINS = (0, .02, .05, .1, .2, .35, .5, .65, .8, .9, .95, .98, 1.0001)  # eval/shrinkage/train_cv.json
TRAIN_REF = {"sd_d": 0.332, "rho_boot": 0.071}  # §4.1 train OOF dispersion, for the projection
Z_ALPHA_2, Z_POWER = 1.959964, 0.841621  # as g3_power.mde: 2.8016
BOOT_FACTOR = 1.13
ARMS = ("v1.2", "v1.1", "nearest", "base_rate")
KINDS = ("ladder", "partition", "copy_within", "copy_cross", "prior", "other")
EPS = 1e-4


# ------------------------------------------------------------------ predictions (no truth anywhere in this stage)
def load_public_tasks(path: str) -> list:
    tasks = load_tasks(path)
    if any(t.truth is not None for t in tasks):
        raise G.GuardError("the G3 task file must not carry truth (it is in its own file)")
    return tasks


def first_listing(world: World) -> dict:
    """Event -> first price time over the snapshot (the §6.2 new / continuing split)."""
    first: dict = {}
    for m in world.index.markets:
        ts = world.cache.first_ts(m.id)
        if ts is not None:
            first[event_key(m)] = min(first.get(event_key(m), ts), ts)
    return first


def predict_all(world: World, tasks, log: Callable = lambda *_: None) -> list:
    """Both heuristic arms, nearest and the base-rate constant for every task, plus what the stats need that does not
    involve truth (spec kind, sports inputs, cohort, slice flags). Reads prices only through the task's View."""
    ex, h11, h12 = Executor(world), HeuristicPolicy(), HeuristicPolicy("v1.2")
    cfg = SHRINK_CONFIGS["v1.2"]
    base = dict(cfg.base_rates)
    sports_ids = {m.id for m in world.index.markets if is_sports(m)}
    first = first_listing(world)
    start = to_ts(NEW_EVENT_FROM)
    out = []
    for i, t in enumerate(tasks):
        ctx = build_context(world, t, k=CONTEXT_K)
        p_near = float(baseline(world, t, ctx)[1])
        spec11 = h11.propose(ctx, 1)[0].spec
        try:
            q11, fb = float(ex.predict(spec11, t)), False
        except LeakError:
            raise
        except Exception:  # noqa: BLE001 - registered: a failing v1.1 spec falls back to nearest, both arms identically
            q11, fb = p_near, True
        spec12 = h12.propose(ctx, 1)[0].spec  # wrapped and re-validated in the spec language
        fb12_only = False
        if fb:
            q12 = p_near
        else:
            try:
                q12 = float(ex.predict(spec12, t))
            except LeakError:
                raise
            except Exception:  # noqa: BLE001 - never expected; counted and disclosed
                q12, fb12_only = p_near, True
        m = world.markets[t.target_id]
        event = t.meta.get("event") or t.target_id
        out.append({
            "task_id": t.task_id, "event": event, "stratum": t.stratum,
            "as_of": t.as_of, "cohort": "new" if first.get(event_key(m), 0) >= start else "continuing",
            "kind": spec_kind(spec11, ctx), "family_v11": spec11["family"], "family_v12": spec12["family"],
            "q_v11": q11, "q_v12": q12, "p_nearest": p_near, "p_base": float(base[t.stratum]),
            "fallback": fb, "fallback_v12_only": fb12_only, "flags": slice_flags(m),
            "sports_candidate_in_context": any(c.market_id in sports_ids for c in ctx.candidates),
            "sports_input_v11": bool(spec_inputs(spec11) & sports_ids),
            "sports_input_v12": bool(spec_inputs(spec12) & sports_ids)})
        if (i + 1) % 500 == 0:
            log(f"predicted {i + 1}/{len(tasks)}")
    return out


def write_predictions(path: Path, records: list) -> str:
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return sha256_file(path)


def sports_input_stats(records: list) -> dict:
    n = len(records)
    return {"tasks": n,
            "share_contexts_with_sports_candidate": sum(r["sports_candidate_in_context"] for r in records) / n if n else None,
            "tasks_v11_spec_uses_sports_input": sum(r["sports_input_v11"] for r in records),
            "tasks_v12_spec_uses_sports_input": sum(r["sports_input_v12"] for r in records)}


# ------------------------------------------------------------------ statistics (every number compares a prediction with truth)
def klv(y, p) -> np.ndarray:
    return np.array([kl(a, b) for a, b in zip(y, p)])


def boot(x, mask, ev) -> dict:
    return cluster_bootstrap(list(map(float, x[mask])), list(ev[mask]), N_BOOT, BOOT_SEED)


def _m_eff(ev) -> Optional[float]:
    sizes = np.array(list(_counts(ev).values()), float)
    return float((sizes ** 2).sum() / sizes.sum()) if len(sizes) else None


def _counts(ev) -> dict:
    c: dict = defaultdict(int)
    for e in ev:
        c[e] += 1
    return c


def group_report(name: str, mask, K: dict, d, ev, n_all: int, events_all: int) -> dict:
    n = int(mask.sum())
    events = len(set(ev[mask]))
    out = {"group": name, "n": n, "events": events, "share_tasks": n / n_all if n_all else None,
           "share_events": events / events_all if events_all else None}
    if n == 0:
        out["delta"] = None  # "An empty slice is reported as n = 0"
        out["mean_kl"] = None
        return out
    out["delta"] = boot(d, mask, ev)
    out["mean_kl"] = {a: float(K[a][mask].mean()) for a in ARMS}
    return out


def decile_edges(path: Optional[str] = None) -> list:
    p = Path(path) if path else Path(__file__).resolve().parents[4] / "eval/shrinkage/train_cv.json"
    return list(json.loads(p.read_text(encoding="utf-8"))["abs_logit_q_decile_edges_train"])


def reliability(y, p, bins=RELIABILITY_BINS) -> list:
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            out.append({"bin": [lo, min(hi, 1.0)], "n": int(m.sum()), "mean_pred": float(p[m].mean()),
                        "mean_truth": float(y[m].mean()), "mean_kl": float(klv(y[m], p[m]).mean())})
    return out


def projection(sd_d: float, sizes, rho: float) -> dict:
    """§4.1 analytic half-width and 1.13 x MDE for the achieved event sizes (power doc's method)."""
    sizes = np.asarray(sizes, float)
    n = sizes.sum()
    m_eff = (sizes ** 2).sum() / n
    hw = 1.96 * sd_d / math.sqrt(n) * math.sqrt(max(0.0, 1 + (m_eff - 1) * rho))
    mde = (Z_ALPHA_2 + Z_POWER) * hw / 1.96
    return {"halfwidth": float(hw), "mde": float(mde), "mde_x1.13": float(BOOT_FACTOR * mde)}


def compute_statistics(records: list, truth: dict, *, edges: Optional[list] = None, n_boot_check: bool = True) -> dict:
    """Everything in §2, §6 and §6.2 from the prediction records and the truth. The first number computed here that
    compares a prediction with a truth is a statistic in the sense of §8.3: the caller writes the marker first."""
    y = np.array([truth[r["task_id"]] for r in records], float)
    ev = np.array([r["event"] for r in records], dtype=object)
    st = np.array([r["stratum"] for r in records])
    p = {"v1.2": np.array([r["q_v12"] for r in records]), "v1.1": np.array([r["q_v11"] for r in records]),
         "nearest": np.array([r["p_nearest"] for r in records]), "base_rate": np.array([r["p_base"] for r in records])}
    K = {a: klv(y, p[a]) for a in ARMS}
    d = K["v1.1"] - K["v1.2"]  # per-task statistic d_i: positive = v1.2 is better
    n, events = len(records), len(set(ev))
    allm = np.ones(n, bool)
    g = lambda name, mask: group_report(name, mask, K, d, ev, n, events)  # noqa: E731
    h1 = boot(d, allm, ev)
    res: dict = {"n": n, "events": events,
                 "H1": {"statistic": "mean KL(v1.1) - mean KL(v1.2), event-clustered paired bootstrap 95% (2,000 draws, seed 0)",
                        **h1, "lower_bound_gt_0": bool(h1["lo"] is not None and h1["lo"] > 0),
                        "verdict": "H1 supported" if (h1["lo"] is not None and h1["lo"] > 0) else "H1 not supported"}}
    res["overall"] = g("overall", allm)
    res["strata"] = {s: g(s, st == s) for s in STRATA}
    res["strata"]["siblings+hidden-event"] = g("siblings+hidden-event", np.isin(st, ["siblings", "hidden-event"]))
    flags = {k: np.array([r["flags"][k] for r in records], bool) for k in ("crypto", "culture", "rest", "without_crypto")}
    res["slices"] = {k: g(k, m) for k, m in flags.items()}
    res["slices"]["overlap_crypto_and_culture_tasks"] = int((flags["crypto"] & flags["culture"]).sum())
    # §6.2: arms against each other
    pair = {"v1.2_vs_nearest": K["nearest"] - K["v1.2"], "v1.2_vs_base_rate": K["base_rate"] - K["v1.2"],
            "v1.1_vs_nearest": K["nearest"] - K["v1.1"]}
    res["pairs"] = {k: {"overall": boot(v, allm, ev), **{s: boot(v, st == s, ev) for s in STRATA}} for k, v in pair.items()}
    res["mean_kl_by_stratum"] = {s: {a: float(K[a][st == s].mean()) for a in ARMS} for s in STRATA if (st == s).any()}
    coh = np.array([r["cohort"] for r in records])
    res["cohort"] = {c: g(c, coh == c) for c in ("new", "continuing")}
    kind = np.array([r["kind"] for r in records])
    res["v11_spec_kind"] = {k: g(k, kind == k) for k in KINDS if (kind == k).any()}
    q11 = np.clip(p["v1.1"], EPS, 1 - EPS)
    a = np.abs(np.log(q11 / (1 - q11)))
    edges = edges if edges is not None else decile_edges()
    dec = np.searchsorted(edges, a, side="right")
    res["abs_logit_q_decile"] = {f"{k + 1}": {**g(f"decile {k + 1}", dec == k),
                                              "abs_logit_range": [edges[k - 1] if k else 0.0, edges[k] if k < 9 else None]}
                                 for k in range(10) if (dec == k).any()}
    res["abs_logit_q_decile_10"] = res["abs_logit_q_decile"].get("10")
    res["reliability_train_bins"] = {"v1.1": reliability(y, p["v1.1"]), "v1.2": reliability(y, p["v1.2"])}
    res["fallbacks_to_nearest"] = {"v1.1_failed": int(sum(r["fallback"] for r in records)),
                                   "v1.2_only_failed": int(sum(r["fallback_v12_only"] for r in records))}
    sizes = list(_counts(ev).values())
    per = {s: {"n": int((st == s).sum()), "events": len(set(ev[st == s])), "m_eff": _m_eff(ev[st == s])} for s in STRATA}
    sd_d = float(d.std(ddof=1)) if n > 1 else None
    hw_c = (h1["hi"] - h1["lo"]) / 2 if h1["lo"] is not None else None
    iid = cluster_bootstrap(list(map(float, d)), list(range(n)), N_BOOT, BOOT_SEED)
    hw_i = (iid["hi"] - iid["lo"]) / 2
    m_eff = _m_eff(ev)
    rho = max(0.0, ((hw_c / hw_i) ** 2 - 1) / (m_eff - 1)) if hw_i and m_eff and m_eff > 1 else 0.0
    ao = [r["as_of"] for r in records]
    res["achieved"] = {"n": n, "events": events, "m_eff": m_eff, "per_stratum": per,
                       "as_of_range": [min(ao), max(ao)],
                       "observed": {"sd_d": sd_d, "rho_boot": rho, "halfwidth_clustered": hw_c, "halfwidth_iid": hw_i},
                       "projection_train": {"sd_d": TRAIN_REF["sd_d"], "rho_boot": TRAIN_REF["rho_boot"],
                                            **projection(TRAIN_REF["sd_d"], sizes, TRAIN_REF["rho_boot"])}}
    res["sports"] = sports_input_stats(records)
    return res


# ------------------------------------------------------------------ the guarded run
class Scored(dict):
    """Result of a completed run."""


def _hash_checks(manifest: dict, tasks_dir: Path, snapshot: Path, cfg: G.GuardConfig, pm_db: Optional[Path]):
    rec_snap = G.recorded_snapshot_sha(cfg)
    rec_task = G.recorded_task_hashes(cfg)
    checks = [("snapshot hash is recorded in the committed TEST_LOG", bool(rec_snap), "")]
    checks += G.check_file_hash("snapshot", snapshot, rec_snap)
    checks += G.check_file_hash("snapshot vs manifest", snapshot, manifest["snapshot"]["sha256"])
    checks += [("task and truth hashes are recorded in the committed TEST_LOG", bool(rec_task), "")]
    checks += G.check_file_hash("G3 task file", tasks_dir / TASKS_FILE, (rec_task or {}).get("tasks"))
    checks += G.check_file_hash("G3 task file vs manifest", tasks_dir / TASKS_FILE, manifest["files"][TASKS_FILE]["sha256"])
    checks += G.check_file_hash("G3 truth file", tasks_dir / TRUTH_FILE, (rec_task or {}).get("truth"))
    checks += G.check_file_hash("G3 truth file vs manifest", tasks_dir / TRUTH_FILE, manifest["files"][TRUTH_FILE]["sha256"])
    checks += [("manifest says the run is on (§4.2: N >= 800 and E >= 100)", bool(manifest.get("run")), manifest.get("reason", ""))]
    if pm_db is not None:
        checks += G.check_file_hash("pm.db", pm_db, cfg.pm_db_sha256)
    return checks


def load_truth(path: Path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["task_id"]] = float(r["truth"])
    return out


def score_run(cfg: G.GuardConfig, snapshot: str, tasks_dir: str, out_root: str, *, pm_db: Optional[str] = None,
              log: Callable = print) -> Scored:
    """The one look. Refuses unless every §7 guard holds; see the module docstring for the order of work."""
    snapshot_p, tasks_p, out_p = Path(snapshot), Path(tasks_dir), Path(out_root)
    manifest = json.loads((tasks_p / MANIFEST_FILE).read_text(encoding="utf-8"))
    pm_p = Path(pm_db) if pm_db else None
    checks = G.check_repo_state(cfg) + _hash_checks(manifest, tasks_p, snapshot_p, cfg, pm_p)
    G.raise_if_failed(checks, "G3 scorer")
    snap_sha, tasks_sha = sha256_file(snapshot_p), sha256_file(tasks_p / TASKS_FILE)
    out_p.mkdir(parents=True, exist_ok=True)
    look = G.decide_look(cfg, out_p, snapshot_sha=snap_sha, tasks_sha=tasks_sha)
    k = look.attempt  # a crash before the TEST_LOG row leaves its partial directory; the next run gets a fresh one
    while (out_p / f"attempt-{k}").exists():
        k += 1
    attempt_dir = out_p / f"attempt-{k}"
    attempt_dir.mkdir()
    t0 = time.time()
    # --- predictions for all tasks: no truth has been loaded
    world = World(MarketStore(snapshot_p, readonly=True))
    tasks = load_public_tasks(str(tasks_p / TASKS_FILE))
    records = predict_all(world, tasks, log)
    world.store.conn.close()
    pred_sha = write_predictions(attempt_dir / "predictions.jsonl", records)
    stage2 = G.stage2_commit(cfg) or ""
    # --- the TEST_LOG row, before any truth is parsed
    G.append_exec_row(cfg, G.EV_STARTED, attempt=look.attempt, snapshot_sha=snap_sha, tasks_sha=tasks_sha,
                      predictions_sha=pred_sha, n=len(tasks), stage2=stage2,
                      note=("restart of attempt %d, identical code and hashes" % (look.attempt - 1)) if look.restart
                      else "predictions for all tasks written and hashed; truth not yet parsed")
    truth = load_truth(tasks_p / TRUTH_FILE)  # first read of truth
    G.write_stats_marker(cfg, out_p, attempt=look.attempt, snapshot_sha=snap_sha, tasks_sha=tasks_sha,
                         predictions_sha=pred_sha, n=len(tasks))
    stats = compute_statistics(records, truth)
    after = G.check_file_hash("snapshot (after)", snapshot_p, snap_sha) + (
        G.check_file_hash("pm.db (after)", pm_p, cfg.pm_db_sha256) if pm_p else [])
    result = {"label": "G3 December 2026, H1 only (v1.2 vs v1.1), one look", "attempt": look.attempt,
              "restart": look.restart, "snapshot_sha256": snap_sha, "tasks_sha256": tasks_sha,
              "truth_sha256": manifest["files"][TRUTH_FILE]["sha256"], "predictions_sha256": pred_sha,
              "stage2_commit": stage2, "manifest": manifest, "statistics": stats,
              "hash_checks_after": [(n, ok) for n, ok, _ in after], "seconds": round(time.time() - t0, 1)}
    G.raise_if_failed(after, "G3 scorer (after)")
    rp = out_p / "results.json"
    with open(rp, "x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    G.append_exec_row(cfg, G.EV_DONE, attempt=look.attempt, snapshot_sha=snap_sha, tasks_sha=tasks_sha,
                      predictions_sha=pred_sha, n=len(tasks), stage2=stage2,
                      note=f"{stats['H1']['verdict']}; results.json SHA-256 {sha256_file(rp)[:16]}")
    return Scored(result, results_path=str(rp))
