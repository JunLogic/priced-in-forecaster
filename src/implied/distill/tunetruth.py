"""TUNE truth and the TUNE report (Prompt 31; review_qwen items 1, 2, 5 and 9; rereview_tune MUST 1-3 and Manko's
PR 2 findings 1-5 in Prompt 52).

Prompt 52 (freeze format 2): the freeze also holds the hashes of --data, --tune-data and --contexts-tune and the D-74
set (``d74.pinned_excluded``: the frozen rule, pinned hashes, shown clues); ``read_tune_truth`` verifies the freeze
against the predictions, OOF files and those inputs BEFORE it opens kalshi.db; the truth record holds kalshi.db's hash
before and after the read; ``tune_report`` re-checks all five inputs (predictions, OOF, truth, contexts, dataset) and
copies their hashes into the report; a TUNE row without ``v12_p`` is refused, never dropped. Every truth read and
evaluate run goes to ``LOOKS_LOG`` (``eval/qwen_train1/tune_looks.log``), committed after each look.

Order, enforced by :func:`freeze_inputs` and :func:`tune_report`:
  1. ``freeze_inputs``: before any truth is read, hash the TUNE predictions and the out-of-fold files, check that the
     OOF files come from K = 3 event-fold models of the same config and data (fold_seed 0) and that each covers exactly
     its held-out fold, and record the text-mode fallback rate. Written to a freeze file.
  2. ``read_tune_truth``: the realised price at as-of + 7 d, at most 2 d old, through ``RealisedT7Reader`` (the
     KalshiScorer gate, then ``implied.confirm.scoring.load_truths``) on the TUNE window world
     (2026-09-01..2026-11-23, the window the TUNE contexts were built on) with the D-54 markets removed
     (``exclusions.training_world``). D-54 targets and events are refused. A task without a truth refuses the whole
     read (no task is dropped). kalshi.db is hashed before and after.
     ``record_tune_truth`` is the only way to a usable truth file: it logs the read before it starts, writes the
     truth file once, and writes a truth record (hashes of the truth file, the freeze, the TUNE contexts, the TUNE
     dataset and kalshi.db). Neither file is ever overwritten.
  3. ``evaluate_logged`` / ``tune_report``: refuses a truth file without a matching record (so a hand-made or edited
     truth file, or one read against other contexts, cannot be scored), refuses an existing report, and appends every
     run (started, failed, refused, report written) to an append-only, hash-chained log.
     ``tune_report`` re-checks the freeze hashes, fits lambda on the OOF TRAIN predictions, and scores TUNE (KL vs B
     and vs v1.2, event-clustered bootstrap 2,000 draws seed 0) on all tasks AND, with the same lambda and bootstrap,
     the "sensitivity (D-74)" (:mod:`implied.distill.d74`) and (Prompt 58) the DESCRIPTIVE "per_stratum
     (descriptive)" block (same truth, lambda and bootstrap). Labelled "TUNE, model selection, not a test".

One look per candidate (review_qwen_select B1): :func:`record_tune_truth` and :func:`evaluate_logged` themselves refuse
(:class:`LookRefused`) when the log already holds a truth read or an evaluate of the same candidate. A candidate is
identified by the hashes in its freeze (main adapter, freeze file, TUNE predictions, OOF files: :func:`look_key`), never
by file names; one equal hash is enough. ``candidate.look_state`` and ``select_final`` use the same functions
(:func:`prior_looks`, :func:`check_spent_look`). Pure input checks run first and are logged as ``truth_read_refused`` /
``evaluate_refused``: they open no truth and do not spend the look (N2). Any ``*_started`` entry spends it, also when
the run failed or was killed. There is no override flag: a second attempt needs a decision (D-entry) and a code change.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Mapping, Optional, Sequence

from implied.distill import d74, evalhook as E
from implied.distill.manifest import git_commit, read_manifest, sha256_file

ROOT = Path(__file__).resolve().parents[3]

__all__ = ["TUNE_WINDOW", "KALSHI_DB_SHA256", "LABEL", "TruthRefused", "read_jsonl_preds", "freeze_inputs",
           "read_tune_truth", "tune_report", "lambda_q0", "LAMBDA_Q0_NOTE", "split_rows", "READER", "log_append",
           "log_read", "write_truth_record", "check_truth_record", "record_tune_truth", "evaluate_logged",
           "FREEZE_FORMAT", "FreezeRefused", "check_freeze", "require_v12", "LOOKS_LOG", "require_committed",
           "PER_STRATUM", "per_stratum", "LookRefused", "look_key", "look_runs", "prior_looks", "check_spent_look",
           "look_lock"]

TUNE_WINDOW = ("2026-09-01", "2026-11-23")
KALSHI_DB_SHA256 = "552fbee6cb1f8400a6b0d66e5150abc504c5765191d9c835b0c832967ab65106"
LABEL = "TUNE, model selection, not a test"
OOF_FOLDS, OOF_FOLD_SEED = 3, 0
READER = "implied.distill.tunetruth.read_tune_truth (RealisedT7Reader: KalshiScorer gate + load_truths, max age 2 d)"
_LOG_GENESIS = "0" * 64
FREEZE_FORMAT = 2
LOOKS_LOG = ROOT / "eval" / "qwen_train1" / "tune_looks.log"
_FOLD_KEYS = ("out", "fold", "folds", "fold_seed", "save_every", "keep_checkpoints", "device", "memory_fraction", "limit_rows")


class TruthRefused(RuntimeError):
    pass


class FreezeRefused(TruthRefused, ValueError):
    """The freeze does not match the files given (or is not a format-2 freeze). Raised before any truth is read."""


class LookRefused(TruthRefused):
    """The one TUNE look of this candidate is taken or was started, or the log does not hold it as it must."""


def require_v12(tune_rows: Sequence[dict]) -> None:
    """Every TUNE row needs heuristic v1.2's probability: the futility check (D-73.4) compares against it, so a
    missing value refuses the TUNE eval instead of silently dropping the v1.2 comparison (Manko's PR 2 point 5)."""
    missing = [r["task_id"] for r in tune_rows if r.get("v12_p") is None]
    if missing:
        raise TruthRefused(f"{len(missing)} TUNE row(s) have no v12_p, for example {missing[:3]}: the v1.2 comparison "
                           "(futility, D-73.4) cannot be computed; rebuild the TUNE dataset, do not drop the rows")


def require_committed(paths: Sequence, repo=None) -> None:
    """Each path is tracked by git and has no uncommitted change (used by the CLI: the freeze before tune-truth, the
    truth record and the looks log before evaluate, so each look is committed before the next one)."""
    import subprocess

    repo = Path(repo or ROOT)
    for p in paths:
        p = Path(p).resolve()
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(p)], cwd=repo, capture_output=True)
        if tracked.returncode != 0:
            raise TruthRefused(f"{p} is not committed: commit it first")
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(p)], cwd=repo, capture_output=True)
        if dirty.returncode != 0:
            raise TruthRefused(f"{p} has uncommitted changes: commit it first")


def split_rows(rows: Sequence[dict]) -> tuple:
    """(TRAIN rows, TUNE rows) of a guarded dataset (the distill dataset holds both splits in one file)."""
    train = [r for r in rows if r["split"] == "train"]
    tune = [r for r in rows if r["split"] == "tune"]
    other = len(rows) - len(train) - len(tune)
    if other or not train or not tune:
        raise ValueError(f"need TRAIN and TUNE rows only: {len(train)} train, {len(tune)} tune, {other} other")
    if any(r.get("target_p") is None for r in train):
        raise ValueError("a TRAIN row has no target")
    return train, tune


def read_jsonl_preds(path) -> list:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _oof_checks(main_manifest: dict, oof_paths: Sequence, train_rows: Sequence[dict], prefix: str = "oof_fold") -> list:
    """Each OOF file sits in a fold run folder whose run_manifest.json has the main run's config except fold/out,
    folds 3, fold_seed 0, fold k, the same data hash; the K files cover the TRAIN tasks exactly once, and file k holds
    exactly the TRAIN tasks of the events that fold k holds out. ``prefix``: ``oof_fold`` (form Q, written by the
    fold run itself) or ``oof_q0_fold`` (form Q0, written by ``train.py predict-oof --form Q0``)."""
    from implied.distill import config as trainer  # torch-free TrainConfig / select_rows (Prompt 52)

    main_cfg = {k: v for k, v in main_manifest["config"].items() if k not in _FOLD_KEYS}
    seen, info = {}, []
    for p in oof_paths:
        p = Path(p)
        man = read_manifest(p.parent / "run_manifest.json")
        cfg = man["config"]
        k = cfg["fold"]
        if (cfg["folds"], cfg["fold_seed"]) != (OOF_FOLDS, OOF_FOLD_SEED) or p.name != f"{prefix}{k}.jsonl":
            raise ValueError(f"{p}: not an oof file of a K={OOF_FOLDS}, fold_seed {OOF_FOLD_SEED} fold run")
        other = {kk: v for kk, v in cfg.items() if kk not in _FOLD_KEYS}
        if other != main_cfg:
            diff = sorted(kk for kk in set(other) | set(main_cfg) if other.get(kk) != main_cfg.get(kk))
            raise ValueError(f"{p}: fold config differs from the main run in {diff}")
        if man["data_sha256"] != main_manifest["data_sha256"]:
            raise ValueError(f"{p}: fold run trained on other data")
        ids = [r["task_id"] for r in read_jsonl_preds(p)]
        cfg_obj = trainer.TrainConfig(**{kk: v for kk, v in cfg.items() if kk in trainer.TrainConfig.__dataclass_fields__})
        _, held = trainer.select_rows(cfg_obj, list(train_rows))
        if sorted(ids) != sorted(r["task_id"] for r in held):
            raise ValueError(f"{p}: does not hold exactly the TRAIN tasks of fold {k}'s held-out events")
        for t in ids:
            if t in seen:
                raise ValueError(f"{t} is in two OOF files")
            seen[t] = k
        info.append({"file": str(p), "fold": k, "sha256": sha256_file(p), "n": len(ids),
                     "adapter_sha256": man["adapter_sha256"], "run_manifest_sha256": sha256_file(p.parent / "run_manifest.json")})
    E.oof_complete([r["task_id"] for r in train_rows], seen)
    if len(info) != OOF_FOLDS:
        raise ValueError(f"need {OOF_FOLDS} OOF files, got {len(info)}")
    return info


def freeze_inputs(main_manifest_path, tune_pred_path, oof_paths: Sequence, train_rows: Sequence[dict],
                  tune_rows: Sequence[dict], out_path, *, data_path, tune_data_path, contexts_path,
                  ctx_rows: Mapping[str, dict], previous_freeze=None) -> dict:
    """Step 1: written BEFORE any TUNE truth is read. Refuses to overwrite an existing freeze. Format 2 (Prompt 52)
    adds the hashes of the dataset file(s) and the TUNE contexts and the pinned D-74 set. With ``previous_freeze``
    (the format-1 freeze of the same run) it refuses unless the prediction, OOF and data hashes are identical."""
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists: the inputs were frozen already")
    require_v12(tune_rows)
    if set(ctx_rows) != {r["task_id"] for r in tune_rows}:
        raise ValueError("the TUNE contexts and the TUNE rows differ")
    d74_info = d74.pinned_excluded(ctx_rows, contexts_path)
    main = read_manifest(main_manifest_path)
    preds = read_jsonl_preds(tune_pred_path)
    ids = sorted(r["task_id"] for r in tune_rows)
    if sorted(p["task_id"] for p in preds) != ids:
        raise ValueError("the TUNE predictions do not cover exactly the TUNE rows")
    rec = {"written_before_truth": True, "main_manifest": str(main_manifest_path),
           "main_manifest_sha256": sha256_file(main_manifest_path), "main_adapter_sha256": main["adapter_sha256"],
           "main_head_sha256": main["head_sha256"], "data_sha256": main["data_sha256"],
           "tune_pred": {"file": str(tune_pred_path), "sha256": sha256_file(tune_pred_path), "n": len(preds),
                         "fallbacks": sum(bool(p.get("fallback")) for p in preds)},
           "oof": _oof_checks(main, oof_paths, train_rows)}
    rec["tune_pred"]["fallback_rate"] = rec["tune_pred"]["fallbacks"] / max(1, len(preds))
    rec["format"] = FREEZE_FORMAT
    rec["inputs"] = {"data_sha256": sha256_file(data_path), "tune_data_sha256": sha256_file(tune_data_path),
                     "contexts_sha256": sha256_file(contexts_path), "n_tune": len(tune_rows),
                     "tune_task_ids_sha256": _ids_sha256(r["task_id"] for r in tune_rows), "v12_complete": True}
    rec["d74"] = d74_info
    rec["frozen_at_utc"] = _now()
    rec["code_commit"] = git_commit(Path(__file__).resolve().parent)
    if previous_freeze is not None:
        old = json.loads(Path(previous_freeze).read_text(encoding="utf-8"))
        same = {"tune_pred_sha256": old["tune_pred"]["sha256"] == rec["tune_pred"]["sha256"],
                "oof_sha256": sorted(o["sha256"] for o in old["oof"]) == sorted(o["sha256"] for o in rec["oof"]),
                "data_sha256": old.get("data_sha256") == rec["data_sha256"]}
        if not all(same.values()):
            raise ValueError(f"the new freeze differs from {previous_freeze} in {sorted(k for k, v in same.items() if not v)}")
        rec["previous_freeze"] = {"file": str(previous_freeze), "sha256": sha256_file(previous_freeze),
                                  "identical": sorted(same)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True))
    return rec


LAMBDA_Q0_NOTE = ("descriptive: D-73 item 2 registers lambda_Q0 = lambda_Q; this OOF fit on the Q0 form is used for "
                  "the freeze only if a new D-entry adopts it before any cohort number")


def lambda_q0(main_manifest_path, q0_paths: Sequence, train_rows: Sequence[dict]) -> dict:
    """lambda for the Q0 arm from the SAME K = 3 fold adapters, scored on the Q0 form of their held-out TRAIN rows
    (``oof_q0_fold{k}.jsonl``). Same provenance checks as lambda_Q, same grid and tie rule; TRAIN targets only, no
    TUNE row and no truth beyond the TRAIN targets. Labelled descriptive (see :data:`LAMBDA_Q0_NOTE`)."""
    main = read_manifest(main_manifest_path)
    train_rows = [r for r in train_rows if r["split"] == "train" and r["target_source"] == main["config"]["target_source"]]
    info = _oof_checks(main, q0_paths, train_rows, prefix="oof_q0_fold")
    oof = {p["task_id"]: p["p"] for f in q0_paths for p in read_jsonl_preds(f)}
    fit = E.fit_lambda([r["target_p"] for r in train_rows], [oof[r["task_id"]] for r in train_rows],
                       [r["b"] for r in train_rows])
    fallbacks = sum(bool(p.get("fallback")) for f in q0_paths for p in read_jsonl_preds(f))
    return {"form": "Q0", "q0_construction": "hp_message_empty_clues", "lambda_fit": fit, "note": LAMBDA_Q0_NOTE,
            "oof_q0": info, "fallbacks": fallbacks, "main_manifest_sha256": sha256_file(main_manifest_path)}


def check_freeze(freeze_path, *, tune_rows: Sequence[dict], ctx_rows: Mapping[str, dict], tune_pred_path,
                 oof_paths: Sequence, data_path, tune_data_path, contexts_path) -> dict:
    """The format-2 freeze, after checking it against every input file: the TUNE predictions, the OOF files, the
    dataset file(s), the TUNE contexts, the TUNE task ids and the D-74 set (recomputed through the pins). Called by
    ``read_tune_truth`` before kalshi.db is opened (Manko's PR 2 finding 4) and by ``tune_report``."""
    if freeze_path is None or not Path(freeze_path).exists():
        raise FreezeRefused("freeze the predictions and OOF files first (freeze_inputs)")
    frz = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    if frz.get("written_before_truth") is not True or frz.get("tune_pred", {}).get("n") != len(tune_rows):
        raise FreezeRefused("the freeze file is not a freeze_inputs record of these TUNE rows")
    if frz.get("format") != FREEZE_FORMAT:
        raise FreezeRefused(f"freeze format {frz.get('format')!r}: need format {FREEZE_FORMAT} (inputs and D-74 set "
                            "hashed); write a new freeze with freeze-tune --previous-freeze")
    if sha256_file(tune_pred_path) != frz["tune_pred"]["sha256"]:
        raise FreezeRefused("the TUNE predictions changed after the freeze")
    if sorted(sha256_file(p) for p in oof_paths) != sorted(o["sha256"] for o in frz["oof"]):
        raise FreezeRefused("the OOF files changed after the freeze")
    got = {"data_sha256": sha256_file(data_path), "tune_data_sha256": sha256_file(tune_data_path),
           "contexts_sha256": sha256_file(contexts_path), "n_tune": len(tune_rows),
           "tune_task_ids_sha256": _ids_sha256(r["task_id"] for r in tune_rows)}
    bad = sorted(k for k, v in got.items() if frz["inputs"].get(k) != v)
    if bad:
        raise FreezeRefused(f"the inputs changed after the freeze: {bad}")
    if set(ctx_rows) != {r["task_id"] for r in tune_rows}:
        raise FreezeRefused("the TUNE contexts and the TUNE rows differ")
    info = d74.pinned_excluded(ctx_rows, contexts_path)
    if info["excluded"] != frz["d74"]["excluded"] or info["rule_sha256"] != frz["d74"]["rule_sha256"]:
        raise FreezeRefused("the D-74 set differs from the one in the freeze")
    require_v12(tune_rows)
    return frz


def read_tune_truth(ctx_rows: Mapping[str, dict], ctx_meta: Mapping, tune_rows: Sequence[dict], kalshi_db, *,
                    freeze_path, tune_pred_path, oof_paths: Sequence, data_path, tune_data_path, contexts_path,
                    world=None, scorer=None, audit: Optional[dict] = None) -> dict:
    """Step 2. ``ctx_meta``: the TUNE contexts file's header (split, window). ``world``/``scorer`` only for tests.
    The freeze is checked against every input (:func:`check_freeze`) before kalshi.db is opened. ``audit`` (a dict)
    receives kalshi.db's hash before and after the read."""
    from implied.distill.build import RealisedT7Reader
    from implied.forecaster import exclusions

    check_freeze(freeze_path, tune_rows=tune_rows, ctx_rows=ctx_rows, tune_pred_path=tune_pred_path,
                 oof_paths=oof_paths, data_path=data_path, tune_data_path=tune_data_path, contexts_path=contexts_path)
    if ctx_meta.get("split") != "tune" or tuple(ctx_meta.get("window", ())) != TUNE_WINDOW:
        raise TruthRefused(f"not the TUNE contexts: split {ctx_meta.get('split')}, window {ctx_meta.get('window')}")
    if set(ctx_rows) != {r["task_id"] for r in tune_rows} or any(r["split"] != "tune" for r in tune_rows):
        raise TruthRefused("the contexts and the TUNE rows differ")
    exclusions.check_ids([r["target_id"] for r in ctx_rows.values()], "TUNE truth (targets)")
    exclusions.check_events([r.get("event") for r in ctx_rows.values()], "TUNE truth (events)")
    exclusions.check_rows(list(tune_rows), "TUNE truth (rows)")
    before = sha256_file(kalshi_db) if world is None else None
    if world is None:
        if before != KALSHI_DB_SHA256:
            raise TruthRefused(f"kalshi.db hash {before} differs before the read")
        from implied.data.kalshi_scorer import KalshiScorer
        from implied.data.kalshi_world import load_kalshi_world

        world = exclusions.training_world(load_kalshi_world(kalshi_db, window=TUNE_WINDOW))
        scorer = KalshiScorer(kalshi_db)
    missing = [t for t, r in ctx_rows.items() if r["target_id"] not in world.markets]
    if missing:
        raise TruthRefused(f"{len(missing)} TUNE target(s) not in the TUNE window world, for example {missing[:3]}")
    truth = RealisedT7Reader(world, scorer)(ctx_rows)  # load_truths raises if any task lacks a price
    after = sha256_file(kalshi_db) if before is not None else None
    if before is not None and after != before:
        raise TruthRefused("kalshi.db changed during the read")
    if audit is not None:
        audit.update(kalshi_db_sha256_before=before, kalshi_db_sha256_after=after)
    return truth


# ------------------------------------------------------------------ append-only log
def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log_read(log_path) -> list:
    """The log's entries, after checking the chain: entry i holds the SHA-256 of line i-1 and seq == i. A removed,
    reordered or edited line (other than the last) breaks the chain and raises."""
    p = Path(log_path)
    if not p.exists():
        return []
    prev, out = _LOG_GENESIS, []
    for i, line in enumerate(x for x in p.read_text(encoding="utf-8").split("\n") if x.strip()):
        e = json.loads(line)
        if e.get("seq") != i or e.get("prev_sha256") != prev:
            raise ValueError(f"{p}: the log chain is broken at line {i + 1}")
        prev = hashlib.sha256(line.encode("utf-8")).hexdigest()
        out.append(e)
    return out


def log_append(log_path, event: str, **fields) -> dict:
    """Append one entry (never rewrites earlier lines). Checks the chain first."""
    p = Path(log_path)
    old = log_read(p)
    prev = _LOG_GENESIS
    if old:
        last = [x for x in p.read_text(encoding="utf-8").split("\n") if x.strip()][-1]
        prev = hashlib.sha256(last.encode("utf-8")).hexdigest()
    entry = {**fields, "seq": len(old), "event": event, "at_utc": _now(), "prev_sha256": prev,
             "code_commit": git_commit(Path(__file__).resolve().parent)}
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def _sha_or_none(path) -> Optional[str]:
    return sha256_file(path) if path is not None and Path(path).exists() else None


def _ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ one look per candidate, by hash (B1)
# Looks logged before ``main_adapter_sha256`` was a field of the log (C1, 11 Dec): freeze hash -> the main adapter that
# freeze holds (eval/qwen_train1/c1_tune_inputs_freeze_v2.json). The log itself is never rewritten.
LEGACY_LOOK_ADAPTERS = {"3856dd75c0519cf86db3e30d6866202081a3ed078b69379c798424df513f2fa5":
                        "67248fe427ac85fd682f5b7b4cc38a3af7ef07c76a5e4561349e62ba97f56983"}
_KEY_FIELDS = ("main_adapter_sha256", "freeze_sha256", "tune_pred_sha256", "oof_sha256")
_LOOK_STARTS = {"truth_read_started": "truth", "evaluate_started": "evaluate"}
_LOOK_ENDS = {"truth_written": ("truth", "written"), "truth_read_failed": ("truth", "failed"),
              "report_written": ("evaluate", "written"), "evaluate_failed": ("evaluate", "failed")}


def look_key(freeze_path) -> dict:
    """The hashes that identify a candidate in the looks log, all from its freeze: the main adapter, the freeze file,
    the TUNE predictions and the OOF files (``check_freeze`` ties the last two to the files used)."""
    frz = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    key = {"main_adapter_sha256": frz.get("main_adapter_sha256"), "freeze_sha256": sha256_file(freeze_path),
           "tune_pred_sha256": (frz.get("tune_pred") or {}).get("sha256"),
           "oof_sha256": sorted(o["sha256"] for o in frz.get("oof") or [])}
    lacking = [k for k in _KEY_FIELDS if not key[k]]
    if lacking:
        raise LookRefused(f"{freeze_path}: the freeze holds no {lacking}; the candidate cannot be identified in the log")
    return key


def look_runs(entries: Sequence[dict]) -> list:
    """Every truth read and evaluate run in the log, each with its outcome: ``{"kind": "truth" | "evaluate", "started":
    entry, "outcome": "written" | "failed" | "unfinished", "end": entry or None}``. An end entry belongs to the run it
    names (``started_seq``); C1's entries have no such field, so there it is the last open run of that kind."""
    runs: list = []
    for e in entries:
        if e["event"] in _LOOK_STARTS:
            runs.append({"kind": _LOOK_STARTS[e["event"]], "started": e, "outcome": "unfinished", "end": None})
        elif e["event"] in _LOOK_ENDS:
            kind, outcome = _LOOK_ENDS[e["event"]]
            mine = [r for r in runs if r["kind"] == kind and r["end"] is None
                    and e.get("started_seq", r["started"]["seq"]) == r["started"]["seq"]]
            if not mine:
                raise LookRefused(f"looks log entry {e['seq']} ({e['event']}) belongs to no started run; needs a decision")
            mine[-1].update(outcome=outcome, end=e)
    return runs


def _key_of(started: Mapping) -> dict:
    key = {k: started.get(k) for k in _KEY_FIELDS}
    key["main_adapter_sha256"] = key["main_adapter_sha256"] or LEGACY_LOOK_ADAPTERS.get(key["freeze_sha256"])
    if not any(key.values()):
        raise LookRefused(f"looks log entry {started['seq']} ({started['event']}) holds no hash that names its candidate; "
                          "needs a decision")
    return key


def prior_looks(entries: Sequence[dict], key: Mapping) -> dict:
    """``{"truth": [run, ...], "evaluate": [run, ...]}``: the runs in the log that are of the candidate ``key``
    (:func:`look_key`). One equal hash (for the OOF files: one shared file) is enough, so a new freeze, new predictions
    from the same adapter, or renamed files are still the same candidate."""
    out: dict = {"truth": [], "evaluate": []}
    for run in look_runs(entries):
        got = _key_of(run["started"])
        if any(got[k] and got[k] == key[k] for k in _KEY_FIELDS) or set(got["oof_sha256"] or ()) & set(key["oof_sha256"]):
            out[run["kind"]].append(run)
    return out


def _say(runs: Sequence[dict]) -> str:
    return ", ".join(f"{r['started']['event']} at log entry {r['started']['seq']} ({r['outcome']})" for r in runs)


def check_no_truth_read(entries: Sequence[dict], key: Mapping) -> None:
    """Before a truth read: the log holds no look of this candidate, whatever its file names and however it ended."""
    prior = prior_looks(entries, key)
    if prior["truth"] or prior["evaluate"]:
        raise LookRefused("one look per candidate: the looks log already holds a look of this candidate "
                          f"({_say(prior['truth'] + prior['evaluate'])}); a second one needs an explicit decision (D-entry)")


def check_no_evaluate(entries: Sequence[dict], key: Mapping) -> None:
    prior = prior_looks(entries, key)
    if prior["evaluate"]:
        raise LookRefused("one look per candidate: the looks log already holds an evaluate of this candidate "
                          f"({_say(prior['evaluate'])}); a second one needs an explicit decision (D-entry)")


def check_one_truth_read(entries: Sequence[dict], key: Mapping, *, truth_path, record_path) -> dict:
    """Before an evaluate: exactly one truth read of this candidate in the log, finished, and the truth file and record
    given are the ones it wrote. Returns that run."""
    runs = prior_looks(entries, key)["truth"]
    if len(runs) != 1:
        raise LookRefused(f"the looks log holds {len(runs)} truth reads of this candidate, need exactly 1"
                          + (f": {_say(runs)}" if runs else " (no logged truth read: run tune-truth)"))
    if runs[0]["outcome"] != "written":
        raise LookRefused(f"the truth read of this candidate did not finish ({_say(runs)}); needs a decision")
    end = runs[0]["end"]
    bad = [k for k, f in (("truth_sha256", truth_path), ("record_sha256", record_path)) if end.get(k) != _sha_or_none(f)]
    if bad:
        raise LookRefused(f"the truth file or record is not the one the looks log recorded (truth_written, {bad})")
    return runs[0]


def check_spent_look(entries: Sequence[dict], key: Mapping, *, report: Mapping, report_sha256: str) -> list:
    """For the final selection (review S1): the candidate has exactly one truth read and one evaluate in the log, both
    finished, and the committed report is the one they produced: the freeze, predictions, truth, record and report
    hashes agree between the log and the report. C1's entries carry all of these. Returns the two runs."""
    prior = prior_looks(entries, key)
    for kind, name in (("truth", "truth read"), ("evaluate", "evaluate")):
        if len(prior[kind]) != 1 or prior[kind][0]["outcome"] != "written":
            raise LookRefused(f"the looks log must hold exactly one finished {name} of this candidate; it holds "
                              f"{len(prior[kind])}" + (f": {_say(prior[kind])}" if prior[kind] else ""))
    t, v = prior["truth"][0], prior["evaluate"][0]
    if not t["end"]["seq"] < v["started"]["seq"]:
        raise LookRefused("the evaluate started before the truth read finished")
    ih, tr = report.get("input_hashes") or {}, report.get("truth_record") or {}
    chains = {
        "freeze_sha256": (key["freeze_sha256"], t["started"].get("freeze_sha256"), v["started"].get("freeze_sha256"),
                          tr.get("freeze_sha256"), ih.get("freeze_sha256")),
        "tune_pred_sha256": (key["tune_pred_sha256"], t["started"].get("tune_pred_sha256"),
                             v["started"].get("tune_pred_sha256"), ih.get("tune_pred_sha256")),
        "truth_sha256": (t["end"].get("truth_sha256"), v["started"].get("truth_sha256"), tr.get("truth_sha256"),
                         ih.get("truth_sha256")),
        "record_sha256": (t["end"].get("record_sha256"), v["started"].get("record_sha256"), tr.get("record_sha256"),
                          ih.get("truth_record_sha256")),
        "report_sha256": (v["end"].get("report_sha256"), report_sha256)}
    bad = sorted(k for k, vals in chains.items() if None in vals or len(set(vals)) != 1)
    if bad:
        raise LookRefused(f"the committed report is not the one the looks log recorded: {bad} differ")
    return [t, v]


@contextlib.contextmanager
def look_lock(log_path):
    """One look at a time (review N4): an exclusive-create lock next to the looks log, held from the checks to the last
    log entry. A killed run leaves it behind; that fails closed."""
    lock = Path(str(log_path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise LookRefused(f"{lock} exists: another look is running, or one was killed. Check that no train.py runs, read "
                          "the last entries of the looks log, and only then remove the lock file") from None
    try:
        os.write(fd, f"{os.getpid()} {_now()}\n".encode())
        os.close(fd)
        yield lock
    finally:
        lock.unlink()


# ------------------------------------------------------------------ truth record
def write_truth_record(truth: Mapping[str, float], *, truth_path, record_path, freeze_path, contexts_path,
                       tune_data_path, kalshi_db_sha256: Optional[str], kalshi_db_sha256_before: Optional[str] = None,
                       kalshi_db_sha256_after: Optional[str] = None, read_started_utc: Optional[str] = None) -> dict:
    """Write the truth file and its record, each exactly once (exclusive create: an existing file raises). The record
    holds the hashes of the truth file, the freeze, the contexts, the dataset, and kalshi.db before and after the read
    (left out, they default to ``kalshi_db_sha256``)."""
    truth_path, record_path = Path(truth_path), Path(record_path)
    for p in (truth_path, record_path):
        if p.exists():
            raise FileExistsError(f"{p} exists: the TUNE truth was read already")
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(truth_path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(dict(truth), indent=0, sort_keys=True))
    rec = {"what": "TUNE truth read (review_qwen re-review MUST 2)", "label": LABEL, "reader": READER,
           "window": list(TUNE_WINDOW), "n": len(truth), "task_ids_sha256": _ids_sha256(truth),
           "truth_file": str(truth_path), "truth_sha256": sha256_file(truth_path),
           "freeze_sha256": sha256_file(freeze_path), "contexts_sha256": sha256_file(contexts_path),
           "tune_data_sha256": sha256_file(tune_data_path), "kalshi_db_sha256": kalshi_db_sha256,
           "kalshi_db_sha256_before": kalshi_db_sha256 if kalshi_db_sha256_before is None else kalshi_db_sha256_before,
           "kalshi_db_sha256_after": kalshi_db_sha256 if kalshi_db_sha256_after is None else kalshi_db_sha256_after,
           "read_started_utc": read_started_utc, "read_at_utc": _now(),
           "code_commit": git_commit(Path(__file__).resolve().parent)}
    with open(record_path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True))
    return rec


def check_truth_record(*, truth_path, record_path, freeze_path, contexts_path, tune_data_path,
                       tune_rows: Sequence[dict]) -> dict:
    """The record of this truth file, or :class:`TruthRefused`. A truth file is usable only if ``record_tune_truth``
    wrote it: same file hash, same freeze, same TUNE contexts and dataset, the pinned kalshi.db, the TUNE tasks."""
    if record_path is None or not Path(record_path).exists():
        raise TruthRefused("the TUNE truth has no record: only a truth file written by tune-truth can be scored")
    if not Path(truth_path).exists():
        raise TruthRefused(f"{truth_path}: no truth file")
    rec = json.loads(Path(record_path).read_text(encoding="utf-8"))
    want = {"truth_sha256": sha256_file(truth_path), "freeze_sha256": sha256_file(freeze_path),
            "contexts_sha256": sha256_file(contexts_path), "tune_data_sha256": sha256_file(tune_data_path),
            "kalshi_db_sha256": KALSHI_DB_SHA256, "kalshi_db_sha256_before": KALSHI_DB_SHA256,
            "kalshi_db_sha256_after": KALSHI_DB_SHA256, "window": list(TUNE_WINDOW), "reader": READER,
            "task_ids_sha256": _ids_sha256(r["task_id"] for r in tune_rows), "n": len(tune_rows)}
    bad = sorted(k for k, v in want.items() if rec.get(k) != v)
    if bad:
        raise TruthRefused(f"the TUNE truth record does not match in {bad}")
    return rec


def record_tune_truth(ctx_rows: Mapping[str, dict], ctx_meta: Mapping, tune_rows: Sequence[dict], kalshi_db, *,
                      freeze_path, contexts_path, tune_data_path, truth_path, record_path, log_path,
                      tune_pred_path, oof_paths: Sequence, data_path, world=None, scorer=None) -> dict:
    """Step 2 as run: check the inputs and the log, log the read before it starts, read, then write the truth file and
    its record once. Refuses (:class:`LookRefused`) a candidate that already has a look in the log, under any file names.
    With an injected ``world`` (tests) the record holds no kalshi.db hash, so ``check_truth_record`` refuses it."""
    with look_lock(log_path):
        return _record_tune_truth(
            ctx_rows, ctx_meta, tune_rows, kalshi_db, freeze_path=freeze_path, contexts_path=contexts_path,
            tune_data_path=tune_data_path, truth_path=truth_path, record_path=record_path, log_path=log_path,
            tune_pred_path=tune_pred_path, oof_paths=oof_paths, data_path=data_path, world=world, scorer=scorer)


def _record_tune_truth(ctx_rows, ctx_meta, tune_rows, kalshi_db, *, freeze_path, contexts_path, tune_data_path,
                       truth_path, record_path, log_path, tune_pred_path, oof_paths, data_path, world, scorer) -> dict:
    inputs = {"freeze_sha256": _sha_or_none(freeze_path), "contexts_sha256": _sha_or_none(contexts_path),
              "tune_data_sha256": _sha_or_none(tune_data_path), "data_sha256": _sha_or_none(data_path),
              "tune_pred_sha256": _sha_or_none(tune_pred_path),
              "oof_sha256": sorted(str(_sha_or_none(p)) for p in oof_paths),
              "truth_file": str(truth_path), "record_file": str(record_path)}
    try:  # nothing here opens kalshi.db or a truth file: a refusal does not spend the look
        for p in (truth_path, record_path):
            if Path(p).exists():
                raise FileExistsError(f"{p} exists: the TUNE truth was read already")
        check_freeze(freeze_path, tune_rows=tune_rows, ctx_rows=ctx_rows, tune_pred_path=tune_pred_path,
                     oof_paths=oof_paths, data_path=data_path, tune_data_path=tune_data_path,
                     contexts_path=contexts_path)
        key = look_key(freeze_path)
        check_no_truth_read(log_read(log_path), key)
    except Exception as exc:
        log_append(log_path, "truth_read_refused", reason=f"{type(exc).__name__}: {exc}"[:500], **inputs)
        raise
    started = log_append(log_path, "truth_read_started", main_adapter_sha256=key["main_adapter_sha256"], **inputs)
    of = {"started_seq": started["seq"], "main_adapter_sha256": key["main_adapter_sha256"],
          "freeze_sha256": key["freeze_sha256"]}
    audit: dict = {}
    try:
        truth = read_tune_truth(ctx_rows, ctx_meta, tune_rows, kalshi_db, freeze_path=freeze_path,
                                tune_pred_path=tune_pred_path, oof_paths=oof_paths, data_path=data_path,
                                tune_data_path=tune_data_path, contexts_path=contexts_path, world=world,
                                scorer=scorer, audit=audit)
    except Exception as exc:
        log_append(log_path, "truth_read_failed", **of, error=f"{type(exc).__name__}: {exc}"[:500])
        raise
    rec = write_truth_record(truth, truth_path=truth_path, record_path=record_path, freeze_path=freeze_path,
                             contexts_path=contexts_path, tune_data_path=tune_data_path,
                             kalshi_db_sha256=KALSHI_DB_SHA256 if world is None else None,
                             kalshi_db_sha256_before=audit.get("kalshi_db_sha256_before"),
                             kalshi_db_sha256_after=audit.get("kalshi_db_sha256_after"),
                             read_started_utc=started["at_utc"])
    log_append(log_path, "truth_written", **of, truth_sha256=rec["truth_sha256"], record_sha256=sha256_file(record_path),
               n=rec["n"], kalshi_db_sha256_before=rec["kalshi_db_sha256_before"],
               kalshi_db_sha256_after=rec["kalshi_db_sha256_after"])
    return rec


# ------------------------------------------------------------------ report
def evaluate_logged(train_rows, tune_rows, ctx_rows, *, freeze_path, tune_pred_path, oof_paths, truth_path,
                    record_path, contexts_path, tune_data_path, data_path, report_path, log_path) -> dict:
    """Step 3 as run (re-review MUST 3): every run is appended to the log before any number is computed, and an
    existing report is refused (never overwritten). One evaluate per candidate, by hash (B1): refuses
    (:class:`LookRefused`) unless the log holds exactly one finished truth read of this candidate, with this truth file
    and record, and no earlier evaluate of it."""
    with look_lock(log_path):
        return _evaluate_logged(
            train_rows, tune_rows, ctx_rows, freeze_path=freeze_path, tune_pred_path=tune_pred_path, oof_paths=oof_paths,
            truth_path=truth_path, record_path=record_path, contexts_path=contexts_path, tune_data_path=tune_data_path,
            data_path=data_path, report_path=Path(report_path), log_path=log_path)


def _evaluate_logged(train_rows, tune_rows, ctx_rows, *, freeze_path, tune_pred_path, oof_paths, truth_path, record_path,
                     contexts_path, tune_data_path, data_path, report_path, log_path) -> dict:
    inputs = {"report_file": str(report_path), "truth_sha256": _sha_or_none(truth_path),
              "record_sha256": _sha_or_none(record_path), "freeze_sha256": _sha_or_none(freeze_path),
              "tune_pred_sha256": _sha_or_none(tune_pred_path), "contexts_sha256": _sha_or_none(contexts_path),
              "tune_data_sha256": _sha_or_none(tune_data_path), "data_sha256": _sha_or_none(data_path),
              "oof_sha256": sorted(str(_sha_or_none(p)) for p in oof_paths)}
    try:  # hashes only, no truth value is parsed: a refusal does not spend the look
        if report_path.exists():
            raise FileExistsError(f"{report_path} exists: the TUNE report is written once")
        check_truth_record(truth_path=truth_path, record_path=record_path, freeze_path=freeze_path,
                           contexts_path=contexts_path, tune_data_path=tune_data_path, tune_rows=tune_rows)
        check_freeze(freeze_path, tune_rows=tune_rows, ctx_rows=ctx_rows, tune_pred_path=tune_pred_path,
                     oof_paths=oof_paths, data_path=data_path, tune_data_path=tune_data_path,
                     contexts_path=contexts_path)
        key, entries = look_key(freeze_path), log_read(log_path)
        check_no_evaluate(entries, key)
        check_one_truth_read(entries, key, truth_path=truth_path, record_path=record_path)
    except Exception as exc:
        log_append(log_path, "evaluate_refused", reason=f"{type(exc).__name__}: {exc}"[:500], **inputs)
        raise
    started = log_append(log_path, "evaluate_started", main_adapter_sha256=key["main_adapter_sha256"], **inputs)
    of = {"started_seq": started["seq"], "main_adapter_sha256": key["main_adapter_sha256"],
          "freeze_sha256": key["freeze_sha256"]}
    try:
        res = tune_report(train_rows, tune_rows, ctx_rows, freeze_path, tune_pred_path, oof_paths,
                          truth_path=truth_path, record_path=record_path, contexts_path=contexts_path,
                          tune_data_path=tune_data_path, data_path=data_path)
    except Exception as exc:
        log_append(log_path, "evaluate_failed", **of, error=f"{type(exc).__name__}: {exc}"[:500])
        raise
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(res, indent=1, sort_keys=True))
    log_append(log_path, "report_written", **of, report_file=str(report_path), report_sha256=sha256_file(report_path))
    return res


def tune_report(train_rows, tune_rows, ctx_rows, freeze_path, tune_pred_path, oof_paths, *, truth_path, record_path,
                contexts_path, tune_data_path, data_path) -> dict:
    """Step 3: the TUNE report with the D-74 sensitivity (same lambda, same bootstrap). The truth is read from
    ``truth_path`` only after its record matches (:func:`check_truth_record`) and the freeze matches all inputs
    (:func:`check_freeze`). The report carries the hashes of all five inputs (Manko's PR 2 finding 3)."""
    rec = check_truth_record(truth_path=truth_path, record_path=record_path, freeze_path=freeze_path,
                             contexts_path=contexts_path, tune_data_path=tune_data_path, tune_rows=tune_rows)
    frz = check_freeze(freeze_path, tune_rows=tune_rows, ctx_rows=ctx_rows, tune_pred_path=tune_pred_path,
                       oof_paths=oof_paths, data_path=data_path, tune_data_path=tune_data_path,
                       contexts_path=contexts_path)
    oof = {p["task_id"]: p["p"] for f in oof_paths for p in read_jsonl_preds(f)}
    preds = {p["task_id"]: p["p"] for p in read_jsonl_preds(tune_pred_path)}
    truth = json.loads(Path(truth_path).read_text(encoding="utf-8"))
    out = report(train_rows, tune_rows, oof, preds, truth, frz["d74"]["excluded"], freeze=frz)
    out["sensitivity (D-74)"]["rule"] = (f"frozen qwen_train1_notes/d74_rule.py (sha256 {frz['d74']['rule_sha256']}) "
                                         "= implied.distill.d74_rule_frozen, on the shown clues")
    out["sensitivity (D-74)"]["pins"] = {k: frz["d74"][k] for k in ("rule_sha256", "excluded_file_sha256_lf",
                                                                     "contexts_tune_sha256", "max_clues",
                                                                     "max_clues_in_tune", "applied_to")}
    out["truth_record"] = {k: rec[k] for k in ("truth_sha256", "freeze_sha256", "contexts_sha256", "tune_data_sha256",
                                               "kalshi_db_sha256", "kalshi_db_sha256_before", "kalshi_db_sha256_after",
                                               "read_at_utc", "n")}
    out["truth_record"]["record_sha256"] = sha256_file(record_path)
    out["input_hashes"] = {"tune_pred_sha256": sha256_file(tune_pred_path),
                           "oof_sha256": sorted(sha256_file(p) for p in oof_paths),
                           "truth_sha256": sha256_file(truth_path), "contexts_sha256": sha256_file(contexts_path),
                           "data_sha256": sha256_file(data_path), "tune_data_sha256": sha256_file(tune_data_path),
                           "freeze_sha256": sha256_file(freeze_path), "truth_record_sha256": sha256_file(record_path)}
    return out


PER_STRATUM = "per_stratum (descriptive)"


def per_stratum(truth, tune_rows, preds, lam: float) -> dict:
    """Prompt 58: the DESCRIPTIVE per-stratum block of the report, from the same truth dict, predictions and lambda as
    the all-task result (one truth read per look). Rows without a ``stratum`` field (only synthetic test rows: the
    loader guard requires one) give ``{"available": False}`` instead of numbers."""
    if any("stratum" not in r for r in tune_rows):
        return {"available": False, "why": "TUNE rows without a stratum field"}
    return dict(E.evaluate_strata(truth, tune_rows, preds, lam), available=True)


def report(train_rows, tune_rows, oof, preds, truth, excluded: Mapping[str, str], freeze: Optional[dict] = None) -> dict:
    require_v12(tune_rows)
    E.oof_complete([r["task_id"] for r in train_rows], oof)
    fit = E.fit_lambda([r["target_p"] for r in train_rows], [oof[r["task_id"]] for r in train_rows],
                       [r["b"] for r in train_rows])
    keep = [r for r in tune_rows if r["task_id"] not in excluded]
    out = {"label": LABEL, "lambda_fit": fit, "tune": E.evaluate(truth, tune_rows, preds, fit["lam"]),
           "sensitivity (D-74)": {
               "rule": "implied.distill.d74", "excluded_tasks": len(tune_rows) - len(keep),
               "excluded_by": {k: sum(1 for t, v in excluded.items() if v == k and t in {r['task_id'] for r in tune_rows})
                               for k in ("fed", "count")},
               "excluded_events": len({r["event_id"] for r in tune_rows if r["task_id"] in excluded}),
               "excluded_task_ids": sorted(t for t in excluded if t in {r["task_id"] for r in tune_rows}),
               "result": E.evaluate(truth, keep, preds, fit["lam"])}}
    out[PER_STRATUM] = per_stratum(truth, tune_rows, preds, fit["lam"])
    if freeze is not None:
        out["inputs_freeze"] = {"tune_pred_sha256": freeze["tune_pred"]["sha256"],
                                "tune_fallback_rate": freeze["tune_pred"]["fallback_rate"],
                                "oof_sha256": sorted(o["sha256"] for o in freeze["oof"])}
    return out
