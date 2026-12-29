"""Haiku TEACHER forecasts on the Kalshi TRAINING and TUNE sets (Prompt 22). ABLATION data, not the primary target.

Every output is labelled ``memory_contaminated_possible: true`` (D-69: the Kalshi confirmation came back "confounded:
possible memory"; Haiku's post-cutoff probe AUC was 0.80). The primary Qwen target is the realised t+7 price.

Reuses, unchanged, the frozen worker's pieces from ``implied.confirm`` (system prompt, prompt version
``signal-forecast-v3-commit``, CLI command, batching, parser, resumable runner). Nothing under ``src/implied/confirm``
is modified. Own paths, locks, attempt logs, progress and done markers (``teacher_*``).

    python -I run_teacher.py --estimate                 # calls and tokens; no model, reads contexts.json
    python -I run_teacher.py --dry-run                  # scripted base-rate model on the real contexts; no model call
    python -I run_teacher.py --build-contexts           # PR 6 contexts builder on TRAIN and TUNE (needs the labels)
    python -I run_teacher.py --pipeline                 # gate wait -> contexts -> smoke -> HP -> HP0 -> export -> describe
    python -I run_teacher.py --arm HP                   # one arm only (resumable; rerun to continue)
    python -I run_teacher.py --export                   # per-task forecast files from the attempt logs

The pipeline is idempotent: every stage skips if its output exists, so ``--pipeline`` after a stop resumes. Truth is
never read: no outcome, no truth price, no scorer. Read-only on kalshi.db and pm.db.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # COMMON RULES: the GPU is not ours (NOT empty: that does not hide it on Windows)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "kalshi_confirm" / "labels"), str(HERE)]

import label_engine as eng  # noqa: E402  (Lock, keep_awake)

from implied.confirm import batching, frozen, runner  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
TRAIN_DIR = ROOT / "eval" / "kalshi_train"
B_FIT = ROOT / "eval" / "signal_confirm" / "b_fit.json"
OUT = ROOT / "eval" / "teacher"
RUNS = ROOT / "runs" / "teacher"
KTRAIN = WORK / "priced-in-ktrain"
LABELS_DONE = WORK / "ktrain_labels_done.json"
LABELS_MERGED = KTRAIN / "runs" / "kalshi_train" / "labels_merged.json"
KALSHI_DB, PM_DB = WORK / "kalshi.db", WORK / "pm.db"
DB_SHA256 = {PM_DB: "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5",
             KALSHI_DB: "552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106"}
CONTEXTS = RUNS / "contexts.json"
SMOKE_DIR = RUNS / "smoke"
STATUS = WORK / "teacher_pipeline_status.json"
PIPELINE_LOCK, LOG = RUNS / "pipeline.lock", RUNS / "teacher.log"
SPLITS = ("train", "tune")
BATCH_SEED = 20261207  # the date of this prompt; one RNG per arm (arms run as separate chains)
MODEL_NOTE = {"memory_contaminated_possible": True,
              "why": "D-69: Kalshi confirmation 'confounded: possible memory'; post-cutoff probe AUC 0.80"}
GATE_POLL_SECONDS, GATE_MAX_SECONDS = 900, 10 * 3600
# the cohort run: 972k cache-write input and 554k output tokens per 1,738 task-forecasts
COHORT_IN_PER_TASK, COHORT_OUT_PER_TASK = 972_000 / 1738, 554_000 / 1738


def paths(arm: str) -> dict:
    return {"journal": RUNS / f"attempts_{arm}.jsonl", "progress": WORK / f"teacher_progress_{arm}.json",
            "done": WORK / f"teacher_done_{arm}.json", "predictions": RUNS / f"predictions_{arm}.json",
            "lock": RUNS / f"worker_{arm}.lock", "forecasts": RUNS / f"forecasts_{arm}.json"}


def say(text: str) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
    if sys.stdout is not None:
        print(line, flush=True)


def sha256(path) -> str:
    return runner.sha256_file(path)


def check_dbs(when: str) -> None:
    for path, want in DB_SHA256.items():
        got = sha256(path)
        say(f"{path.name} SHA-256 {when}: {got}")
        if got != want:
            raise runner.Stop(3, f"{path.name} hash {when} differs from {want}")


def write_text(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


# ------------------------------------------------------------------ guard, schedule (pure; tested on synthetic rows)
def guard_rows(rows: dict) -> None:
    """D-54: no task, event, target or clue of the exclusion list may be in a teacher context (both venues)."""
    exclusions.check_events((r.get("event") for r in rows.values()), "teacher contexts: events")
    ids = [i for r in rows.values() for i in (r["target_id"], *(c["id"] for c in r["clues"]))]
    exclusions.check_ids(ids, "teacher contexts: target and clue ids")
    exclusions.check_rows(list(rows.values()), "teacher contexts: every id written in a row")


def build_arm(rows: dict, b: dict, arm: str, seed: int = BATCH_SEED):
    """(schedule, messages, base) of ONE arm. HP's conflicts come from the clues it shows; HP0 shows none."""
    ids = sorted(rows)
    tasks = {t: {"target_id": rows[t]["target_id"], "as_of": rows[t]["as_of"]} for t in ids}
    if arm == "HP":
        shown = {t: {c["id"] for c in rows[t]["clues"]} for t in ids}
        conflict = batching.conflicts(tasks, shown)
    else:
        conflict = {t: set() for t in ids}
    schedule = batching.plan({arm: (ids, conflict)}, seed)
    batching.check(schedule, tasks, {arm: conflict})
    messages = {(arm, t): frozen.task_message(arm, rows[t], b[rows[t]["stratum"]]) for t in ids}
    base = {t: b[rows[t]["stratum"]] for t in ids}
    return schedule, messages, base


def load_contexts(path=None):
    d = json.loads(Path(path or CONTEXTS).read_text(encoding="utf-8"))
    b = json.loads(B_FIT.read_text(encoding="utf-8"))["b"]
    return d["rows"], b, d


def config(arm: str, meta: dict, schedule: list, b_sha: str) -> dict:
    return {"arm": arm, "contexts_sha256": meta["_sha256"], "b_fit_sha256": b_sha, "batch_seed": BATCH_SEED,
            "model": frozen.MODEL, "effort": frozen.EFFORT, "prompt_version": frozen.PROMPT_VERSION,
            "batch": frozen.BATCH, "calls_planned": len(schedule), "command": frozen.command("claude.exe"),
            **MODEL_NOTE}


# ------------------------------------------------------------------ export of per-task records (pure)
def export_forecasts(arm: str, rows: dict, journal) -> dict:
    """One record per task from the attempt log: raw p, parse status, re-ask flag, call id, tokens."""
    recs = runner.read_records(journal)
    done = {}
    for r in recs:
        if r.get("kind") == "batch_done":
            for row in r["rows"]:
                done[row["task_id"]] = row
    first: dict = {}  # task id -> the first reply call that held a valid value for it
    carried: dict = {}  # task id -> ids of every reply call that carried the task
    for r in recs:
        if r.get("kind") != "result" or r.get("status") != "reply":
            continue
        call_id = f"{r['arm']}:b{r['batch']:04d}:a{r['validation_attempt']}"
        n = max(len(r["task_ids"]), 1)
        tokens = r.get("tokens") or {}
        for key, tid in r["task_ids"].items():
            carried.setdefault(tid, []).append(call_id)
            if key in (r.get("valid") or {}) and tid not in first:
                first[tid] = {"call_id": call_id, "attempt": r["validation_attempt"], "raw_p": r["valid"][key],
                              "prompt_sha256": r["prompt_sha256"], "call_tokens": tokens,
                              "tokens_per_task_share": {k: (v or 0) / n for k, v in tokens.items()}}
    out = {}
    for tid, row in sorted(done.items()):
        got = first.get(tid)
        # the task needed a re-ask if its first valid value (or its fallback) came after the first reply call
        reask = len(carried.get(tid, [])) > 1
        status = ("ok" if got and got["attempt"] == 1 else "ok_after_reask" if got else "fallback_base_rate")
        out[tid] = {"task_id": tid, "arm": arm, "split": rows[tid]["split"], "stratum": rows[tid]["stratum"],
                    "p": row["p"], "raw_p": got["raw_p"] if got else None, "parse_status": status,
                    "reask": reask, "fallback": row["fallback"], "key": row["key"], "batch": row["batch"],
                    "call_id": (got["call_id"] if got else (carried.get(tid) or [None])[-1]),
                    "call_ids": carried.get(tid, []), "prompt_sha256": got["prompt_sha256"] if got else None,
                    "call_tokens": got["call_tokens"] if got else None,
                    "tokens_per_task_share": got["tokens_per_task_share"] if got else None,
                    "prompt_version": frozen.PROMPT_VERSION, "model": frozen.MODEL,
                    "memory_contaminated_possible": True}
    return out


# ------------------------------------------------------------------ contexts (needs the labels; reads no truth)
def build_contexts(out: Path = CONTEXTS, labels_merged: Path = LABELS_MERGED, labels_done: Path = LABELS_DONE) -> dict:
    """The PR 6 contexts builder, UNCHANGED, on the TRAIN and TUNE tasks and their windows. Each split's world is the
    one the task set was built on (window + D-54 ``training_world``)."""
    from implied.confirm.contexts import build_rows
    from implied.data.kalshi_world import load_kalshi_world

    summary = json.loads((TRAIN_DIR / "build_summary.json").read_text(encoding="utf-8"))["files"]
    merged = json.loads(Path(labels_merged).read_text(encoding="utf-8"))
    rows: dict = {}
    for split in SPLITS:
        name = f"tasks_{split}.json"
        if sha256(TRAIN_DIR / name) != summary[name]["sha256"]:
            raise runner.Stop(3, f"{name} differs from build_summary.json")
        body = json.loads((TRAIN_DIR / name).read_text(encoding="utf-8"))
        win = (body["rules"]["first"], body["rules"]["last"])
        say(f"[{split}] loading window world {win}")
        world = exclusions.training_world(load_kalshi_world(str(KALSHI_DB), window=win))
        part = build_rows(world, body["tasks"], body, merged["contexts"])
        for r in part.values():
            r["split"] = split
        say(f"[{split}] {len(part)} tasks")
        rows.update(part)
        del world
    guard_rows(rows)
    meta = {"decisions": ["D-69", "D-60", "D-64"], "rule": "PR 6 contexts builder unchanged: HP shows only pairs labelled "
            "CLUE after the D-60 merge; HP0 shows none; prices at the as-of through KalshiView",
            **MODEL_NOTE, "labels_merged_sha256": sha256(labels_merged),
            "labels_done_sha256": sha256(labels_done) if Path(labels_done).exists() else None,
            "tasks_sha256": {s: summary[f"tasks_{s}.json"]["sha256"] for s in SPLITS},
            "counts": {s: sum(r["split"] == s for r in rows.values()) for s in SPLITS}}
    text = ("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True)}"
                                for k, v in meta.items())
            + ",\n \"rows\": {\n" + ",\n".join(f"  {json.dumps(t)}: {json.dumps(rows[t], ensure_ascii=False, sort_keys=True)}"
                                               for t in sorted(rows)) + "\n }\n}\n")
    json.loads(text)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    return meta


def with_sha(meta: dict, path) -> dict:
    return {**meta, "_sha256": sha256(path)}


# ------------------------------------------------------------------ estimate
def estimate(rows: dict, b: dict) -> dict:
    out = {"tasks": len(rows), "by_split": {s: sum(r["split"] == s for r in rows.values()) for s in SPLITS}}
    total_calls = 0
    for arm in frozen.ARMS:
        schedule, _, _ = build_arm(rows, b, arm)
        out[arm] = {"calls": len(schedule), "tasks": sum(len(i) for _, i in schedule),
                    "calls_of_20": sum(len(i) == 20 for _, i in schedule),
                    "single_task_calls": sum(len(i) == 1 for _, i in schedule)}
        total_calls += len(schedule)
    n = 2 * len(rows)
    out["task_forecasts"] = n
    out["calls_first_pass"] = total_calls
    out["tokens_estimate_cohort_rates"] = {"input_cache_write": round(n * COHORT_IN_PER_TASK),
                                           "output_incl_thinking": round(n * COHORT_OUT_PER_TASK),
                                           "basis": "cohort run: 972k cache-write in + 554k out per 1,738 task-forecasts"}
    return out


# ------------------------------------------------------------------ one arm
def run_arm(arm: str, llm=None, paths_=None, sleep=time.sleep, only_first_batch: bool = False) -> dict:
    p = paths_ or paths(arm)
    if Path(p["done"]).exists():
        say(f"{p['done']} exists: {arm} is done")
        return json.loads(Path(p["done"]).read_text(encoding="utf-8"))
    rows, b, meta = load_contexts()
    meta = with_sha(meta, CONTEXTS)
    schedule, messages, base = build_arm(rows, b, arm)
    cfg = config(arm, meta, schedule, sha256(B_FIT))
    if only_first_batch:
        schedule = schedule[:1]
        cfg = {**cfg, "smoke": True, "calls_planned": 1}
    if llm is None:
        llm = runner.CliCaller(RUNS)
    with eng.Lock(str(p["lock"])):
        eng.keep_awake()
        r = runner.Runner(schedule, messages, base, llm, journal=p["journal"], progress=p["progress"], done=p["done"],
                          predictions=p["predictions"], config=cfg, say=say, sleep=sleep)
        marker = r.run()
    say(f"{arm}: finished {marker['counts'][arm]}, done marker {p['done']}")
    return marker


def smoke() -> dict:
    """One real batch of HP into separate files. Passes if every key is valid on the first reply (as the confirmation's
    smoke), with the frozen model attested by the CLI caller."""
    p = {"journal": SMOKE_DIR / "attempts.jsonl", "progress": SMOKE_DIR / "progress.json",
         "done": SMOKE_DIR / "done.json", "predictions": SMOKE_DIR / "predictions.json",
         "lock": SMOKE_DIR / "worker.lock"}
    marker = run_arm("HP", paths_=p, only_first_batch=True)
    got = marker["counts"]["HP"]
    ok = got["fallback"] == 0 and marker["requests"] == 1 and marker["errors"] == 0
    result = {"tasks": got["tasks"], "fallback": got["fallback"], "requests": marker["requests"],
              "tokens": marker["tokens"], "wall_seconds": marker["wall_seconds"], "passed": ok,
              **MODEL_NOTE}
    write_text(SMOKE_DIR / "smoke_result.json", result)
    say(f"smoke: {result}")
    if not ok:
        raise runner.Stop(6, f"smoke batch did not come back clean on the first call: {result}")
    return result


# ------------------------------------------------------------------ manifest
def manifest() -> dict:
    files = {}
    for arm in frozen.ARMS:
        pa = paths(arm)
        for k in ("forecasts", "predictions", "journal"):
            f = pa[k]
            if f.exists():
                files[str(f.relative_to(ROOT)).replace("\\", "/")] = {"sha256": sha256(f), "bytes": f.stat().st_size}
    out = {"prompt": "22", "model": frozen.MODEL, "effort": frozen.EFFORT, "prompt_version": frozen.PROMPT_VERSION,
           "batch_seed": BATCH_SEED, **MODEL_NOTE, "files": files, "counts": {}}
    if CONTEXTS.exists():
        out["contexts_sha256"] = sha256(CONTEXTS)
    for arm in frozen.ARMS:
        f = paths(arm)["forecasts"]
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))["tasks"]
            out["counts"][arm] = {"tasks": len(d), "fallback": sum(x["fallback"] for x in d.values()),
                                  "reask": sum(x["reask"] for x in d.values()),
                                  "by_split": {s: sum(x["split"] == s for x in d.values()) for s in SPLITS}}
        if paths(arm)["done"].exists():
            out.setdefault("done_markers", {})[arm] = sha256(paths(arm)["done"])
    return out


def export_all() -> None:
    rows, _, _ = load_contexts()
    for arm in frozen.ARMS:
        pa = paths(arm)
        if not pa["journal"].exists():
            continue
        recs = export_forecasts(arm, rows, pa["journal"])
        write_text(pa["forecasts"], {**MODEL_NOTE, "arm": arm, "prompt_version": frozen.PROMPT_VERSION,
                                     "model": frozen.MODEL, "tasks": recs})
        say(f"exported {len(recs)} {arm} records to {pa['forecasts']}")
    write_text(OUT / "manifest.json", manifest())


# ------------------------------------------------------------------ the pipeline
def set_status(stage: str, **extra) -> None:
    runner.write_atomic(STATUS, {"stage": stage, "pid": os.getpid(), "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 **extra})


def wait_gate(sleep=time.sleep, poll=GATE_POLL_SECONDS, limit=GATE_MAX_SECONDS) -> None:
    t0 = time.time()
    while not (LABELS_DONE.exists() and LABELS_MERGED.exists()):
        waited = time.time() - t0
        if waited >= limit:
            raise runner.Stop(5, f"gate still closed after {limit // 3600} hours: need {LABELS_DONE} and {LABELS_MERGED}")
        set_status("waiting for Prompt 21 labels", waited_hours=round(waited / 3600, 2))
        sleep(poll)


def pipeline() -> int:
    try:
        with eng.Lock(str(PIPELINE_LOCK)):
            eng.keep_awake()
            say(f"pipeline start, pid {os.getpid()}")
            set_status("started")
            wait_gate()
            say("gate open: labels done and merged")
            if not CONTEXTS.exists():
                set_status("building contexts")
                build_contexts()
            if not (SMOKE_DIR / "smoke_result.json").exists():
                set_status("smoke batch")
                smoke()
            for arm in frozen.ARMS:  # (2) starts only after (1)'s done marker exists
                if not paths(arm)["done"].exists():
                    set_status(f"running {arm}")
                    run_arm(arm)
            set_status("export and describe")
            export_all()
            import describe  # noqa: PLC0415  (scripts/teacher/describe.py)

            describe.main([])
            check_dbs("after")
            set_status("finished")
            say("pipeline finished")
        return 0
    except runner.Stop as s:
        say(f"stopped (exit {s.code}): {s.reason}")
        set_status("stopped", code=s.code, reason=s.reason)
        return s.code
    except Exception as e:  # unattended: record the crash
        say(f"crashed: {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
        set_status("crashed", reason=f"{type(e).__name__}: {e}")
        return 1


class ScriptedBaseRate:
    """A stand-in for the model: answers every key with the reference value printed in its own message."""

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt: str) -> dict:
        self.calls += 1
        out = {}
        for part in re.split(r"\n\n(?=k\d\d\n)", prompt)[1:]:
            out[part[:3]] = min(max(float(re.search(r"is about (\d\.\d\d) \(", part)[1]), 0.01), 0.99)
        return {"status": "reply", "raw_reply": json.dumps(out), "wall_seconds": 0.0,
                "tokens": {"input": 1, "cache_write": 10, "cache_read": 0, "output": 5, "thinking": 0}}


def dry_run() -> int:
    rows, b, meta = load_contexts()
    meta = with_sha(meta, CONTEXTS)
    scratch = RUNS / "dry_run"
    for f in scratch.glob("*"):
        f.unlink()
    llm = ScriptedBaseRate()
    problems = []
    for arm in frozen.ARMS:
        schedule, messages, base = build_arm(rows, b, arm)
        pa = {k: scratch / f"{k}_{arm}" for k in ("journal", "progress", "done", "predictions")}
        r = runner.Runner(schedule, messages, base, llm, journal=pa["journal"], progress=pa["progress"], done=pa["done"],
                          predictions=pa["predictions"], config=config(arm, meta, schedule, sha256(B_FIT)),
                          sleep=lambda s: None, say=lambda *a: None)
        marker = r.run()
        if marker["counts"][arm]["tasks"] != len(rows) or marker["counts"][arm]["fallback"]:
            problems.append(f"{arm}: not every task got a valid scripted answer")
        recs = export_forecasts(arm, rows, pa["journal"])
        if set(recs) != set(rows):
            problems.append(f"{arm}: export does not cover the tasks")
    print(json.dumps({"scripted_calls": llm.calls, "problems": problems}, indent=1))
    return 1 if problems else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--estimate", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--build-contexts", action="store_true")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--pipeline", action="store_true")
    g.add_argument("--arm", choices=frozen.ARMS)
    g.add_argument("--export", action="store_true")
    args = ap.parse_args(argv)
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        if args.pipeline:
            return pipeline()
        if args.estimate:
            rows, b, _ = load_contexts()
            print(json.dumps(estimate(rows, b), indent=1))
        elif args.dry_run:
            return dry_run()
        elif args.build_contexts:
            check_dbs("before")
            print(json.dumps(build_contexts(), indent=1))
            check_dbs("after")
        elif args.smoke:
            smoke()
        elif args.arm:
            run_arm(args.arm)
        elif args.export:
            export_all()
        return 0
    except runner.Stop as s:
        say(f"stopped (exit {s.code}): {s.reason}")
        return s.code


if __name__ == "__main__":
    sys.exit(main())
