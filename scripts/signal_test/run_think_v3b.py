"""Write-once 4096-token cap check and detached, resumable Qwen v3b worker."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta

from implied.forecaster.reward import kl

from .baselines import OUT, ROOT, check_db, sha256
from .full_run import TASKS, prompt_hash, verify_model
from .relaunch_common import frozen, lock
from .run_think import append_record, atomic_json, records, repair_torn_tail, schedule, utc_now
from .think_common import (
    DIGEST, MODEL, PROMPT_VERSION, RUN, SCOPE, TIMING, checked_probability, cohort_jobs, messages, options,
    probe_jobs, request, response_fields, thinking_counter,
)

FREEZE = "docs/build/SIGNAL_THINK_V3B_FREEZE.md"
CAP = 4096
ARMS = ("P", "P0")
CHECK = OUT / "think_v3b_cap_check.json"
ATTEMPTS = RUN / "run_qwen3_8b_think_v3b_attempts.jsonl"
LOCK = "run_qwen3_8b_think_v3b.lock"
PROGRESS = ROOT.parent / "signal_think_v3b_progress.json"
DONE = ROOT.parent / "signal_think_v3b_done.json"


def config():
    commit = frozen(FREEZE)
    doc = (ROOT / FREEZE).read_text(encoding="utf-8")
    value = json.loads(re.search(r"```json\n(.*?)\n```", doc, flags=re.S)[1])
    if value != {"model": MODEL, "digest": DIGEST, "prompt_version": PROMPT_VERSION, "options": options(CAP),
                 "think": True, "arms": list(ARMS), "tasks": TASKS}:
        raise ValueError("Qwen settings differ from the v3b freeze")
    return {"freeze_commit": commit, **value}


def infer(job, arm, counter):
    t0 = time.perf_counter()
    fields = {"raw_reply": None, "thinking": None, "thinking_tokens": None, "done_reason": None}
    try:
        reply = request(messages(job, arm), CAP)
        fields.update(response_fields(reply, counter))
        if fields["done_reason"] == "length":
            status = "length"
        elif fields["done_reason"] != "stop":
            status = "abnormal"
        else:
            p = checked_probability(reply, fields)
            fields["p"] = p
            status = "valid"
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException, AttributeError) as exc:
        status = "invalid" if fields["done_reason"] == "stop" else "abnormal"
        fields["error"] = str(exc)
    return {**fields, "status": status, "wall_seconds": time.perf_counter() - t0}


def cap_check(cfg):
    before = check_db("before v3b cap check")
    try:
        verify_model()
        jobs = probe_jobs()
        previous = json.loads(TIMING.read_text(encoding="utf-8"))
        if [j.row["task_id"] for j in jobs] != [r["task_id"] for r in previous["probe_calls"]]:
            raise ValueError("v3b check does not match the ten original probe tasks")
        count = thinking_counter()
        rows = []
        with CHECK.open("x", encoding="utf-8", newline="\n") as output:
            for job in jobs:
                rec = infer(job, "P", count)
                rows.append({"task_id": job.row["task_id"], "as_of": job.row["as_of"], **{
                    k: rec.get(k) for k in ("status", "done_reason", "thinking_tokens", "eval_count", "wall_seconds", "error")
                }})
                print(f"Cap check {len(rows)}/10: {rec['status']} ({rec['wall_seconds']:.1f}s).", flush=True)
            after = check_db("after v3b cap check")
            result = {"scope": SCOPE, "config": cfg, "rows": rows,
                      "length": sum(r["status"] == "length" for r in rows),
                      "valid": sum(r["status"] == "valid" for r in rows),
                      "pm_db_sha256": {"before": before, "after": after}}
            output.write(json.dumps(result, indent=2) + "\n")
            print(f"Cap check: {result['valid']}/10 valid, {result['length']}/10 length-truncated.", flush=True)
    except BaseException:
        check_db("after interrupted v3b cap check")
        raise


def identity(job, arm, attempt):
    return {"scope": SCOPE, "task_id": job.row["task_id"], "arm": arm, "as_of": job.row["as_of"], "attempt": attempt,
            "prompt_sha256": prompt_hash(messages(job, arm))}


@dataclass
class State:
    finished: list = field(default_factory=list)
    counts: dict = field(default_factory=lambda: {a: Counter() for a in ARMS})
    retry: int = 0
    pending: dict | None = None
    wall_seconds: float = 0.0

    def result(self, rec):
        self.pending = None
        self.wall_seconds += rec["wall_seconds"]
        self.counts[rec["arm"]][rec["status"]] += 1
        if rec["status"] == "invalid" and rec["attempt"] == 1:
            self.retry = 1
            return
        self.finished.append(rec)
        self.retry = 0
        self.counts[rec["arm"]]["terminal"] += 1
        self.counts[rec["arm"]]["fallback"] += rec["status"] != "valid"


def apply_score(job, rec):
    if rec["status"] != "valid":
        rec.pop("p", None)
    if rec["status"] != "invalid" or rec["attempt"] == 2:
        p = rec["p"] if rec["status"] == "valid" else float(job.row["p_base"])
        rec.update(p=p, kl=kl(job.truth, p), used_base_rate=rec["status"] != "valid")
    return rec


def replay(plan, cfg):
    entries = iter(records(ATTEMPTS))
    header = next(entries, {})
    if header.get("config") != cfg or header.get("kind") != "header":
        raise ValueError("Qwen journal does not belong to this freeze")
    state = State()
    for rec in entries:
        if len(state.finished) >= len(plan):
            raise ValueError("extra Qwen attempts after the frozen schedule")
        job, arm = plan[len(state.finished)]
        expected = identity(job, arm, state.retry + 1)
        if any(rec.get(k) != v for k, v in expected.items()):
            raise ValueError("Qwen attempt order or prompt hash differs")
        if rec["kind"] == "start" and state.pending is None:
            state.pending = expected
            state.counts[arm]["requests"] += 1
        elif rec["kind"] == "result" and state.pending is not None:
            if rec["status"] not in ("valid", "length", "invalid", "abnormal"):
                raise ValueError("invalid Qwen result status")
            if rec["status"] == "valid" and checked_probability(
                {"model": MODEL, "done": True}, rec
            ) != rec["p"]:
                raise ValueError("recorded validation disagrees with Qwen reply")
            if apply_score(job, rec.copy()) != rec:
                raise ValueError("recorded Qwen loss or fallback disagrees with the scorer")
            state.result(rec)
        else:
            raise ValueError("Qwen start/result mismatch")
    return state


def progress(state, eta_per_arm):
    done = len(state.finished)
    seconds = (2 * TASKS - done) * (state.wall_seconds / done if done else eta_per_arm)
    atomic_json(PROGRESS, {
        "scope": SCOPE, "pid": os.getpid(), "tasks_done": done // 2, "tasks_total": TASKS,
        "per_arm": {a: {k: state.counts[a][k] for k in ("requests", "valid", "length", "fallback")} for a in ARMS},
        "eta_seconds": round(seconds), "eta_utc": (utc_now() + timedelta(seconds=seconds)).isoformat(),
        "updated_utc": utc_now().isoformat(),
    }, overwrite=True)
    print(f"Completed {done // 2}/{TASKS} paired tasks.", flush=True)


def run(cfg, resume):
    check = json.loads(CHECK.read_text(encoding="utf-8"))
    if check["config"] != cfg or len(check["rows"]) != 10 or check["length"] > 2:
        raise ValueError("v3b cap check did not qualify for cohort launch")
    eta = sum(r["wall_seconds"] for r in check["rows"]) / 10
    before = check_db("before v3b cohort")
    try:
        verify_model()
        plan = schedule(cohort_jobs(), ARMS)
        counter = thinking_counter()
        if resume:
            repair_torn_tail(ATTEMPTS)
        else:
            if PROGRESS.exists():
                raise FileExistsError(PROGRESS)
            with ATTEMPTS.open("xb") as log:
                append_record(log, {"scope": SCOPE, "kind": "header", "config": cfg, "at": utc_now().isoformat()})
        state = replay(plan, cfg)
        with ATTEMPTS.open("ab") as log:
            if state.pending:
                job, _ = plan[len(state.finished)]
                rec = apply_score(job, {**state.pending, "kind": "result", "status": "abnormal",
                                        "error": "worker interrupted", "wall_seconds": 0, "thinking": None})
                append_record(log, rec)
                state.result(rec)
            progress(state, eta)
            for job, arm in plan[len(state.finished):]:
                while True:
                    keys = identity(job, arm, state.retry + 1)
                    append_record(log, {**keys, "kind": "start", "at": utc_now().isoformat()})
                    state.counts[arm]["requests"] += 1
                    rec = apply_score(job, {**keys, "kind": "result", **infer(job, arm, counter)})
                    append_record(log, rec)
                    state.result(rec)
                    if not state.retry:
                        break
                if len(state.finished) % 50 == 0 or len(state.finished) == len(plan):
                    progress(state, eta)
        verify_model()
    finally:
        after = check_db("after v3b cohort")
    atomic_json(DONE, {"scope": SCOPE, "pid": os.getpid(), "config": cfg, "tasks": TASKS,
                       "counts": state.counts, "wall_seconds": state.wall_seconds,
                       "attempts_sha256": sha256(ATTEMPTS), "cap_check_sha256": sha256(CHECK),
                       "pm_db_sha256": {"before": before, "after": after}})


def main():
    print(SCOPE, flush=True)
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = config()
    with lock(LOCK):
        if DONE.exists():
            raise FileExistsError(DONE)
        if args.check:
            cap_check(cfg)
        else:
            run(cfg, args.resume)


if __name__ == "__main__":
    main()
