"""Detached, resumable launch for the frozen Qwen thinking arms."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from implied.forecaster.reward import kl

from .baselines import SEED, check_db, sha256
from .full_run import ATTEMPTS, TASKS, prompt_hash, verify_model
from .think_common import (
    ATTEMPT_LOG, DIGEST, DONE, FREEZE, MODEL, PROGRESS, PROMPT_VERSION, ROOT, RUN, SCOPE, TIMING, TOKENIZER,
    checked_probability, cohort_jobs, git, messages, options, request, response_fields, thinking_counter, validate,
)

LOCK = RUN / "run_qwen3_8b_think.lock"


def utc_now():
    return datetime.now(timezone.utc)


def timing_budget(timing):
    calls = timing["probe_calls"]
    capped = sum(r["done_reason"] == "length" for r in calls)
    # A percentile of truncated token counts gives too little headroom for the final JSON.
    cap = max(timing["token_cap"], 3 * timing["probe_cap"] // 2) if capped > len(calls) / 2 else timing["token_cap"]
    first, retries = [], []
    for r in calls:
        length = min(cap, r["eval_count"]) if r["valid_final"] else cap
        seconds = max(0.0, r["seconds"] - r["eval_seconds"]) + r["eval_seconds"] * length / r["eval_count"]
        first.append(seconds)
        if not r["valid_final"]:
            retries.append(seconds)
    minimum = math.fsum(first) / len(calls)
    estimate = (math.fsum(first) + math.fsum(retries)) / len(calls)
    hours3 = estimate * 3 * TASKS / 3600
    arms = ["P", "P0"] if hours3 > 10 else ["P", "P0", "T"]
    return {
        "token_cap": cap, "arms": arms, "projected_seconds_per_call": minimum,
        "three_arm_hours_no_retry": minimum * 3 * TASKS / 3600,
        "three_arm_hours_probe_retry_rate": hours3,
        "selected_hours_no_retry": minimum * len(arms) * TASKS / 3600,
        "selected_hours_probe_retry_rate": estimate * len(arms) * TASKS / 3600,
    }


def frozen_config():
    commit = git("log", "-1", "--format=%H", "--", FREEZE)
    if not commit or git("diff-tree", "--no-commit-id", "--name-only", "-r", commit) != FREEZE:
        raise ValueError("the thinking freeze must be committed by itself")
    if git("diff", commit, "--", FREEZE):
        raise ValueError("the thinking freeze differs from its committed version")
    text = (ROOT / FREEZE).read_text(encoding="utf-8")
    config = json.loads(re.search(r"```json\n(.*?)\n```", text, flags=re.S)[1])
    timing = json.loads(TIMING.read_text(encoding="utf-8"))
    budget = timing_budget(timing)
    if config != {
        "model": MODEL, "digest": DIGEST, "prompt_version": PROMPT_VERSION, "thinking": True,
        "options": options(budget["token_cap"]), "arms": budget["arms"], "tasks": TASKS,
        "timing_sha256": sha256(TIMING), "projected_seconds_per_call": budget["projected_seconds_per_call"],
    } or sha256(TOKENIZER) != timing["tokenizer_sha256"]:
        raise ValueError("the frozen config differs from the pinned model or timing artifacts")
    return {"freeze_commit": commit, **config}


def schedule(jobs, arms):
    ordered = sorted(jobs, key=lambda job: job.row["task_id"])
    random.Random(SEED).shuffle(ordered)
    return [(job, arm) for job in ordered for arm in arms]


def metadata(job, arm, attempt, config):
    return {
        "scope": SCOPE, "task_id": job.row["task_id"], "as_of": job.row["as_of"], "arm": arm, "attempt": attempt,
        "model": MODEL, "digest": DIGEST, "prompt_version": PROMPT_VERSION, "thinking_enabled": True,
        "seed": SEED, "temperature": config["options"]["temperature"],
        "num_predict": config["options"]["num_predict"], "prompt_sha256": prompt_hash(messages(job, arm)),
    }


def append_record(log, record):
    log.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    log.flush()
    os.fsync(log.fileno())


def repair_torn_tail(path):
    # Preserve previously written bytes. A hashed marker identifies an interrupted JSON write.
    tail = path.read_bytes().rpartition(b"\n")[2]
    if not tail:
        return
    with path.open("ab") as log:
        log.write(b"\n")
        try:
            json.loads(tail)
        except (ValueError, UnicodeError):
            append_record(log, {"scope": SCOPE, "kind": "torn_tail", "sha256": hashlib.sha256(tail).hexdigest()})
        else:
            log.flush()
            os.fsync(log.fileno())


def records(path):
    with path.open("rb") as source:
        for line in source:
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                marker = json.loads(next(source, b""))
                if marker != {"scope": SCOPE, "kind": "torn_tail",
                              "sha256": hashlib.sha256(line.removesuffix(b"\n")).hexdigest()}:
                    raise ValueError("unverified corrupt attempt-log record") from None
            else:
                yield row


@dataclass
class Replay:
    finished: list = field(default_factory=list)
    requests: int = 0
    invalid_attempts: int = 0
    failures: int = 0
    wall_seconds: float = 0.0
    attempts_here: int = 0
    pending: dict | None = None
    started_at: str = ""


def verify_result(job, entry):
    if entry["valid"]:
        p = validate(entry["raw_reply"])
    elif entry["attempt"] == ATTEMPTS:
        p = float(job.row["p_base"])
    else:
        if entry["used_base_rate"] or "p" in entry or "kl" in entry:
            raise ValueError("nonterminal failure has a scored prediction")
        return
    if p != entry["p"] or entry["used_base_rate"] != (not entry["valid"]) or not math.isclose(
        kl(job.truth, p), entry["kl"], rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError(f"incorrect attempt score for {entry['task_id']} {entry['arm']}")


def replay(plan, config, path=ATTEMPT_LOG):
    sequence = iter(records(path))
    header = next(sequence, {})
    if header.get("kind") != "header" or header.get("config") != config or header.get("scope") != SCOPE:
        raise ValueError("attempt log does not belong to the frozen thinking run")
    state = Replay(started_at=header["started_at"])
    for entry in sequence:
        if len(state.finished) >= len(plan):
            raise ValueError("extra thinking records after the full schedule")
        job, arm = plan[len(state.finished)]
        expected = metadata(job, arm, state.attempts_here + 1, config)
        if any(entry.get(k) != v for k, v in expected.items()):
            raise ValueError(f"incorrect attempt order or metadata for {expected['task_id']} {arm}")
        if state.pending is None and entry["kind"] == "start":
            state.pending = entry
            state.requests += 1
        elif state.pending is not None and entry["kind"] == "result":
            verify_result(job, entry)
            apply_result(state, entry)
        else:
            raise ValueError("unexpected attempt start or result record")
    return state


def apply_result(state, entry):
    state.pending = None
    state.attempts_here += 1
    state.wall_seconds += entry["wall_seconds"]
    state.invalid_attempts += int(not entry["valid"])
    if entry["valid"] or entry["attempt"] == ATTEMPTS:
        state.finished.append(entry)
        state.failures += int(not entry["valid"])
        state.attempts_here = 0


def failed(job, expected, error):
    entry = {**expected, "kind": "result", "valid": False, "used_base_rate": False, "error": error}
    if entry["attempt"] == ATTEMPTS:
        p = float(job.row["p_base"])
        entry.update(used_base_rate=True, p=p, kl=kl(job.truth, p))
    return entry


def run_attempt(job, arm, attempt, config, counter, log):
    expected = metadata(job, arm, attempt, config)
    append_record(log, {**expected, "kind": "start", "at": utc_now().isoformat()})
    start = time.perf_counter()
    fields = {"raw_reply": None, "thinking": None, "thinking_tokens": None}
    try:
        reply = request(messages(job, arm), config["options"]["num_predict"])
        fields.update(response_fields(reply, counter))
        p = checked_probability(reply, fields)
        entry = {**expected, "kind": "result", "valid": True, "used_base_rate": False, "p": p, "kl": kl(job.truth, p)}
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
        entry = failed(job, expected, str(exc))
    entry.update(fields, wall_seconds=time.perf_counter() - start)
    append_record(log, entry)
    return entry


@contextmanager
def worker_lock():
    import msvcrt

    with LOCK.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def atomic_json(path, body, overwrite=False):
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temp.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(json.dumps(body, indent=2, ensure_ascii=False) + "\n")
    if overwrite:
        os.replace(temp, path)
    else:
        temp.rename(path)


def update_progress(state, config):
    total = config["tasks"] * len(config["arms"])
    done = len(state.finished)
    measured = state.wall_seconds / done if done else config["projected_seconds_per_call"]
    remaining = (total - done) * measured
    atomic_json(PROGRESS, {
        "scope": SCOPE, "pid": os.getpid(), "freeze_commit": config["freeze_commit"], "arms": config["arms"],
        "tasks_done": done // len(config["arms"]), "tasks_total": config["tasks"], "task_arms_done": done,
        "calls": state.requests, "failures": state.failures, "invalid_attempts": state.invalid_attempts,
        "started_utc": state.started_at, "updated_utc": utc_now().isoformat(), "eta_seconds": round(remaining),
        "eta_utc": (utc_now() + timedelta(seconds=remaining)).isoformat(),
    }, overwrite=True)
    print(f"Completed {done // len(config['arms'])}/{config['tasks']} paired tasks ({state.requests} requests).", flush=True)


def run(config, resume):
    before = check_db("before thinking cohort run")
    try:
        verify_model()
        plan = schedule(cohort_jobs(), config["arms"])
        counter = thinking_counter()
        if resume:
            repair_torn_tail(ATTEMPT_LOG)
            state = replay(plan, config)
        else:
            if PROGRESS.exists():
                raise FileExistsError(PROGRESS)
            with ATTEMPT_LOG.open("xb") as log:
                append_record(log, {"scope": SCOPE, "kind": "header", "started_at": utc_now().isoformat(), "config": config})
            state = replay(plan, config)
        with ATTEMPT_LOG.open("ab") as log:
            if state.pending:
                job, arm = plan[len(state.finished)]
                expected = metadata(job, arm, state.pending["attempt"], config)
                entry = failed(job, expected, "worker interrupted before a reply was recorded")
                entry.update(raw_reply=None, thinking=None, thinking_tokens=None, wall_seconds=0.0)
                append_record(log, entry)
                apply_result(state, entry)
            update_progress(state, config)
            for job, arm in plan[len(state.finished):]:
                while True:
                    state.requests += 1
                    entry = run_attempt(job, arm, state.attempts_here + 1, config, counter, log)
                    apply_result(state, entry)
                    if state.attempts_here == 0:
                        break
                n = len(state.finished)
                if n % (25 * len(config["arms"])) == 0 or n == len(plan):
                    update_progress(state, config)
        verify_model()
    finally:
        after = check_db("after thinking cohort run")
    atomic_json(DONE, {
        "scope": SCOPE, "pid": os.getpid(), "config": config, "started_utc": state.started_at,
        "finished_utc": utc_now().isoformat(), "tasks": config["tasks"], "terminal_task_arms": len(state.finished),
        "calls": state.requests, "failures": state.failures, "invalid_attempts": state.invalid_attempts,
        "model_wall_seconds": state.wall_seconds, "attempt_log_sha256": sha256(ATTEMPT_LOG),
        "pm_db_sha256": {"before": before, "after": after},
    })


def main():
    print(SCOPE, flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="append only to this experiment's interrupted attempt log")
    args = parser.parse_args()
    config = frozen_config()
    RUN.mkdir(parents=True, exist_ok=True)
    with worker_lock():
        if DONE.exists():
            raise FileExistsError(DONE)
        run(config, args.resume)


if __name__ == "__main__":
    main()
