"""Frozen two-slot Qwen v3c cap check and append-only worker."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import timedelta

from . import run_think_v3b as old
from .baselines import OUT, ROOT, check_db, sha256
from .full_run import TASKS, verify_model
from .relaunch_common import frozen, lock
from .run_think import append_record, atomic_json, records, repair_torn_tail, schedule, utc_now
from .smoke import MODEL, SCHEMA, ollama
from .think_common import (
    DIGEST, PROMPT_VERSION, RUN, SCOPE, TIMING, checked_probability, cohort_jobs, messages,
    options, probe_jobs, response_fields, thinking_counter,
)

FREEZE = "docs/build/SIGNAL_THINK_V3C_FREEZE.md"
SETUP = OUT / "think_v3c_ollama_setup.json"
CHECK = OUT / "think_v3c_cap_check.json"
ATTEMPTS = RUN / "run_qwen3_8b_think_v3c_attempts.jsonl"
LOCK = "run_qwen3_8b_think_v3c.lock"
PROGRESS = ROOT.parent / "signal_think_v3c_progress.json"
DONE = ROOT.parent / "signal_think_v3c_done.json"
ARMS = ("P", "P0")
CAP, CONTEXT, SLOTS = 4096, 8192, 2


def config():
    commit = frozen(FREEZE)
    text = (ROOT / FREEZE).read_text(encoding="utf-8")
    value = json.loads(re.search(r"```json\n(.*?)\n```", text, re.S)[1])
    if value != {"model": MODEL, "digest": DIGEST, "prompt_version": PROMPT_VERSION,
                 "options": {**options(CAP), "num_ctx": CONTEXT}, "think": True, "ollama_num_parallel": SLOTS,
                 "workers": SLOTS, "arms": list(ARMS), "tasks": TASKS}:
        raise ValueError("runtime v3c configuration differs from its freeze")
    measured = json.loads(SETUP.read_text(encoding="utf-8"))["new_ollama"]
    if (measured["process_only_num_parallel"], measured["context_per_slot"], measured["model_digest"]) != (
        SLOTS, CONTEXT, DIGEST
    ):
        raise ValueError("measured Ollama setup differs from the v3c freeze")
    return {"freeze_commit": commit, **value}


def check_server():
    measured = json.loads(SETUP.read_text(encoding="utf-8"))["new_ollama"]
    # A normal reboot restores the tray server. Such a listener cannot resume this configuration.
    tcp = subprocess.check_output(["netstat.exe", "-ano", "-p", "tcp"], text=True)
    local = [line.split() for line in tcp.splitlines() if "127.0.0.1:11434" in line]
    if not any(len(cols) == 5 and cols[1] == "127.0.0.1:11434" and cols[3] == "LISTENING"
               and cols[4] == str(measured["serve_pid"]) for cols in local):
        raise ValueError("Ollama is no longer the verified two-slot server")
    verify_model()


def infer(job, arm, counter, cfg):
    start = time.perf_counter()
    fields = {"raw_reply": None, "thinking": None, "thinking_tokens": None, "done_reason": None}
    try:
        reply = ollama("/api/chat", {"model": MODEL, "messages": messages(job, arm), "format": SCHEMA,
                                     "stream": False, "think": True, "options": cfg["options"]})
        fields.update(response_fields(reply, counter))
        if fields["done_reason"] == "length":
            status = "length"
        elif fields["done_reason"] != "stop":
            status = "abnormal"
        else:
            fields["p"] = checked_probability(reply, fields)
            status = "valid"
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException, AttributeError) as exc:
        status = "invalid" if fields["done_reason"] == "stop" else "abnormal"
        fields["error"] = str(exc)
    return {**fields, "status": status, "wall_seconds": time.perf_counter() - start}


def cap_check(cfg):
    before = check_db("before v3c cap check")
    try:
        check_server()
        jobs = probe_jobs()
        timing = json.loads(TIMING.read_text(encoding="utf-8"))
        if [j.row["task_id"] for j in jobs] != [r["task_id"] for r in timing["probe_calls"]]:
            raise ValueError("v3c probe tasks differ from the original timing cohort")
        counter = thinking_counter()
        rows = []
        with CHECK.open("x", encoding="utf-8", newline="\n") as output:
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=SLOTS) as pool:
                calls = pool.map(lambda job: infer(job, "P", counter, cfg), jobs)
                for job, rec in zip(jobs, calls):
                    rows.append({"task_id": job.row["task_id"], "as_of": job.row["as_of"], **{
                        k: rec.get(k) for k in ("status", "done_reason", "thinking_tokens", "eval_count", "wall_seconds")
                    }})
                    print(f"Cap check {len(rows)}/10: {rec['status']} ({rec['wall_seconds']:.1f}s request time).", flush=True)
            seconds = time.perf_counter() - start
            after = check_db("after v3c cap check")
            before_rows = json.loads(old.CHECK.read_text(encoding="utf-8"))["rows"]
            result = {"scope": SCOPE, "config": cfg, "rows": rows, "wall_seconds": seconds,
                      "seconds_per_task_two_slots": seconds / len(rows),
                      "seconds_per_task_v3b_sequential": sum(r["wall_seconds"] for r in before_rows) / len(before_rows),
                      "valid": sum(r["status"] == "valid" for r in rows),
                      "length": sum(r["status"] == "length" for r in rows),
                      "pm_db_sha256": {"before": before, "after": after}}
            output.write(json.dumps(result, indent=2) + "\n")
            print(f"Cap check: {result['valid']}/10 valid, {result['length']}/10 length; "
                  f"{result['seconds_per_task_two_slots']:.2f}s per task of wall time.", flush=True)
    except BaseException:
        check_db("after interrupted v3c cap check")
        raise


@dataclass
class TaskState:
    terminal: list = field(default_factory=list)
    retry: int = 0
    pending: dict | None = None

    def expected(self, job):
        return old.identity(job, ARMS[len(self.terminal)], self.retry + 1)

    def result(self, entry):
        self.pending = None
        if entry["status"] == "invalid" and entry["attempt"] == 1:
            self.retry = 1
        else:
            self.terminal.append(entry)
            self.retry = 0


@dataclass
class Ledger:
    tasks: dict
    counts: dict = field(default_factory=lambda: {arm: Counter() for arm in ARMS})
    seconds: float = 0.0
    paired: int = 0

    def start(self, task, entry):
        task.pending = entry
        self.counts[entry["arm"]]["requests"] += 1

    def result(self, task, entry):
        task.result(entry)
        self.seconds += entry["wall_seconds"]
        counts = self.counts[entry["arm"]]
        counts[entry["status"]] += 1
        if not task.retry:
            counts["terminal"] += 1
            counts["fallback"] += entry["status"] != "valid"
            self.paired += len(task.terminal) == len(ARMS)


def replay(jobs, cfg):
    entries = iter(records(ATTEMPTS))
    header = next(entries, {})
    if header.get("config") != cfg or header.get("kind") != "header":
        raise ValueError("v3c journal differs from its freeze")
    by_id = {j.row["task_id"]: j for j in jobs}
    ledger = Ledger({key: TaskState() for key in by_id})
    for entry in entries:
        key = entry["task_id"]
        task = ledger.tasks[key]
        job = by_id[key]
        if len(task.terminal) == len(ARMS) or any(entry.get(k) != v for k, v in task.expected(job).items()):
            raise ValueError("v3c journal violates per-task arm order or prompt identity")
        if entry["kind"] == "start" and task.pending is None:
            ledger.start(task, entry)
        elif entry["kind"] == "result" and task.pending is not None:
            if entry["status"] not in ("valid", "invalid", "length", "abnormal"):
                raise ValueError("unexpected v3c result")
            if entry["status"] == "valid" and checked_probability(
                {"model": MODEL, "done": True}, entry
            ) != entry["p"]:
                raise ValueError("v3c validation does not match recorded reply")
            if old.apply_score(job, entry.copy()) != entry:
                raise ValueError("v3c journal loss does not match the registered truth")
            ledger.result(task, entry)
        else:
            raise ValueError("v3c journal start/result mismatch")
    return ledger


def progress(ledger, initial_seconds):
    per_pair = ledger.seconds / ledger.paired / SLOTS if ledger.paired else initial_seconds
    seconds = (TASKS - ledger.paired) * per_pair
    atomic_json(PROGRESS, {
        "scope": SCOPE, "pid": os.getpid(), "tasks_done": ledger.paired, "tasks_total": TASKS, "slots": SLOTS,
        "per_arm": {arm: {k: ledger.counts[arm][k] for k in ("requests", "valid", "length", "fallback")} for arm in ARMS},
        "eta_seconds": round(seconds), "eta_utc": (utc_now() + timedelta(seconds=seconds)).isoformat(),
        "updated_utc": utc_now().isoformat(),
    }, overwrite=True)
    print(f"Completed {ledger.paired}/{TASKS} paired tasks.", flush=True)


def run(cfg, resume):
    checked = json.loads(CHECK.read_text(encoding="utf-8"))
    if checked["config"] != cfg or len(checked["rows"]) != 10 or checked["length"] > 2:
        raise ValueError("v3c cap check did not qualify for cohort launch")
    initial = checked["seconds_per_task_two_slots"] * 2
    before = check_db("before v3c cohort")
    try:
        check_server()
        jobs = [j for j, _ in schedule(cohort_jobs(), ("P",))]
        counter = thinking_counter()
        if resume:
            repair_torn_tail(ATTEMPTS)
        else:
            if PROGRESS.exists():
                raise FileExistsError(PROGRESS)
            with ATTEMPTS.open("xb") as log:
                append_record(log, {"scope": SCOPE, "kind": "header", "config": cfg, "at": utc_now().isoformat()})
        ledger = replay(jobs, cfg)
        mutex = threading.Lock()
        with ATTEMPTS.open("ab") as log:
            for job in jobs:
                task = ledger.tasks[job.row["task_id"]]
                if task.pending is not None:
                    entry = old.apply_score(job, {**task.expected(job), "kind": "result", "status": "abnormal",
                                                  "wall_seconds": 0, "error": "worker interrupted", "thinking": None})
                    append_record(log, entry)
                    ledger.result(task, entry)
            progress(ledger, initial)

            def task_worker(job):
                task = ledger.tasks[job.row["task_id"]]
                while len(task.terminal) < len(ARMS):
                    keys = task.expected(job)
                    start = {**keys, "kind": "start", "at": utc_now().isoformat()}
                    with mutex:
                        append_record(log, start)
                        ledger.start(task, start)
                    reply = infer(job, keys["arm"], counter, cfg)
                    result = old.apply_score(job, {**keys, "kind": "result", **reply})
                    with mutex:
                        n = ledger.paired
                        append_record(log, result)
                        ledger.result(task, result)
                        if ledger.paired > n and (ledger.paired % 25 == 0 or ledger.paired == TASKS):
                            progress(ledger, initial)

            pending = iter(j for j in jobs if len(ledger.tasks[j.row["task_id"]].terminal) < len(ARMS))
            with ThreadPoolExecutor(max_workers=SLOTS) as pool:
                futures = {pool.submit(task_worker, job) for job in (next(pending, None) for _ in range(SLOTS)) if job}
                while futures:
                    finished, futures = wait(futures, return_when=FIRST_COMPLETED)
                    for task in finished:
                        task.result()
                        if (job := next(pending, None)) is not None:
                            futures.add(pool.submit(task_worker, job))
        check_server()
    finally:
        after = check_db("after v3c cohort")
    atomic_json(DONE, {"scope": SCOPE, "pid": os.getpid(), "config": cfg, "tasks": ledger.paired,
                       "counts": ledger.counts, "wall_seconds": ledger.seconds,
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
