"""Run the frozen local Qwen experiment once, with an exclusive attempt log."""

from __future__ import annotations

import csv
import hashlib
import http.client
import json
import subprocess
import time
from dataclasses import dataclass

import numpy as np

from implied.forecaster.reward import kl
from implied.forecaster.tasks import build_context

from .baselines import K, OUT, ROOT, SEED, check_db, load_train, open_world, sha256
from .smoke import MODEL, OPTIONS, PROMPT_VERSION, SCHEMA, SYSTEM, make_prompt, ollama, validate

DIGEST = "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"
CUTOFF = "2026-01-01"
TASKS, EVENTS, SHUFFLE_TASKS = 1237, 189, 1136
ATTEMPTS = 2
RUN = ROOT / "runs" / "signal_test"
ATTEMPT_LOG = RUN / "run_qwen3_8b_attempts.jsonl"
MANIFEST = RUN / "run_qwen3_8b_manifest.json"
FREEZE = "docs/build/SIGNAL_TEST_FREEZE.md"


@dataclass(frozen=True)
class Job:
    row: dict
    question: str
    truth: float
    clues: list[dict]


def freeze_commit():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    commit = git("log", "-1", "--format=%H", "--", FREEZE)
    if not commit or git("diff-tree", "--no-commit-id", "--name-only", "-r", commit) != FREEZE:
        raise ValueError("the freeze must be committed on its own before running")
    if git("diff", commit, "--", FREEZE):
        raise ValueError("the freeze document differs from its committed version")
    return commit


def prepare():
    baseline_file = OUT / "per_task.csv"
    report = json.loads((OUT / "baselines.json").read_text(encoding="utf-8"))
    if sha256(baseline_file) != report["per_task_sha256"]:
        raise ValueError("per-task file does not match the baseline report")
    with baseline_file.open(encoding="utf-8", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["as_of"] >= CUTOFF]
    if len({r["task_id"] for r in rows}) != TASKS or len(rows) != TASKS or len({r["event"] for r in rows}) != EVENTS:
        raise ValueError("inclusive cohort differs from the verified freeze")
    if sum(int(r["n_clues"]) >= 2 for r in rows) != SHUFFLE_TASKS:
        raise ValueError("shuffle cohort differs from the verified baseline membership")
    smoke = json.loads((OUT / "smoke.json").read_text(encoding="utf-8"))
    if not {r["task_id"] for r in smoke["attempts"]} <= {r["task_id"] for r in rows}:
        raise ValueError("cohort omits a smoke task")
    if (smoke["model"], smoke["digest"], smoke["prompt_version"], smoke["options"]) != (
        MODEL, DIGEST, PROMPT_VERSION, OPTIONS
    ) or smoke["thinking"] is not False:
        raise ValueError("runner configuration differs from the smoke and freeze")

    tasks = {t.task_id: t for t in load_train(allow_excluded=True)}  # scoring only (D-56)
    world = open_world()
    try:
        jobs = []
        for row in rows:
            task = tasks[row["task_id"]]
            context = build_context(world, task, k=K)
            if (context.as_of, task.target_id, task.stratum, task.mode) != (
                row["as_of"], row["target_id"], row["stratum"], "masked"
            ) or task.truth is None:
                raise ValueError(f"baseline metadata mismatch for {task.task_id}")
            candidates = {c.market_id: c for c in context.candidates}
            membership = json.loads(row["clues"])
            if len(membership) != int(row["n_clues"]):
                raise ValueError(f"clue count mismatch for {task.task_id}")
            clues = [{"question": candidates[mid].title, "price": candidates[mid].price, "strength": strength}
                     for mid, strength in membership]
            jobs.append(Job(row, context.target_title, task.truth, clues))
    finally:
        world.store.conn.close()
    return jobs


def shuffled_clues(clues, rng):
    order = rng.permutation(len(clues))
    return [{**clue, "price": clues[j]["price"]} for clue, j in zip(clues, order)]


def prompts(job, rng):
    as_of = job.row["as_of"]
    yield "M", make_prompt(job.question, as_of)
    yield "C", make_prompt(job.question, as_of, job.clues)
    if len(job.clues) >= 2:
        yield "S", make_prompt(job.question, as_of, shuffled_clues(job.clues, rng))


def messages_for(user_prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt}]


def prompt_hash(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()


def run_arm(job, arm, user_prompt, log, digest):
    messages = messages_for(user_prompt)
    digest_of_prompt = prompt_hash(messages)
    for attempt in range(1, ATTEMPTS + 1):
        started = time.perf_counter()
        record = {
            "task_id": job.row["task_id"], "as_of": job.row["as_of"], "arm": arm, "attempt": attempt,
            "model": MODEL, "digest": digest, "prompt_version": PROMPT_VERSION, "prompt_sha256": digest_of_prompt,
            "seed": SEED, "temperature": OPTIONS["temperature"], "thinking": False, "raw_reply": None,
        }
        try:
            reply = ollama("/api/chat", {"model": MODEL, "messages": messages, "format": SCHEMA,
                                         "stream": False, "think": False, "options": OPTIONS})
            record.update(raw_reply=reply["message"]["content"], input_tokens=reply.get("prompt_eval_count"),
                          output_tokens=reply.get("eval_count"), load_seconds=reply.get("load_duration", 0) / 1e9)
            if reply.get("done_reason") != "stop" or reply.get("model") != MODEL:
                raise ValueError("unexpected model or completion status")
            prediction = validate(record["raw_reply"])
            record.update(valid=True, used_base_rate=False, p=prediction, kl=kl(job.truth, prediction))
        except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
            record.update(valid=False, used_base_rate=False, error=str(exc))
            if attempt == ATTEMPTS:
                prediction = float(job.row["p_base"])
                record.update(used_base_rate=True, p=prediction, kl=kl(job.truth, prediction))
        record["wall_seconds"] = time.perf_counter() - started
        log.write(json.dumps(record, ensure_ascii=False) + "\n")
        log.flush()
        if record["valid"]:
            break
    return attempt


def verify_model():
    digest = next((m["digest"] for m in ollama("/api/tags")["models"] if m["name"] == MODEL), None)
    if digest != DIGEST:
        raise ValueError(f"expected {MODEL} digest {DIGEST}, Ollama reports {digest}")
    return digest


def main():
    frozen = freeze_commit()
    before = check_db("before full run")
    started = time.perf_counter()
    try:
        digest = verify_model()
        jobs = prepare()
        RUN.mkdir(parents=True, exist_ok=True)
        if MANIFEST.exists():
            raise FileExistsError(MANIFEST)
        rng = np.random.default_rng(SEED)
        requests = 0
        # A prior attempt log is never opened for writing or overwritten.
        with ATTEMPT_LOG.open("x", encoding="utf-8", newline="\n") as log:
            for index, job in enumerate(jobs, start=1):
                for arm, prompt in prompts(job, rng):
                    requests += run_arm(job, arm, prompt, log, digest)
                if index % 100 == 0 or index == len(jobs):
                    print(f"Processed {index}/{len(jobs)} tasks ({requests} requests).", flush=True)
        verify_model()
    finally:
        after = check_db("after full run")
    manifest = {
        "freeze_commit": frozen, "model": MODEL, "digest": digest, "prompt_version": PROMPT_VERSION,
        "options": OPTIONS, "tasks": TASKS, "events": EVENTS, "model_arms": 2 * TASKS + SHUFFLE_TASKS,
        "requests": requests, "wall_seconds": time.perf_counter() - started,
        "pm_db_sha256": {"before": before, "after": after}, "attempt_log_sha256": sha256(ATTEMPT_LOG),
    }
    with MANIFEST.open("x", encoding="utf-8", newline="\n") as dest:
        json.dump(manifest, dest, indent=2)
        dest.write("\n")


if __name__ == "__main__":
    main()
