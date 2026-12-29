"""Run the post-hoc anchor arms using the original frozen Qwen cohort."""

from __future__ import annotations

import csv
import http.client
import json
import math
import subprocess
import time

from implied.forecaster.reward import kl

from .baselines import OUT, ROOT, SEED, check_db, sha256
from .full_run import ATTEMPTS, DIGEST, RUN, TASKS, messages_for, prepare, prompt_hash, verify_model
from .smoke import MODEL, OPTIONS, SCHEMA, make_prompt, ollama, validate

SCOPE = "EXPLORATORY / POST-HOC; the frozen NO-GO stands"
PROMPT_VERSION = "signal-forecast-v2-anchor"
REFERENCE = (
    "Reference point: across many prediction markets of this kind, the typical price seven days later is about "
    "{b:.2f} ({b_pct:.0f}%). Most markets in this group end up near that level unless there is specific evidence "
    "otherwise. Start from {b:.2f} and adjust only as far as the evidence below justifies."
)
ARMS = ("A0", "A")
FREEZE = "docs/build/SIGNAL_ANCHOR_FREEZE.md"
FROZEN_RESULT = "5651e18ac0205aecf98ad79e2a25d4b77baf2c66"
FROZEN_TASKS = OUT / "per_task_qwen3_8b.csv"
FROZEN_STATS = OUT / "run_qwen3_8b.json"
ATTEMPT_LOG = RUN / "run_qwen3_8b_anchor_attempts.jsonl"
MANIFEST = RUN / "run_qwen3_8b_anchor_manifest.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def freeze_commit():
    commit = git("log", "-1", "--format=%H", "--", FREEZE)
    if not commit or git("diff-tree", "--no-commit-id", "--name-only", "-r", commit) != FREEZE:
        raise ValueError("the anchor freeze must be committed by itself before running")
    if git("diff", commit, "--", FREEZE):
        raise ValueError("the anchor freeze differs from its committed version")
    return commit


def prepare_anchor():
    relative = [str(p.relative_to(ROOT).as_posix()) for p in (FROZEN_TASKS, FROZEN_STATS)]
    if git("diff", FROZEN_RESULT, "--", *relative):
        raise ValueError("the frozen Qwen result files differ from the results commit")
    report = json.loads(FROZEN_STATS.read_text(encoding="utf-8"))
    if sha256(FROZEN_TASKS) != report["per_task_sha256"]:
        raise ValueError("frozen Qwen per-task file does not match its result manifest")
    with FROZEN_TASKS.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    jobs = prepare()
    if len(jobs) != TASKS or len(rows) != TASKS:
        raise ValueError("anchor cohort differs from the frozen Qwen run")
    for job, row in zip(jobs, rows):
        if any(row[k] != value for k, value in job.row.items()):
            raise ValueError(f"mismatched frozen baseline row for {job.row['task_id']}")
        for pred, loss in (("p_C", "kl_C"), ("p_M", "kl_M"), ("p_v12_clues", "kl_v12_clues"), ("p_base", "kl_base")):
            if not math.isclose(kl(job.truth, float(row[pred])), float(row[loss]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"mismatched frozen loss {loss} for {row['task_id']}")
    return jobs, rows


def anchored_messages(job, arm):
    base = float(job.row["p_base"])
    outside_view = REFERENCE.format(b=base, b_pct=100 * base)
    details = make_prompt(job.question, job.row["as_of"], job.clues if arm == "A" else None)
    return messages_for(f"{outside_view}\n\n{details}")


def attempt_metadata(job, arm, messages):
    return {
        "scope": SCOPE, "task_id": job.row["task_id"], "as_of": job.row["as_of"], "arm": arm,
        "model": MODEL, "digest": DIGEST, "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_hash(messages),
        "seed": SEED, "temperature": OPTIONS["temperature"], "thinking": False,
    }


def run_arm(job, arm, log):
    messages = anchored_messages(job, arm)
    metadata = attempt_metadata(job, arm, messages)
    for attempt in range(1, ATTEMPTS + 1):
        started = time.perf_counter()
        record = {**metadata, "attempt": attempt, "raw_reply": None}
        try:
            reply = ollama("/api/chat", {"model": MODEL, "messages": messages, "format": SCHEMA,
                                         "stream": False, "think": False, "options": OPTIONS})
            record.update(raw_reply=reply["message"]["content"], input_tokens=reply.get("prompt_eval_count"),
                          output_tokens=reply.get("eval_count"), load_seconds=reply.get("load_duration", 0) / 1e9)
            if reply.get("done_reason") != "stop" or reply.get("model") != MODEL:
                raise ValueError("unexpected model or completion status")
            p = validate(record["raw_reply"])
            record.update(valid=True, used_base_rate=False, p=p, kl=kl(job.truth, p))
        except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
            record.update(valid=False, used_base_rate=False, error=str(exc))
            if attempt == ATTEMPTS:
                p = float(job.row["p_base"])
                record.update(used_base_rate=True, p=p, kl=kl(job.truth, p))
        record["wall_seconds"] = time.perf_counter() - started
        log.write(json.dumps(record, ensure_ascii=False) + "\n")
        log.flush()
        if record["valid"]:
            break
    return attempt


def main():
    print(SCOPE, flush=True)
    frozen = freeze_commit()
    before = check_db("before anchor run")
    started = time.perf_counter()
    try:
        verify_model()
        jobs, _ = prepare_anchor()
        if MANIFEST.exists():
            raise FileExistsError(MANIFEST)
        requests = 0
        with ATTEMPT_LOG.open("x", encoding="utf-8", newline="\n") as log:
            for index, job in enumerate(jobs, start=1):
                for arm in ARMS:
                    requests += run_arm(job, arm, log)
                if index % 100 == 0 or index == len(jobs):
                    print(f"Processed {index}/{len(jobs)} tasks ({requests} requests).", flush=True)
        verify_model()
    finally:
        after = check_db("after anchor run")
    manifest = {
        "scope": SCOPE, "freeze_commit": frozen, "frozen_results_commit": FROZEN_RESULT, "model": MODEL,
        "digest": DIGEST, "prompt_version": PROMPT_VERSION, "options": OPTIONS, "thinking": False,
        "tasks": len(jobs), "events": len({job.row["event"] for job in jobs}),
        "model_arms": len(ARMS) * len(jobs), "requests": requests, "wall_seconds": time.perf_counter() - started,
        "pm_db_sha256": {"before": before, "after": after}, "attempt_log_sha256": sha256(ATTEMPT_LOG),
        "frozen_per_task_sha256": sha256(FROZEN_TASKS), "frozen_stats_sha256": sha256(FROZEN_STATS),
    }
    with MANIFEST.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
