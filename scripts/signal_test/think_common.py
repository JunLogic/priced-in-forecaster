"""Inputs and frozen prompt construction for the local thinking experiment."""

from __future__ import annotations

import csv
import json
import math
import random
import subprocess
from dataclasses import replace

from implied.forecaster.reward import kl
from implied.forecaster.tasks import build_context

from .anchor import FROZEN_TASKS as ORIGINAL_TASKS, REFERENCE as ANCHOR, SCOPE, prepare_anchor
from .baselines import K, OUT, ROOT, SEED, load_train, open_world, sha256
from .full_run import CUTOFF, DIGEST, RUN, TASKS, Job, messages_for
from .smoke import MODEL, SCHEMA, make_prompt, ollama, validate

PROMPT_VERSION = "signal-forecast-v3-commit"
REFERENCE = (
    "Reference point: across many prediction markets of this kind, the typical price seven days later is about "
    "{b:.2f} ({b_pct:.0f}%). Treat this only as a starting point, not as the answer. Think about what the related "
    "markets below imply for this question: which point to a higher price, which to a lower one, and how strongly. "
    "Then commit to your own specific estimate. Moving away from {b:.2f} is expected whenever the evidence leans "
    "one way; stay at {b:.2f} only if the evidence is genuinely neutral or absent."
)
FREEZE = "docs/build/SIGNAL_THINK_FREEZE.md"
ANCHOR_COMMIT = "f83b36a16af5a6ff24a01389d63381d13a887280"
ANCHOR_TASKS = OUT / "per_task_qwen3_8b_anchor.csv"
ANCHOR_STATS = OUT / "run_qwen3_8b_anchor.json"
TIMING = OUT / "think_timing_probe.json"
ATTEMPT_LOG = RUN / "run_qwen3_8b_think_attempts.jsonl"
RUN_LOG = RUN / "run_qwen3_8b_think.log"
PROGRESS = ROOT.parent / "signal_think_progress.json"
DONE = ROOT.parent / "signal_think_done.json"
TOKENIZER = (ROOT.parent / "hf-cache" / "hub" / "models--Qwen--Qwen3-1.7B" / "snapshots"
             / "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e" / "tokenizer.json")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def messages(job, arm):
    base = float(job.row["p_base"])
    reference = ANCHOR if arm == "T" else REFERENCE
    block = reference.format(b=base, b_pct=base * 100)
    details = make_prompt(job.question, job.row["as_of"], None if arm == "P0" else job.clues)
    return messages_for(f"{block}\n\n{details}")


def options(cap):
    return {"seed": SEED, "temperature": 0, "num_predict": cap, "num_ctx": 4096}


def request(messages, cap):
    return ollama("/api/chat", {"model": MODEL, "messages": messages, "format": SCHEMA,
                                "stream": False, "think": True, "options": options(cap)})


def response_fields(reply, count_thinking):
    content = reply["message"]["content"]
    thinking = reply["message"].get("thinking", "")
    return {"raw_reply": content, "thinking": thinking, "thinking_tokens": count_thinking(thinking),
            "eval_count": reply.get("eval_count"), "prompt_eval_count": reply.get("prompt_eval_count"),
            "eval_seconds": reply.get("eval_duration", 0) / 1e9, "done_reason": reply.get("done_reason")}


def checked_probability(reply, fields):
    if reply.get("model") != MODEL or reply.get("done") is not True:
        raise ValueError("unexpected model or incomplete response")
    # Ollama strips the separate reasoning channel from message.content.
    return validate(fields["raw_reply"])


def thinking_counter():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def probe_jobs():
    path = OUT / "per_task.csv"
    stats = json.loads((OUT / "baselines.json").read_text(encoding="utf-8"))
    if sha256(path) != stats["per_task_sha256"]:
        raise ValueError("per-task data differs from the verified baseline")
    with path.open(encoding="utf-8", newline="") as source:
        rows = sorted((r for r in csv.DictReader(source) if r["as_of"] < CUTOFF), key=lambda r: r["task_id"])
    if len(rows) != 214:
        raise ValueError("the pre-cohort timing pool must have 214 train tasks")
    tasks = {t.task_id: t for t in load_train(allow_excluded=True)}  # scoring only (D-56)
    world = open_world()
    try:
        jobs = []
        for row in random.Random(SEED).sample(rows, 10):
            task = tasks[row["task_id"]]
            context = build_context(world, task, k=K)
            if context.as_of != row["as_of"] or task.target_visible:
                raise ValueError(f"timing-cohort context mismatch for {task.task_id}")
            candidates = {c.market_id: c for c in context.candidates}
            clues = [{"question": candidates[mid].title, "price": candidates[mid].price, "strength": strength}
                     for mid, strength in json.loads(row["clues"])]
            jobs.append(Job(row, context.target_title, None, clues))
        return jobs
    finally:
        world.store.conn.close()


def cohort_jobs():
    relative = [p.relative_to(ROOT).as_posix() for p in (ANCHOR_TASKS, ANCHOR_STATS)]
    if git("diff", ANCHOR_COMMIT, "--", *relative):
        raise ValueError("anchor inputs differ from their committed results")
    summary = json.loads(ANCHOR_STATS.read_text(encoding="utf-8"))
    if sha256(ANCHOR_TASKS) != summary["per_task_sha256"]:
        raise ValueError("anchor task data differs from its result manifest")
    with ANCHOR_TASKS.open(encoding="utf-8", newline="") as src:
        anchor = {r["task_id"]: r for r in csv.DictReader(src)}
    jobs, frozen_rows = prepare_anchor()
    if len(anchor) != TASKS or set(anchor) != {j.row["task_id"] for j in jobs}:
        raise ValueError("anchor inputs differ from the frozen thinking cohort")
    out = []
    for job, original in zip(jobs, frozen_rows):
        prior = anchor[job.row["task_id"]]
        keys = ("event", "as_of", "stratum", "n_clues", "p_base", "kl_base", "kl_v12_clues", "kl_C")
        if any(prior[k] != original[k] for k in keys):
            raise ValueError(f"mismatched previous results for {job.row['task_id']}")
        extra = {k: prior[k] for k in ("p_A", "kl_A", "p_A0", "kl_A0")}
        for arm in ("A", "A0"):
            if not math.isclose(kl(job.truth, float(extra[f"p_{arm}"])), float(extra[f"kl_{arm}"]), abs_tol=1e-12):
                raise ValueError(f"anchor KL mismatch for {job.row['task_id']} {arm}")
        out.append(replace(job, row={**original, **extra}))
    return out
