"""Batch test: many targets per Codex call, same targets, rubric and effort (medium) as the unbatched runs.

    python scripts/label_bakeoff/run_batch.py luna10 luna50 terra10 terra50 terra50nr

Targets are shuffled once (seeded, same order for every variant) and cut into calls; replies are keyed by pair_id.
The first call of each run uses Codex's plain mode, whose header must show the requested model and reasoning effort.
Later calls add ``--json`` (same flags otherwise), which reports input, cached, output and reasoning tokens.
A reply that is unparsable or misses pairs is retried once; pairs still missing then count as invalid. Resumable;
a usage-limit error stops the runner (exit 10).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_cli  # noqa: E402
from bake_common import RUN, SAMPLE, SEED, append_jsonl, read_json, read_jsonl  # noqa: E402
from prompts import build_batch_prompt, parse_batch  # noqa: E402

VARIANTS = {"luna10": ("luna", 10, True), "luna50": ("luna", 50, True), "terra10": ("terra", 10, True),
            "terra50": ("terra", 50, True), "terra50nr": ("terra", 50, False)}
run_cli.TIMEOUT = 1800


def chunks(sample: dict, size: int) -> list:
    order = np.random.default_rng(SEED).permutation(len(sample["targets"]))
    targets = [sample["targets"][i] for i in order]
    return [targets[i:i + size] for i in range(0, len(targets), size)]


def call_json(model: str, effort: str, prompt: str, cwd: str) -> dict:
    rc, out, err, wall = run_cli.run(run_cli.codex_command(model, effort) + ["--json", "-"], prompt, cwd)
    events = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    usage = next((e["usage"] for e in reversed(events) if e.get("type") == "turn.completed" and "usage" in e), None)
    items = [e["item"] for e in events if e.get("type") == "item.completed" and "item" in e]
    reply = next((i.get("text", "") for i in reversed(items) if i.get("type") == "agent_message"), "")
    rec = {"wall_s": round(wall, 2), "exit": rc, "mode": "json", "usage": usage,
           "tool_lines": sum(i.get("type") not in ("agent_message", "reasoning", "error") for i in items)}
    if rc != 0 or not reply.strip() or usage is None:
        errors = [i.get("message") for i in items if i.get("type") == "error"]
        errors += [json.dumps(e) for e in events if e.get("type") in ("error", "turn.failed")]
        msg = (" | ".join(str(e) for e in errors) + " " + err.replace(prompt.strip(), ""))[-1500:]
        return {**rec, "status": "limit" if run_cli.LIMIT.search(msg) else "error", "message": msg}
    return {**rec, "status": "reply", "reply": reply}


def call(variant: str, prompt: str, cwd: str, first: bool) -> dict:
    name, _, _ = VARIANTS[variant]
    _, model, effort = run_cli.MODELS[name]
    if first:
        rec = {**run_cli.call_codex(model, effort, prompt, cwd), "mode": "plain"}
    else:
        rec = call_json(model, effort, prompt, cwd)
    rec.update(variant=variant, model=model, effort=effort, prompt_chars=len(prompt),
               at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    return rec


def run_variant(variant: str, call_fn=call, run_dir: str = RUN, sample: dict | None = None) -> int:
    sample = sample or read_json(SAMPLE)
    _, size, reasons = VARIANTS[variant]
    path = os.path.join(run_dir, f"batch_{variant}.jsonl")
    by_target: dict = {}
    for p in sample["pairs"]:
        by_target.setdefault(p["target"], []).append(p)
    cwd = tempfile.mkdtemp(prefix=f"bake_{variant}_")
    first, errors = True, 0
    for n, chunk in enumerate(chunks(sample, size)):
        ids = [p["pair_id"] for t in chunk for p in by_target[t["key"]]]
        while True:
            mine = [r for r in read_jsonl(path) if r["batch"] == n]
            answered = [r for r in mine if r["status"] in ("ok", "malformed")]
            if any(r["status"] == "ok" for r in mine) or len(answered) >= 2:
                break
            rec = call_fn(variant, build_batch_prompt(chunk, by_target, reasons), cwd, first)
            rec.update(batch=n, pair_ids=ids)
            if rec["status"] == "reply":
                labels, problem = parse_batch(rec["reply"], ids, reasons)
                rec.update(status="ok" if not problem else "malformed", labels=labels, problem=problem)
            append_jsonl(path, rec)
            s = rec["status"]
            print(f"{variant} batch {n} ({len(ids)} pairs) {s} {rec.get('wall_s')}s {rec.get('header') or rec.get('usage')} "
                  f"{rec.get('problem', '')}", flush=True)
            if s == "limit":
                print(f"{variant}: USAGE LIMIT at batch {n}: {rec['message'][-300:]}", flush=True)
                return 10
            if s in ("wrong-header", "wrong-model"):
                print(f"{variant}: STOP, {rec['message']}", flush=True)
                return 3
            first = False
            errors = errors + 1 if s == "error" else 0
            if errors >= 3:
                print(f"{variant}: STOP after 3 consecutive errors: {rec['message'][-500:]}", flush=True)
                return 2
    return 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for v in sys.argv[1:]:
        rc = run_variant(v)
        if rc:
            sys.exit(rc)


if __name__ == "__main__":
    main()
