"""The Haiku forecast worker of the Kalshi confirmation: HP and HP0 on the frozen cohort (D-64c).

    python -I run_forecast.py --dry-run     # a scripted model that returns the base rate; no model call, no truth
    python -I run_forecast.py               # the real run; refuses without the committed freeze (see below)

Detached, resumable (rerun to continue), own lock, attempt log ``runs/signal_confirm/haiku_attempts.jsonl``, progress
``E:\\priced-in-pc\\signal_confirm_progress.json``, done marker ``E:\\priced-in-pc\\signal_confirm_done.json``. A usage
limit is slept out for 30 minutes and the call repeated. Predictions are written to
``runs/signal_confirm/predictions.json`` and hashed into the done marker before any truth exists in this process.

The real run needs ``docs/build/SIGNAL_CONFIRM_FREEZE.md`` committed on its own and unchanged, and the smoke result
(``eval/signal_confirm/smoke.json``). Neither exists yet: PR 6 builds the worker and makes no model call.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE / "labels")]

import label_engine as eng  # noqa: E402  (Lock, keep_awake, estimate)

from implied.confirm import frozen, plan, runner  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
CONFIRM = ROOT / "eval" / "signal_confirm"
RUNS = ROOT / "runs" / "signal_confirm"
KALSHI_DB, PM_DB = WORK / "kalshi.db", WORK / "pm.db"
DB_SHA256 = {PM_DB: "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5",
             KALSHI_DB: "552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106"}
PROGRESS, DONE = WORK / "signal_confirm_progress.json", WORK / "signal_confirm_done.json"
JOURNAL, PREDICTIONS = RUNS / "haiku_attempts.jsonl", RUNS / "predictions.json"
LOCK, LOG = RUNS / "worker.lock", RUNS / "worker.log"
FREEZE = "docs/build/SIGNAL_CONFIRM_FREEZE.md"
SMOKE = CONFIRM / "smoke.json"
OLD_JOURNAL = WORK / "priced-in-signal" / "runs" / "signal_test" / "run_haiku_attempts.jsonl"
TOKEN_LIMIT = 100_000  # estimated input tokens of one call, as the labelling runner
RATIO_LABELS, RATIO_ENGLISH = 0.4213480764175662, 0.30  # tokens per character: the labels-v1 fit, and a plain-text figure
CLI_OVERHEAD = 681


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


def git(*args) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def freeze_commit() -> str:
    commit = git("log", "-1", "--format=%H", "--", FREEZE)
    if not commit or git("diff-tree", "--no-commit-id", "--name-only", "-r", commit) != FREEZE:
        raise runner.Stop(3, f"{FREEZE} must be committed on its own before the run")
    if git("diff", commit, "--", FREEZE):
        raise runner.Stop(3, f"{FREEZE} differs from its freeze commit")
    return commit


def inputs():
    cohort = json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))
    if sha256(CONFIRM / "tasks.json") != cohort["tasks_sha256"]:
        raise runner.Stop(3, "tasks.json does not match cohort.json")
    rows, b = plan.load_inputs(CONFIRM / "contexts.json", CONFIRM / "b_fit.json")
    contexts = json.loads((CONFIRM / "contexts.json").read_text(encoding="utf-8"))
    if contexts["tasks_sha256"] != cohort["tasks_sha256"]:
        raise runner.Stop(3, "contexts.json was built from other tasks")
    if set(rows) != {r["task_id"] for r in json.loads((CONFIRM / "tasks.json").read_text(encoding="utf-8"))["tasks"]}:
        raise runner.Stop(3, "contexts.json and tasks.json hold different tasks")
    return rows, b, {"contexts_sha256": sha256(CONFIRM / "contexts.json"), "b_fit_sha256": sha256(CONFIRM / "b_fit.json"),
                     "tasks_sha256": cohort["tasks_sha256"], "cohort_sha256": sha256(CONFIRM / "cohort.json")}


def config(hashes: dict, commit: str, schedule: list) -> dict:
    return {**hashes, "freeze_commit": commit, "model": frozen.MODEL, "effort": frozen.EFFORT, "batch_seed": plan.BATCH_SEED,
            "prompt_version": frozen.PROMPT_VERSION, "arms": list(frozen.ARMS), "batch": frozen.BATCH,
            "calls_planned": len(schedule), "command": frozen.command("claude.exe")}


class ScriptedBaseRate:
    """A stand-in for the model: answers every key with the reference value printed in its own message."""

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt: str) -> dict:
        self.calls += 1
        parts = re.split(r"\n\n(?=k\d\d\n)", prompt)
        out = {}
        for part in parts[1:]:
            key = part[:3]
            b = float(re.search(r"is about (\d\.\d\d) \(", part)[1])
            out[key] = min(max(b, 0.01), 0.99)
        return {"status": "reply", "raw_reply": json.dumps(out), "wall_seconds": 0.0, "tokens": {}}


def old_run_tokens() -> dict | None:
    """Per-call token means of the Polymarket Haiku run (tokens and wall time only; nothing else is read)."""
    if not OLD_JOURNAL.exists():
        return None
    results = [r for r in runner.read_records(OLD_JOURNAL) if r.get("kind") == "result" and r.get("status") == "reply"]
    if not results:
        return None
    def mean(key):
        vals = [(r.get("tokens") or {}).get(key) or 0 for r in results]
        return sum(vals) / len(vals)
    return {"calls": len(results), "input": mean("input") + mean("cache_write") + mean("cache_read"),
            "output": mean("output"), "thinking": mean("thinking"),
            "wall_seconds": statistics.mean(r.get("wall_seconds") or 0 for r in results)}


def dry_run() -> int:
    """Every task gets a valid prompt under the token limit; calls, prompt sizes and the token estimate for the real
    run. Writes to a scratch folder; calls no model; reads no truth."""
    check_dbs("before the dry run")
    rows, b, hashes = inputs()
    schedule, messages, base, conflicts = plan.build(rows, b)
    texts = plan.prompts_of(schedule, messages)
    scratch = RUNS / "dry_run"
    for f in scratch.glob("*"):
        f.unlink()
    llm = ScriptedBaseRate()
    r = runner.Runner(schedule, messages, base, llm, journal=scratch / "attempts.jsonl",
                      progress=scratch / "progress.json", done=scratch / "done.json",
                      predictions=scratch / "predictions.json", config=config(hashes, "dry-run", schedule),
                      sleep=lambda s: None, say=lambda *a: None)
    marker = r.run()
    preds = json.loads((scratch / "predictions.json").read_text(encoding="utf-8"))["arms"]
    ids = set(rows)
    problems = []
    for arm in frozen.ARMS:
        if set(preds[arm]) != ids:
            problems.append(f"{arm}: predictions do not cover the tasks")
        bad = [t for t, v in preds[arm].items() if v["fallback"] or abs(v["p"] - round(base[t], 2)) > 1e-9]
        if bad:
            problems.append(f"{arm}: {len(bad)} tasks did not get a valid scripted answer")
    chars = [len(t) for _, t in texts]
    est = {name: [c * ratio + CLI_OVERHEAD for c in chars] for name, ratio in
           (("english_0.30", RATIO_ENGLISH), ("labels_0.42", RATIO_LABELS))}
    over = [i for i, v in enumerate(est["labels_0.42"]) if v > TOKEN_LIMIT]
    if over:
        problems.append(f"{len(over)} calls would exceed {TOKEN_LIMIT} estimated tokens")
    per_arm = {a: [len(ids_) for arm, ids_ in schedule if arm == a] for a in frozen.ARMS}
    solo = {a: sum(1 for arm, ids_ in schedule if arm == a and len(ids_) == 1 and len(ids) > 1) for a in frozen.ARMS}
    sizes = {a: {"calls": len(v), "calls_of_20": v.count(20), "smaller_calls": len([x for x in v if x < 20]),
                 "single_task_calls": solo[a], "tasks": sum(v)} for a, v in per_arm.items()}
    clue_counts = [len(rw["clues"]) for rw in rows.values()]
    task_chars = {a: [len(messages[a, t]) for t in rows] for a in frozen.ARMS}
    quant = lambda xs, q: sorted(xs)[min(len(xs) - 1, int(q * len(xs)))]  # noqa: E731
    old = old_run_tokens()
    calls = len(schedule)
    report = {
        "tasks": len(rows), "events": len({rw["event"] for rw in rows.values()}), "calls_planned": calls,
        "per_arm": sizes, "problems": problems, "scripted_calls": llm.calls,
        "conflicts": {a: {"tasks_with_a_conflict": sum(bool(v) for v in c.values()),
                          "conflict_pairs": sum(map(len, c.values())) // 2} for a, c in conflicts.items()},
        "prompt_chars_per_call": {"min": min(chars), "median": statistics.median(chars), "p90": quant(chars, 0.9),
                                  "max": max(chars)},
        "prompt_tokens_estimate_per_call": {name: {"median": round(statistics.median(v)), "p90": round(quant(v, 0.9)),
                                                   "max": round(max(v))} for name, v in est.items()},
        "message_chars_per_task": {a: {"median": statistics.median(v), "max": max(v)} for a, v in task_chars.items()},
        "clues_per_task": {"mean": round(statistics.mean(clue_counts), 2), "max": max(clue_counts),
                           "zero": clue_counts.count(0)},
        "token_limit": TOKEN_LIMIT, "calls_over_limit": len(over),
        "first_pass_input_tokens_estimate": {k: round(sum(v)) for k, v in est.items()},
        "polymarket_haiku_run_per_call_tokens": old,
    }
    if old:
        report["claude_token_estimate_real_run"] = {
            "basis": "input: this run's first-pass prompt estimate (range over two chars-per-token ratios; a re-ask adds "
                     "only the missing keys); output (thinking included) and thinking: the Polymarket run's per-call "
                     "mean x calls",
            "input_tokens_range": [round(sum(est["english_0.30"])), round(sum(est["labels_0.42"]))],
            "output_tokens_thinking_included": round(old["output"] * calls),
            "of_which_thinking_tokens": round(old["thinking"] * calls),
            "wall_hours_if_like_polymarket_run": round(old["wall_seconds"] * calls / 3600, 2),
            "calls_with_one_reask_each_worst_case": 2 * calls}
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / "dry_run_report.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    check_dbs("after the dry run")
    print(json.dumps(report, indent=1))
    return 1 if problems else 0


def run_real() -> int:
    if DONE.exists():
        say(f"{DONE} exists: nothing to do")
        return 0
    try:
        with eng.Lock(str(LOCK)):
            eng.keep_awake()
            say(f"worker start, pid {os.getpid()}")
            commit = freeze_commit()
            if not SMOKE.exists():
                raise runner.Stop(3, f"no smoke result at {SMOKE}")
            check_dbs("before")
            rows, b, hashes = inputs()
            schedule, messages, base, _ = plan.build(rows, b)
            cfg = config(hashes, commit, schedule)
            llm = runner.CliCaller(RUNS)
            r = runner.Runner(schedule, messages, base, llm, journal=JOURNAL, progress=PROGRESS, done=DONE,
                              predictions=PREDICTIONS, config=cfg, say=say,
                              finish_hook=lambda: {"db_sha256_checked_before_and_after": {p.name: h for p, h in DB_SHA256.items()}})
            marker = r.run()
            check_dbs("after")
            say(f"finished: {marker['counts']}, done marker {DONE}")
        return 0
    except runner.Stop as s:
        say(f"stopped (exit {s.code}): {s.reason}")
        return s.code
    except Exception as e:  # unattended: record the crash
        say(f"crashed: {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
        return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.dry_run:
        return dry_run()
    return run_real()


if __name__ == "__main__":
    sys.exit(main())
