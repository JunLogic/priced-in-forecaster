"""Run the M1 memory probe: one batched Haiku call per set (60 questions), one re-ask for keys without a valid
answer, then 0.5. Detached and resumable, like the PR 5 labelling runner.

    python -I run_probe.py --plan   # sets, prompt sizes, call budget; calls no model
    python -I run_probe.py          # both sets; rerun to continue after a stop

The prompt shows the question text and its stated deadline, nothing else (no price, base rate, category, ticker or
outcome); keys are opaque (k01...). The CLI is the one of the frozen Haiku run (``--safe-mode``, no tools, no MCP,
no slash commands, no session, run from an empty directory with API keys and ``CLAUDE*``/``ANTHROPIC*`` variables
removed), model ``claude-haiku-5-5``, effort ``high``; only the system prompt differs, since the task does.

Progress ``E:\\priced-in-pc\\memory_probe_progress.json``; done marker ``E:\\priced-in-pc\\memory_probe_done.json``.
Attempt log, predictions, lock and console log: ``runs\\kalshi_confirm\\probe\\``. The runner opens neither
``kalshi.db`` nor ``pm.db``. A usage limit is slept out (30 minutes at a time).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "kalshi_confirm" / "labels"), str(ROOT / "src")]

import claude_cli  # noqa: E402
import label_engine as eng  # noqa: E402
from implied.eval import memory_probe as mp  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
CONFIRM = ROOT / "eval" / "signal_confirm"
SETS_FILE = CONFIRM / "memory_probe_sets.json"
RUNS = ROOT / "runs" / "kalshi_confirm" / "probe"
PROGRESS = WORK / "memory_probe_progress.json"
DONE = WORK / "memory_probe_done.json"
ATTEMPTS = RUNS / "attempts.jsonl"
PREDICTIONS = RUNS / "predictions.jsonl"
LOCK = RUNS / "probe.lock"
LOG = RUNS / "runner.log"
MODEL, EFFORT = claude_cli.MODEL, "high"
ORDER = ("post_cutoff", "positive_control")
LIMIT_SLEEP, LIMIT_WAIT_MAX, ERRORS_MAX = 1800, 72 * 3600, 12


def say(text: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
    if sys.stdout is not None:  # pythonw has no console
        print(line, flush=True)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def command() -> list:
    """The frozen Haiku CLI (scripts/signal_test/run_haiku.py), with this task's system prompt."""
    return [claude_cli.CLAUDE, "-p", "--model", MODEL, "--effort", EFFORT, "--output-format", "json", "--safe-mode",
            "--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
            "--system-prompt", mp.SYSTEM]


def call(prompt: str, cwd: str) -> dict:
    """One call. Same reply handling as ``claude_cli.call_claude``, with the probe's own command."""
    rc, out, err, wall = claude_cli.run(command(), prompt, cwd)
    rec = {"wall_s": round(wall, 2), "exit": rc}
    try:
        d = json.loads(out)
    except ValueError:
        msg = (out + "\n" + err)[-1500:]
        return claude_cli.classify({**rec, "status": "limit" if claude_cli.LIMIT.search(msg) else "error",
                                    "message": msg})
    u, used = d.get("usage") or {}, d.get("modelUsage") or {}
    rec.update(models_reported=sorted(used), num_turns=d.get("num_turns"), stop_reason=d.get("stop_reason"),
               tokens={"input": u.get("input_tokens", 0), "cache_write": u.get("cache_creation_input_tokens", 0),
                       "cache_read": u.get("cache_read_input_tokens", 0), "output": u.get("output_tokens", 0),
                       "reasoning": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)},
               denials=len(d.get("permission_denials") or []), model_usage=used.get(MODEL))
    reply = d.get("result") or ""
    if d.get("is_error") or rc != 0:
        msg = f"{d.get('api_error_status')} {d.get('subtype')} {reply} {err}"[-1500:]
        return claude_cli.classify({**rec, "status": "limit" if claude_cli.LIMIT.search(msg) else "error",
                                    "message": msg})
    if MODEL not in used:
        return {**rec, "status": "wrong-model", "message": f"asked {MODEL}, reported {sorted(used)}"}
    return {**rec, "status": "reply", "reply": reply}


def load_sets() -> dict:
    """{set name: {key: {id, question, deadline}}} with seeded opaque keys; the sets file is a recorded input."""
    body = json.loads(SETS_FILE.read_text(encoding="utf-8"))
    out = {}
    for n, name in enumerate(ORDER):
        rows = {r["id"]: r for r in body["sets"][name]}
        keys = mp.opaque_keys(list(rows), mp.SEED + n)
        out[name] = {k: {"id": mid, "question": rows[mid]["question"], "deadline": rows[mid]["deadline"]}
                     for k, mid in keys.items()}
    return out


def plan(sets: dict) -> dict:
    prompts = {n: mp.build_prompt(items) for n, items in sets.items()}
    return {"sets": {n: len(i) for n, i in sets.items()}, "calls_if_all_parse": len(sets),
            "calls_at_most_per_set": 2, "prompt_chars": {n: len(p) for n, p in prompts.items()},
            "input_tokens_est": {n: round(len(p) / 3.5 + len(mp.SYSTEM) / 3.5 + eng.CLI_OVERHEAD)
                                 for n, p in prompts.items()}, "model": MODEL, "effort": EFFORT,
            "prompt_sha256": {n: mp.prompt_sha256(p) for n, p in prompts.items()}}


class Runner:
    def __init__(self, sets: dict, call_fn=None, sleep=time.sleep):
        self.sets, self.sleep = sets, sleep
        self.call_fn = call_fn or call
        self.cwd = tempfile.mkdtemp(prefix="kalshi_probe_")  # an empty directory
        self.waited = self.errors = self.calls = 0
        self.state: dict = {}

    def progress(self, **changes) -> None:
        self.state.update(changes)
        eng.write_atomic(str(PROGRESS), {"runner": "kalshi-memory-probe", **self.state, "calls_this_start": self.calls,
                                         "limit_wait_hours": round(self.waited / 3600, 2), "pid": os.getpid(),
                                         "updated": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def replies(self, name: str) -> list:
        """Answered calls of this set from the log, in order (a transport error or a limit is not a reply)."""
        return [r for r in eng.read_rows(str(ATTEMPTS)) if r.get("set") == name and r.get("status") == "reply"]

    def attempt(self, name: str, number: int, prompt: str, keys: list) -> dict:
        """One answered call. Usage limits are slept out, other errors back off; every try is logged."""
        digest = mp.prompt_sha256(prompt)
        while True:
            rec = self.call_fn(prompt, self.cwd)
            self.calls += 1
            rec.update(set=name, attempt=number, keys_asked=keys, prompt_sha256=digest, prompt_chars=len(prompt),
                       model=MODEL, effort=EFFORT, at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            eng.append_rows(str(ATTEMPTS), [rec])
            status, message = rec["status"], str(rec.get("message", ""))[-300:].replace("\n", " ")
            if status == "reply":
                self.errors = 0
                return rec
            if status == "wrong-model":
                raise eng.Stop(3, message)
            if status == "limit":
                if self.waited >= LIMIT_WAIT_MAX:
                    raise eng.Stop(10, f"usage limit: waited {self.waited / 3600:.0f} h in all. Last: {message}")
                self.waited += LIMIT_SLEEP
                until = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + LIMIT_SLEEP))
                say(f"USAGE LIMIT; sleeping until {until} ({message})")
                self.progress(status=f"waiting for the usage limit until {until}")
                self.sleep(LIMIT_SLEEP)
                continue
            self.errors += 1
            if self.errors >= ERRORS_MAX:
                raise eng.Stop(2, f"{self.errors} errors in a row. Last: {message}")
            wait = min(60 * 2 ** (self.errors - 1), LIMIT_SLEEP)
            say(f"error {self.errors}/{ERRORS_MAX}, retrying in {wait // 60} min: {message}")
            self.progress(status=f"error, retrying: {message}")
            self.sleep(wait)

    def run_set(self, name: str) -> list:
        items = self.sets[name]
        done = {r["set"] for r in eng.read_rows(str(PREDICTIONS))}
        if name in done:
            return [r for r in eng.read_rows(str(PREDICTIONS)) if r["set"] == name]
        self.progress(status=f"running {name}", set=name)
        logged = self.replies(name)  # the log must be the one of these items: each reply answered the prompt asked
        for i, rec in enumerate(logged):
            step = mp.next_step(items, [r["reply"] for r in logged[:i]])
            if step is None or mp.prompt_sha256(step[1]) != rec.get("prompt_sha256"):
                raise eng.Stop(3, f"{name}: attempt log reply {i + 1} does not match the prompt of the current sets")
        while True:
            logged = self.replies(name)
            texts = [r["reply"] for r in logged]
            step = mp.next_step(items, texts)
            if step is None:
                break
            number, prompt, keys = step
            say(f"{name}: attempt {number}, {len(keys)} keys")
            rec = self.attempt(name, number, prompt, keys)
            t = claude_cli.tokens_of(rec)
            valid = mp.parse_reply(rec["reply"], keys)
            say(f"{name}: attempt {number} {rec.get('wall_s')}s valid {len(valid)}/{len(keys)} "
                + (f"in {t['input']:,} out {t['output']:,} think {t['thinking']:,}" if t else "no token report"))
        rows = [{"set": name, **r} for r in mp.replies_to_rows(items, [r["reply"] for r in self.replies(name)])]
        eng.append_rows(str(PREDICTIONS), rows)
        say(f"{name}: {len(rows)} predictions, {sum(r['fallback'] for r in rows)} fallbacks")
        return rows


def done_marker(sets: dict, rows: dict, runner: Runner) -> dict:
    calls = [c for c in eng.read_rows(str(ATTEMPTS)) if c.get("status") == "reply"]
    used = [t for t in map(claude_cli.tokens_of, calls) if t]
    return {"runner": "kalshi-memory-probe", "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": MODEL,
            "effort": EFFORT, "command": command(), "sets_file": str(SETS_FILE), "sets_sha256": sha256(SETS_FILE),
            "predictions_file": str(PREDICTIONS), "predictions_sha256": sha256(PREDICTIONS),
            "attempts_file": str(ATTEMPTS), "attempts_sha256": sha256(ATTEMPTS),
            "items": {n: len(sets[n]) for n in sets}, "fallbacks": {n: sum(r["fallback"] for r in rows[n]) for n in rows},
            "answered_calls": len(calls), "input_tokens": sum(t["input"] for t in used),
            "output_tokens": sum(t["output"] for t in used), "thinking_tokens": sum(t["thinking"] for t in used),
            "call_hours": round(sum(c.get("wall_s") or 0 for c in calls) / 3600, 3),
            "limit_wait_hours_this_start": round(runner.waited / 3600, 2)}


def run_all() -> int:
    if DONE.exists():
        say(f"{DONE} exists: nothing to do")
        return 0
    runner = None
    try:
        with eng.Lock(str(LOCK)):
            eng.keep_awake()
            say(f"probe runner start, pid {os.getpid()}")
            sets = load_sets()
            runner = Runner(sets)
            runner.progress(status="starting", sets_sha256=sha256(SETS_FILE), model=MODEL)
            say(f"plan: {plan(sets)}")
            rows = {name: runner.run_set(name) for name in ORDER}
            eng.write_atomic(str(DONE), done_marker(sets, rows, runner))
            runner.progress(status="finished", exit_code=0)
            say(f"finished: done marker {DONE}")
        return 0
    except eng.Stop as s:
        say(f"stopped (exit {s.code}): {s.reason}")
        if runner and s.code != 4:
            runner.progress(status=f"stopped: {s.reason}", exit_code=s.code)
        return s.code
    except Exception as e:  # unattended: record the crash
        say(f"crashed: {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
        if runner:
            runner.progress(status=f"crashed: {type(e).__name__}: {e}", exit_code=1)
        return 1


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args(argv)
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.plan:
        say(f"plan: {plan(load_sets())}")
        return 0
    return run_all()


if __name__ == "__main__":
    sys.exit(main())
