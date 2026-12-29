"""``python -m implied.method run``: the frontier arm. One headless ``claude -p`` per question, with the bayes-forecast skill.

The client is the repo's subscription CLI pattern (``scripts/kalshi_confirm/labels/claude_cli.py`` and
``implied.confirm.frozen``: the npm ``claude.exe``, the environment without keys and without a parent session's CLAUDE*
variables, the usage-limit test). New here: tools are on, so the command carries an explicit tool list, allow rules, deny
rules, a turn cap, and the runner enforces a wall-clock limit.

* The prompt (skill + agent view) goes in on standard input and is saved as ``prompt.txt``. ``--restricted``, the child settings,
  no slash commands, ``--strict-mcp-config`` (only the runner's server; ``--safe-mode`` would switch that off too) and empty
  setting sources keep the owner's CLAUDE.md, skills, plugins, hooks, memory and permission rules out, so the skill text is
  in the prompt itself, pinned by its SHA-256.
* The working directory is ``<run>/scratch``; edits are accepted there only, everything that would ask is denied.
* ``news_search`` and ``base_rate`` are tools of the runner's own MCP server (``tool_server.py``, D-92.1), the same functions and
  descriptions G0 has natively. The server logs every call and answer itself; L1 reads that log.
* Bash may only start Python for ``-c`` code, a heredoc, and the method commands. That Python has no network and cannot
  read the project folder (``pyguard/sitecustomize.py``); only ``kalshi-tool`` can, under its own rules.
* The banks, the chains and the databases are denied by path, and the prompt names no path but the Python to call.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

from ...confirm import frozen
from ..bank.tasks import MODES, TaskLeakError
from .batch import (DEFAULT_MAX_AGE_H, DEFAULT_MAX_RUNS, DEFAULT_ROOT, LIMIT_SLEEP_S, STALE_POLICIES, Backend, BatchRunner,
                    RunDir, Stop, utc_iso)
from . import arms
from .denylist import claude_rules, path_rules
from .kalshi_tool import MAX_CALLS, RUN_FILE_ENV
from .prompts import bank_roots, load_tasks, select_tasks
from .tool_server import mcp_config
from .transcript import Transcript, parse_run, read_runner_log

__all__ = ["DEFAULT_MODEL", "MAX_TURNS", "TIMEOUT_S", "TOOLS", "ClaudeBackend", "kalshi_help", "main"]

DEFAULT_MODEL = "sonnet"  # smoke runs; an experiment names its own model
MAX_TURNS = 50
TIMEOUT_S = 1200
TOOLS = ("Bash", "Read", "Write", "Edit")  # + WebSearch, WebFetch in the B-live arm only (D-88.1; arms.py)
FILE_TOOLS = ("Read", "Write", "Edit")      # the record file, not data tools
NEWS_TOOL, RATE_TOOL, SIZE_TOOL = (arms.FRONTIER[t][1][0] for t in ("news_search", "base_rate", "update_sizes"))
CHECK_RULES = ("-m implied.method check-record *", "-m implied.method check *")
# The working directory lies inside the repo: no memory files, no git status (branch, commit titles) in the system prompt.
CHILD_SETTINGS = json.dumps({"includeGitInstructions": False, "claudeMdExcludes": ["**/CLAUDE.md", "**/AGENTS.md", "**/MEMORY.md"]})
PYGUARD = Path(__file__).resolve().parent / "pyguard"
SRC = Path(__file__).resolve().parents[3]
_SECRET = re.compile(r"TOKEN|SECRET|PASSWORD|API_?KEY|CREDENTIAL", re.I)


def _posix(p) -> str:
    return Path(p).as_posix()


def kalshi_help(cmd: str, mode: str) -> str:
    prices = ("prices only of markets that had settled by as_of; the target market and its family are refused"
              if mode != "forecast" else "daily or hourly prices up to as_of")
    return "\n".join([
        f"- Kalshi data (read-only, nothing newer than as_of, at most {MAX_CALLS} calls), JSON out:",
        f"  - `{cmd} search \"<words>\"`: series by title; `{cmd} markets --series <SERIES> --status settled`: past markets "
        "with outcomes and YES/NO counts (good for base rates; count events, not markets)",
        f"  - `{cmd} market <TICKER>`, `{cmd} event <EVENT>`, `{cmd} series <SERIES>`: wording and rules",
        f"  - `{cmd} candlesticks <TICKER> [--days N] [--period 60|1440]`: {prices}"])


def child_env(python: str, run_file: Path) -> dict:
    """The agent's environment: no keys, no CLAUDE*/ANTHROPIC* variables, no GPU, Python offline (see ``pyguard``)."""
    env = {k: v for k, v in frozen.child_env().items() if not _SECRET.search(k)}
    env.pop("PYTHONHOME", None)
    env.update(PYTHONPATH=os.pathsep.join([str(PYGUARD), str(SRC)]), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
               PYTHONSAFEPATH="1",  # F3-M2: never the current folder on sys.path (no shadow ./implied package)
               GIT_CEILING_DIRECTORIES=str(Path(run_file).parent))
    env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
    env[RUN_FILE_ENV] = str(run_file)
    env["ENABLE_TOOL_SEARCH"] = "false"  # the runner's tools are listed from the start, never behind a tool search
    env["MCP_CONNECTION_NONBLOCKING"] = "false"  # and before the first turn
    return env


def kill_tree(proc: subprocess.Popen) -> None:
    """Stop the child we started and what it started (its shell, its Python). Nothing else."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.kill()


class ClaudeBackend(Backend):
    """``exe``: the claude program, or a list (tests pass ``[python, fake_claude.py]``)."""

    def __init__(self, model: str = DEFAULT_MODEL, *, exe=None, python: Optional[str] = None, max_turns: int = MAX_TURNS,
                 timeout_s: float = TIMEOUT_S, effort: Optional[str] = None, protect: Sequence = (), arm: str = "comparison",
                 news_src=None, news_index: Optional[str] = None, snapshot_ref: Optional[dict] = None):
        from .local_tools import NEWS_SRC, news_coverage
        self.arm, self.tools = arm, arms.tools_for(arm)
        self.news_src, self.news_index = str(news_src or NEWS_SRC), news_index
        self.snapshot_ref = snapshot_ref
        self.coverage = news_coverage((snapshot_ref or {}).get("id"))
        self.model = model
        self.runner_id = f"frontier:{model}" if arm == "comparison" else f"frontier-live:{model}"
        self.exe = list(exe) if isinstance(exe, (list, tuple)) else [str(exe or frozen.CLAUDE)]
        self.python = _posix(python or sys.executable)
        self.max_turns, self.timeout_s, self.effort = int(max_turns), float(timeout_s), effort
        runs = DEFAULT_ROOT
        self.protect = sorted({Path(p) for p in (*protect, runs / "bank", runs / "chain")})

    def claude_tools(self) -> list:
        """Claude Code's built-in tools of this run (``--tools``); the MCP tools come with the runner's server."""
        return [*(n for t in self.tools if arms.FRONTIER[t][0] == "tool" for n in arms.FRONTIER[t][1]), *TOOLS]

    def server_tools(self) -> list:
        return [n for t in self.tools if arms.FRONTIER[t][0] == "mcp" for n in arms.FRONTIER[t][1]]

    def allow_rules(self) -> list:
        py = self.python
        ours = [*(x for t in self.tools if arms.FRONTIER[t][0] == "bash" for x in arms.FRONTIER[t][1]), *CHECK_RULES]
        return [*(n for t in self.tools if arms.FRONTIER[t][0] == "tool" for n in arms.FRONTIER[t][1]), *self.server_tools(),
                *(f"Bash({exe} {x})" for exe in (py, "python") for x in ours), *(f"{f}(./**)" for f in FILE_TOOLS)]

    def offered_tools(self) -> set:
        """The abstract tools (arms.py) this backend actually offers, read back from its allow rules."""
        rules = self.allow_rules()
        return {t for t, (kind, xs) in arms.FRONTIER.items()
                if all((x in rules) if kind in ("tool", "mcp") else (f"Bash({self.python} {x})" in rules) for x in xs)}

    def config(self) -> dict:
        return {"client": "claude-code -p", "tools": [*self.claude_tools(), *self.server_tools()], "arm": self.arm, "arm_tools": list(self.tools),
                "max_turns": self.max_turns, "timeout_s": self.timeout_s,
                "effort": self.effort, "child_settings": json.loads(CHILD_SETTINGS), "news_snapshot": self.snapshot_ref}

    def record_note(self) -> dict:
        return {"arm": arms.ARM_LABEL[self.arm], "arm_tools": list(self.tools),
                "news_index": arms.news_snapshot(self.news_src, None, self.news_index),
                "news_snapshot": self.snapshot_ref}

    def run_file_extra(self) -> dict:
        return {"news_src": self.news_src, "news_index": self.news_index, "news_coverage": self.coverage}

    # ------------------------------------------------------------ text and command
    def tools_section(self, task: dict) -> str:
        py = self.python
        web = (["- WebSearch and WebFetch for news and sources (every page is logged). Aim for at most about 15 searches and "
                "fetches. Search results may show pages newer than as_of: do not use them."] if self.arm == "live" else
               ["- There is NO live web search or page fetch in this run (WebSearch and WebFetch are off)."])
        return "\n".join([
            "## Tools in this run",
            *web,
            f"- News: call the news_search tool (`{NEWS_TOOL}`, argument `query`: a few key words) once per search. It searches a "
            f"frozen news index: headlines and URLs first seen before as_of; {self.coverage}. A hit is a snippet, so claim only "
            "what its headline says. The runner logs each call; only pages this tool listed"
            + (" or you opened" if self.arm == "live" else "") + " can be cited.",
            f"- Base rate (Step 2; required): call the base_rate tool (`{RATE_TOOL}`: `question`, `horizon_days` = days to the "
            "deadline, optional `category` and `series`): p0 and n from resolved markets (the runner sets as_of and removes this "
            "question's own event). The runner copies its answer into `base_rate.tool`.",
            f"- Update sizes (optional, Step 4): the update_sizes tool (`{SIZE_TOOL}`: optional `series`, `release` = cpi, jobs or fomc) "
            "says how far prices moved on past release days.",
            f"- Bash runs exactly ONE plain Python command per call: `{py} -c \"...\"` for arithmetic (use this exact path where the "
            "skill says `python`), or one of the commands below. No shell loops, no shell variables, no pipes, no `;` or `&&`, no "
            "redirection, no other program (ls, cat, head, curl ...): such a command is refused. Python has no network here.",
            kalshi_help(f"{py} -m implied.method kalshi-tool", task["mode"]),
            "- Write the record with the Write tool to output_path and change it with the Edit tool, never through Bash (your "
            "current directory is the only place you can write). Leave `log.tool_calls` and `log.retrieval_log` empty: the runner "
            "fills them.",
            f"- Check command, run it on your file before you finish and fix what it reports: "
            f"`{py} -m implied.method check-record record.json`",
            f"- You have at most {self.max_turns} turns and {self.timeout_s / 60:.0f} minutes. Write the record early enough, then "
            "answer with one line: the final q."])

    def argv(self, mode: str, run_file="") -> list[str]:
        allow = self.allow_rules()
        return [*self.exe, "-p", "--model", self.model, *(["--effort", self.effort] if self.effort else []),
                "--output-format", "stream-json", "--verbose", "--restricted", "--setting-sources", "",
                "--settings", CHILD_SETTINGS, "--strict-mcp-config", "--mcp-config",
                json.dumps(mcp_config(self.python, SRC, run_file)), "--disable-slash-commands", "--no-session-persistence",
                "--permission-mode", "acceptEdits", "--permission-prompts", "none", "--max-turns", str(self.max_turns),
                "--tools", ",".join(self.claude_tools()), "--allowedTools", *allow, "--disallowedTools", *claude_rules(mode),
                *path_rules(self.protect)]

    def command(self, rd: RunDir) -> dict:
        env = child_env(self.python, rd.run_file)
        return {"argv": self.argv(rd.task["mode"], rd.run_file), "cwd": str(rd.scratch), "stdin": "prompt.txt",
                "timeout_s": self.timeout_s, "env_set": {k: env[k] for k in (
                    "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "CLAUDE_CODE_DISABLE_AUTO_MEMORY", RUN_FILE_ENV)}}

    # ------------------------------------------------------------ one invocation
    def invoke(self, rd: RunDir, prompt: str) -> dict:
        t0, live, before = time.time(), Transcript(), len(read_runner_log(rd.path))
        flags = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {
            "start_new_session": True}
        with open(rd.transcript, "ab") as out, open(rd.stderr, "ab") as err:
            err_from = err.tell()
            try:
                p = subprocess.Popen(self.argv(rd.task["mode"], rd.run_file), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                     cwd=str(rd.scratch), env=child_env(self.python, rd.run_file), **flags)
            except OSError as e:
                return {"status": "error", "error": f"cannot start claude: {e}", "wall_s": 0.0, "num_turns": 0,
                        "assistant_turns": 0, "model": None}

            def pump() -> None:
                for raw in p.stdout:  # every line goes to disk as it arrives, stamped with its arrival time
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if not line:
                        continue
                    at = utc_iso()
                    if line.startswith("{\"") and line.endswith("}"):
                        line = '{"_at": "%s", %s' % (at, line[1:])
                    out.write(line.encode("utf-8") + b"\n")
                    out.flush()
                    live.feed(line, at)

            th = threading.Thread(target=pump, daemon=True)
            th.start()
            try:
                p.stdin.write(prompt.encode("utf-8"))
                p.stdin.close()
            except OSError:
                pass  # the child died at once; its exit code and stderr say why
            timed_out = False
            try:
                p.wait(self.timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_tree(p)
            th.join(30)
        stderr = rd.stderr.read_bytes()[err_from:].decode("utf-8", "replace")[-1500:]
        res = self.classify(live, p.returncode, stderr, timed_out, time.time() - t0)
        rows = read_runner_log(rd.path)[before:]
        res["server_calls"] = sum(r.get("event") == "call" for r in rows)
        if res["status"] in ("ok", "max_turns") and not any(r.get("event") == "listed" for r in rows):
            return {**res, "status": "error", "no_server": True,
                    "error": "the runner's tool server did not start: this run had no news_search and no base_rate"}
        return res

    def classify(self, t: Transcript, code: Optional[int], stderr: str, timed_out: bool, wall: float) -> dict:
        r = t.result or {}
        used = r.get("modelUsage") or {}
        usage = r.get("usage") or {}
        rec = {"wall_s": round(wall, 2), "exit": code, "num_turns": r.get("num_turns", t.assistant_turns),
               "assistant_turns": sum(1 for c in t.calls) + sum(1 for x in t.texts if not frozen.is_limit(x)),
               "model": t.model or self.model, "models_reported": sorted(used), "cost_usd_cli": r.get("total_cost_usd"),
               "claude_version": (t.inits[-1].get("claude_code_version") if t.inits else None),
               "tokens": {"input": usage.get("input_tokens", 0), "cache_write": usage.get("cache_creation_input_tokens", 0),
                          "cache_read": usage.get("cache_read_input_tokens", 0), "output": usage.get("output_tokens", 0)},
               "permission_denials": len(r.get("permission_denials") or []), "subtype": r.get("subtype")}
        reply = str(r.get("result") or "")
        if timed_out:
            return {**rec, "status": "timeout", "error": f"no answer after {self.timeout_s:.0f} s"}
        if r.get("subtype") == "error_max_turns":
            return {**rec, "status": "max_turns"}
        if t.result and not r.get("is_error") and code == 0:
            # Some versions report a limit as an ordinary one-line answer.
            if not t.calls and len(reply) < 300 and frozen.is_limit(reply):
                return {**rec, "status": "limit", "error": reply}
            return {**rec, "status": "ok"}
        text = f"{r.get('api_error_status')} {r.get('subtype')} {reply} {stderr}"[-1500:]
        if not t.result:
            text += " " + " ".join(t.texts[-1:])[-300:]
        return {**rec, "status": "limit" if frozen.is_limit(text) else "error", "error": text.strip()}

    def logs(self, rd: RunDir) -> tuple[list, list, str]:
        t = parse_run(rd.path)
        return t.tool_log(), t.retrieval_log(rd.task["mode"]), (t.texts[-1] if t.texts else "")


# ------------------------------------------------------------------ CLI (shared options for both runners)
def _per_mode(text: str) -> dict:
    out = {}
    for part in text.split(","):
        m, _, n = part.partition("=")
        if m.strip() not in MODES or not n.strip().isdigit():
            raise argparse.ArgumentTypeError(f"{part!r}: use mode=N with mode in {', '.join(MODES)}")
        out[m.strip()] = int(n)
    return out


def add_common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--batch", required=True, help="batch name = folder under --root")
    ap.add_argument("--tasks", nargs="+", required=True, help="bank folder(s), tasks/*.jsonl file(s) or globs (never targets)")
    ap.add_argument("--per-mode", type=_per_mode, help="e.g. hidden_price=12,stale_anchor=6,forecast=8 (other modes left out)")
    ap.add_argument("--per-event", type=int, help="at most N tasks of one event within a mode")
    ap.add_argument("--task-ids", nargs="+", help="only these task ids or tickers")
    ap.add_argument("--limit", type=int, help="at most N tasks in total")
    ap.add_argument("--max-runs", type=int, default=DEFAULT_MAX_RUNS,
                    help="cap on invocations for the whole batch, restarts included (default %(default)s)")
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2, 3))
    ap.add_argument("--resume", action="store_true", help="continue a batch: finished tasks are skipped, half-written ones redone")
    ap.add_argument("--no-repair", action="store_true", help="never re-ask after a failed check")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="default %(default)s")
    ap.add_argument("--chain", help="record hash chain (default <root>/chain/records.jsonl)")
    ap.add_argument("--limit-sleep", type=float, default=LIMIT_SLEEP_S, help="seconds to sleep on a usage limit")
    ap.add_argument("--dry-run", action="store_true", help="print the command lines and prompts; run nothing, write nothing")
    ap.add_argument("--max-age-h", type=float, help="longest time from a task's as_of to its run, hours, for every mode "
                    "(default per mode: " + ", ".join(f"{m} {h:g}" for m, h in DEFAULT_MAX_AGE_H.items()) +
                    "; 0 = no limit)")
    ap.add_argument("--stale", choices=STALE_POLICIES, default="refuse",
                    help="past --max-age-h: refuse the task (no model call) or run it and flag the record (default %(default)s)")


def run_cli(a: argparse.Namespace, backend: Backend) -> int:
    try:
        tasks = select_tasks(load_tasks(a.tasks, sealed_runner=True), a.per_mode, a.per_event, a.task_ids, a.limit)
        if not tasks:
            print("error: no task selected", file=sys.stderr)
            return 2
        br = BatchRunner(backend, a.batch, root=a.root, max_runs=a.max_runs, workers=a.workers, resume=a.resume,
                         chain_path=a.chain, limit_sleep=a.limit_sleep, repair=not a.no_repair,
                         max_age_h="default" if a.max_age_h is None else (a.max_age_h or None), stale=a.stale,
                         say=lambda s: print(s, file=sys.stderr, flush=True))
        if a.dry_run:
            return dry_run(br, tasks[:a.max_runs])
        problem = backend.preflight()
        if problem:
            raise Stop(7, f"{problem}. Nothing was run; start the server and rerun with --resume")
        print(json.dumps(br.run(tasks), indent=1))
        return 0
    except Stop as e:
        print(f"stopped ({e.code}): {e.reason}", file=sys.stderr)
        return e.code
    except (TaskLeakError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def dry_run(br: BatchRunner, tasks: list[dict]) -> int:
    br.select_stream(tasks, dry_run=True)
    if br.sealed:
        print(f'DRY RUN: {len(tasks)} sealed tasks planned. Private batch and chain would remain in the sealed store.')
        return 0
    out = [f"DRY RUN: {len(tasks)} tasks, no model call, nothing written. Config: {json.dumps(br.config(), sort_keys=True)}"]
    for i, t in enumerate(tasks, 1):
        rd = RunDir(br.dir, t)
        cmd = br.b.command(rd)
        line = subprocess.list2cmdline(cmd["argv"]) if cmd.get("argv") else ""
        out += ["", "=" * 100, f"[{i}] {t['task_id']}", f"run folder: {rd.path}", f"cwd: {cmd.get('cwd')}",
                f"run file (kalshi_run.json): {json.dumps(br.run_file(rd), sort_keys=True)}",
                f"environment set: {json.dumps(cmd.get('env_set'), sort_keys=True)}",
                f"command line ({len(line)} characters), prompt on standard input:" if line else "request:",
                line or json.dumps(cmd, indent=1), "-" * 40 + " prompt " + "-" * 40, br.prompt_for(t)]
    sys.stdout.buffer.write(("\n".join(out) + "\n").encode("utf-8"))
    sys.stdout.flush()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method run", description="Frontier runner: headless claude -p with "
                                 "the bayes-forecast skill, one question per run.")
    add_common(ap)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"))
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S, help="wall-clock seconds per run (default %(default)s)")
    ap.add_argument("--claude", help="path of claude.exe (default: the npm install)")
    ap.add_argument("--python", help="Python for the agent (default: this one)")
    ap.add_argument("--arm", choices=arms.ARMS, default="comparison", help="comparison (default): the tools G0 has, no live "
                    "web (D-88.1); live = B-live, the product arm with live WebSearch/WebFetch (never the comparison arm)")
    ap.add_argument("--news-src", help="source folder of the frozen news corpus (default: local_tools.NEWS_SRC)")
    ap.add_argument("--news-index", help="index.sqlite of the news corpus (default: the package's)")
    ap.add_argument('--news-snapshot', help='registered news snapshot ID for a paired pilot run')
    try:
        a = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    if a.news_snapshot and (a.news_src or a.news_index):
        print('error: --news-snapshot and custom news source/index options are mutually exclusive', file=sys.stderr)
        return 2
    snapshot_ref = None
    if a.news_snapshot:
        try:
            a.news_src, a.news_index, snapshot_ref = arms.registered_news(a.news_snapshot)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'error: {exc}', file=sys.stderr)
            return 2
    return run_cli(a, ClaudeBackend(a.model, exe=a.claude, python=a.python, max_turns=a.max_turns, timeout_s=a.timeout,
                                    effort=a.effort, protect=[*bank_roots(a.tasks), Path(a.root) / "bank", Path(a.root) / "chain"],
                                    arm=a.arm, news_src=a.news_src, news_index=a.news_index, snapshot_ref=snapshot_ref))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
