"""One Claude Haiku call through the subscription CLI (``claude -p``, tools off), as in labels v1.

Copied from ``scripts/label_bakeoff/run_cli.py`` and ``run_haiku_batch.py`` (label-bakeoff); only the Claude parts
are here. The command, system prompt, environment, usage-limit test and reply handling are unchanged. New: no
console window on Windows, so a detached runner stays invisible.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time

NPM = os.path.join(os.environ.get("APPDATA", ""), "npm", "node_modules")
CLAUDE = os.path.join(NPM, "@anthropic-ai", "claude-code", "bin", "claude.exe")
NODE_DIR = r"C:\Program Files\nodejs"
MODEL = "claude-haiku-5-5"
SYSTEM = "You label relationships between prediction markets. Reply with the requested JSON only."
ENV = {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "128000"}
LIMIT = re.compile(r"(?i)usage limit|rate.?limit|limit (reached|exceeded)|hit your .{0,20}limit|quota|\b429\b|"
                   r"too many requests|out of (extra )?usage")
TOO_LONG = re.compile(r"(?i)output token maximum|exceeded the \d+ output|max_output_tokens|prompt is too long")
TIMEOUT = 3600


def child_env() -> dict:
    """The user's environment without variables a parent Claude Code session injects, and without API keys."""
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("CLAUDE", "ANTHROPIC", "OPENAI", "MAX_THINKING"))}
    env["PATH"] = env.get("PATH", env.get("Path", "")) + os.pathsep + NODE_DIR
    return env


def claude_command(model: str, effort: str | None) -> list:
    return [CLAUDE, "-p", "--model", model, *(["--effort", effort] if effort else []), "--output-format", "json",
            "--safe-mode", "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
            "--no-session-persistence", "--system-prompt", SYSTEM]


def run(cmd: list, prompt: str, cwd: str):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=prompt.encode("utf-8"), capture_output=True, cwd=cwd,
                           env={**child_env(), **ENV}, timeout=TIMEOUT,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        rc, out, err = p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        rc, out, err = -9, "", "timeout"
    return rc, out, err, time.time() - t0


def classify(rec: dict) -> dict:
    """A reply cut off by a length limit is a failed answer, not a transport error."""
    if rec["status"] in ("error", "limit") and TOO_LONG.search(rec.get("message", "")):
        return {**rec, "status": "reply", "reply": "", "length_error": rec["message"][-300:]}
    return rec


def cut_off(r: dict) -> bool:
    return "length_error" in r or r.get("stop_reason") == "max_tokens"


def call_claude(model: str, effort: str | None, prompt: str, cwd: str) -> dict:
    rc, out, err, wall = run(claude_command(model, effort), prompt, cwd)
    rec = {"wall_s": round(wall, 2), "exit": rc}
    try:
        d = json.loads(out)
    except ValueError:
        msg = (out + "\n" + err)[-1500:]
        return classify({**rec, "status": "limit" if LIMIT.search(msg) else "error", "message": msg})
    u = d.get("usage") or {}
    used = d.get("modelUsage") or {}
    rec.update(models_reported=sorted(used), cost_usd_cli=d.get("total_cost_usd"), num_turns=d.get("num_turns"),
               tokens={"input": u.get("input_tokens", 0), "cache_write": u.get("cache_creation_input_tokens", 0),
                       "cache_read": u.get("cache_read_input_tokens", 0), "output": u.get("output_tokens", 0),
                       "reasoning": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)},
               denials=len(d.get("permission_denials") or []), stop_reason=d.get("stop_reason"),
               model_usage=used.get(model))
    reply = d.get("result") or ""
    if d.get("is_error") or rc != 0:
        msg = f"{d.get('api_error_status')} {d.get('subtype')} {reply} {err}"[-1500:]
        return classify({**rec, "status": "limit" if LIMIT.search(msg) else "error", "message": msg})
    if model not in used:
        return {**rec, "status": "wrong-model", "message": f"asked {model}, reported {sorted(used)}"}
    return {**rec, "status": "reply", "reply": reply}


def tokens_of(rec: dict) -> dict | None:
    """Input (cached included), cached, output (thinking included) and thinking tokens of one call, if reported."""
    u = rec.get("model_usage")
    if u:
        return {"input": u["inputTokens"] + u["cacheReadInputTokens"] + u["cacheCreationInputTokens"],
                "cached": u["cacheReadInputTokens"], "output": u["outputTokens"], "thinking": u.get("thinkingTokens", 0)}
    t = rec.get("tokens") or {}
    if "output" in t:
        return {"input": t["input"] + t["cache_write"] + t["cache_read"], "cached": t["cache_read"],
                "output": t["output"], "thinking": t.get("reasoning", 0)}
    return None
