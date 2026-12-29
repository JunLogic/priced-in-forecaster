"""Resumable labelling through the subscription CLIs (``claude -p`` and ``codex exec``), one call per target.

    python scripts/label_bakeoff/run_cli.py --smoke haiku            # one toy call
    python scripts/label_bakeoff/run_cli.py haiku sonnet opus        # in this order, on the sample

Every call is appended to ``runs/label_bakeoff/calls_<name>.jsonl``; finished targets are skipped on restart.
A usage-limit error stops the runner at once (exit 10) with no retry; the remaining names are not started.
Calls run in an empty temporary folder with tools and web access off. No credential file is read.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake_common import RUN, SAMPLE, append_jsonl, read_json, read_jsonl  # noqa: E402
from prompts import build_prompt, parse_reply  # noqa: E402

NPM = os.path.join(os.environ.get("APPDATA", ""), "npm", "node_modules")
CLAUDE = os.path.join(NPM, "@anthropic-ai", "claude-code", "bin", "claude.exe")
CODEX_JS = os.path.join(NPM, "@openai", "codex", "bin", "codex.js")
NODE = r"C:\Program Files\nodejs\node.exe"

# name -> (vendor, model id, reasoning effort). Contestants run at medium effort, referees at high.
MODELS = {
    "haiku": ("claude", "claude-haiku-5-5", "medium"),
    "sonnet": ("claude", "claude-sonnet-5-5", "medium"),
    "opus": ("claude", "claude-opus-5-5", "high"),
    "luna": ("codex", "gpt-6-luna", "medium"),
    "sol": ("codex", "gpt-6.2-sol", "high"),
    "terra": ("codex", "gpt-6.1-terra", "medium"),
}
SYSTEM = "You label relationships between prediction markets. Reply with the requested JSON only."
CODEX_OFF = ("shell_tool", "unified_exec", "apps", "browser_use", "browser_use_external", "browser_use_full_cdp_access",
             "in_app_browser", "computer_use", "image_generation", "multi_agent", "plugins", "remote_plugin",
             "view_image", "hooks", "skill_search", "tool_suggest", "sleep_tool", "goals", "workspace_dependencies",
             "code_mode_host", "shell_snapshot", "skill_mcp_dependency_install")
LIMIT = re.compile(r"(?i)usage limit|rate.?limit|limit (reached|exceeded)|hit your .{0,20}limit|quota|\b429\b|"
                   r"too many requests|out of (extra )?usage")
TIMEOUT = 600


def child_env() -> dict:
    """The user's environment without variables a parent Claude Code session injects, and without API keys."""
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("CLAUDE", "ANTHROPIC", "OPENAI", "MAX_THINKING"))}
    env["PATH"] = env.get("PATH", env.get("Path", "")) + os.pathsep + os.path.dirname(NODE)
    return env


def claude_command(model: str, effort: str | None) -> list:
    """``effort=None`` leaves ``--effort`` off, so the model's default (or a saved per-model setting) applies."""
    return [CLAUDE, "-p", "--model", model, *(["--effort", effort] if effort else []), "--output-format", "json",
            "--safe-mode", "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
            "--no-session-persistence", "--system-prompt", SYSTEM]


def codex_command(model: str, effort: str) -> list:
    cmd = [NODE, CODEX_JS, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral",
           "--ignore-user-config", "--ignore-rules", "--strict-config", "--color", "never", "-m", model,
           "-c", f"model_reasoning_effort={effort}", "-c", "web_search=disabled"]
    for f in CODEX_OFF:
        cmd += ["--disable", f]
    return cmd


def run(cmd: list, prompt: str, cwd: str, env: dict | None = None):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=prompt.encode("utf-8"), capture_output=True, cwd=cwd,
                           env={**child_env(), **(env or {})}, timeout=TIMEOUT)
        rc, out, err = p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        rc, out, err = -9, "", "timeout"
    return rc, out, err, time.time() - t0


def call_claude(model: str, effort: str | None, prompt: str, cwd: str, env: dict | None = None) -> dict:
    rc, out, err, wall = run(claude_command(model, effort), prompt, cwd, env)
    rec = {"wall_s": round(wall, 2), "exit": rc}
    try:
        d = json.loads(out)
    except ValueError:
        msg = (out + "\n" + err)[-1500:]
        return {**rec, "status": "limit" if LIMIT.search(msg) else "error", "message": msg}
    u = d.get("usage") or {}
    used = d.get("modelUsage") or {}
    rec.update(models_reported=sorted(used), cost_usd_cli=d.get("total_cost_usd"), num_turns=d.get("num_turns"),
               tokens={"input": u.get("input_tokens", 0), "cache_write": u.get("cache_creation_input_tokens", 0),
                       "cache_read": u.get("cache_read_input_tokens", 0), "output": u.get("output_tokens", 0),
                       "reasoning": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)},
               denials=len(d.get("permission_denials") or []), stop_reason=d.get("stop_reason"),
               model_usage=used.get(model))  # totals over all turns, with the context and output limits applied
    reply = d.get("result") or ""
    if d.get("is_error") or rc != 0:
        msg = f"{d.get('api_error_status')} {d.get('subtype')} {reply} {err}"[-1500:]
        return {**rec, "status": "limit" if LIMIT.search(msg) else "error", "message": msg}
    if model not in used:
        return {**rec, "status": "wrong-model", "message": f"asked {model}, reported {sorted(used)}"}
    return {**rec, "status": "reply", "reply": reply}


def codex_header(err: str) -> dict:
    head = err.split("\nuser\n", 1)[0]
    get = lambda k: (m.group(1).strip() if (m := re.search(rf"(?m)^{k}:\s*(.+)$", head)) else None)  # noqa: E731
    return {"model": get("model"), "effort": get("reasoning effort"), "sandbox": get("sandbox")}


def call_codex(model: str, effort: str, prompt: str, cwd: str) -> dict:
    """Plain (non ``--json``) mode, so every call prints the header with the model and reasoning effort."""
    last = os.path.join(cwd, "last.txt")
    if os.path.exists(last):
        os.remove(last)
    rc, out, err, wall = run(codex_command(model, effort) + ["-o", last, "-"], prompt, cwd)
    err = err.replace("\r\n", "\n")
    head = codex_header(err)
    tok = re.search(r"tokens used\s*\n\s*([\d,]+)", err) or re.search(r"tokens used\s*\n\s*([\d,]+)", out)
    rec = {"wall_s": round(wall, 2), "exit": rc, "header": head,
           "tokens": {"total": int(tok.group(1).replace(",", "")) if tok else None}}
    reply = ""
    if os.path.exists(last):
        with open(last, encoding="utf-8", errors="replace") as f:
            reply = f.read()
    # the stderr transcript echoes the prompt and reply; only text outside them can carry an error
    transcript = err.replace(prompt.strip(), "").replace(reply.strip() or "\0", "")
    rec["tool_lines"] = len(re.findall(r"(?m)^(exec|web search:|mcp:|apply patch)\b", transcript))
    if rc != 0 or not reply.strip():
        msg = (transcript + "\n" + out)[-1500:]
        return {**rec, "status": "limit" if LIMIT.search(msg) else "error", "message": msg}
    if head["model"] != model or head["effort"] != effort:
        return {**rec, "status": "wrong-header", "message": f"asked {model}/{effort}, header says {head}"}
    return {**rec, "status": "reply", "reply": reply, "reply_chars": len(reply)}


def call(name: str, prompt: str, cwd: str) -> dict:
    vendor, model, effort = MODELS[name]
    rec = (call_claude if vendor == "claude" else call_codex)(model, effort, prompt, cwd)
    rec.update(contestant=name, model=model, effort=effort, prompt_chars=len(prompt),
               at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    return rec


def finished(records: list) -> set:
    """Targets with a final answer: a complete parse, or two replies that did not parse."""
    done, bad = set(), {}
    for r in records:
        if r["status"] == "ok":
            done.add(r["target"])
        elif r["status"] == "malformed":
            bad[r["target"]] = bad.get(r["target"], 0) + 1
            if bad[r["target"]] >= 2:
                done.add(r["target"])
    return done


def label_all(name: str, call_fn=call, run_dir: str = RUN, sample: dict | None = None, limit: int | None = None) -> int:
    sample = sample or read_json(SAMPLE)
    path = os.path.join(run_dir, f"calls_{name}.jsonl")
    pairs = {}
    for p in sample["pairs"]:
        pairs.setdefault(p["target"], []).append(p)
    cwd = tempfile.mkdtemp(prefix=f"bake_{name}_")
    records = read_jsonl(path)
    done = finished(records)
    todo = [t for t in sample["targets"] if t["key"] not in done][:limit]
    print(f"{name}: {len(done)} targets done, {len(todo)} to do", flush=True)
    errors = 0
    for t in todo:
        mine = pairs[t["key"]]
        prompt = build_prompt(t, mine)
        tries = sum(r["target"] == t["key"] and r["status"] == "malformed" for r in records)
        while tries < 2:
            rec = call_fn(name, prompt, cwd)
            rec["target"] = t["key"]
            if rec["status"] == "reply":
                labels, problem = parse_reply(rec["reply"], len(mine))
                rec.update(status="ok" if not problem else "malformed", labels=labels, problem=problem)
            append_jsonl(path, rec)
            records.append(rec)
            if rec["status"] == "malformed":
                tries += 1
                continue
            break
        s = rec["status"]
        if s == "limit":
            print(f"{name}: USAGE LIMIT at {t['key']} after {len(finished(records))} targets: {rec['message'][-300:]}",
                  flush=True)
            return 10
        if s in ("wrong-model", "wrong-header"):
            print(f"{name}: STOP, {rec['message']}", flush=True)
            return 3
        errors = errors + 1 if s == "error" else 0
        if errors >= 3:
            print(f"{name}: STOP after 3 consecutive errors: {rec['message'][-500:]}", flush=True)
            return 2
        n = len(finished(records))
        print(f"{name} {t['key']} {s} {rec.get('wall_s')}s [{n}/{len(sample['targets'])}] {rec.get('tokens')}", flush=True)
    return 0


TOY = ("Reply with one JSON object and nothing else: {\"labels\": [{\"candidate\": 1, \"label\": \"UNRELATED\", "
       "\"confidence\": 1, \"reason\": \"smoke test\"}]}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=list(MODELS))
    ap.add_argument("--smoke", action="store_true", help="one toy call per name, logged to smoke.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="label at most this many more targets per name")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for name in args.names:
        if args.smoke:
            rec = call(name, TOY, tempfile.mkdtemp(prefix="bake_smoke_"))
            append_jsonl(os.path.join(RUN, "smoke.jsonl"), rec)
            print(json.dumps(rec, ensure_ascii=False)[:1800], flush=True)
            continue
        rc = label_all(name, limit=args.limit)
        if rc:
            sys.exit(rc)


if __name__ == "__main__":
    main()
