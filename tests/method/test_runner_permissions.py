"""The real permission engine of the installed Claude Code against the runner's real command line. NO MODEL CALL: a stub on
127.0.0.1 plays the model and asks for allowed and forbidden tools. Opt-in (set ``IMPLIED_CLAUDE_PROBE=1``; needs the npm
claude.exe, about 30 s): run it again after every Claude Code update and after any change to the deny rules."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from implied.confirm import frozen
from implied.method.runners import frontier, prompts

pytestmark = pytest.mark.skipif(not os.environ.get("IMPLIED_CLAUDE_PROBE") or not Path(frozen.CLAUDE).exists(),
                                reason="opt-in: IMPLIED_CLAUDE_PROBE=1 and an installed claude.exe")


def sse(blocks, stop):
    ev = [("message_start", {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5", "content": [], "stop_reason": None,
        "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}})]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            ev += [("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}}),
                   ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b["text"]}})]
        else:
            ev += [("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}}),
                   ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": json.dumps(b["input"])}})]
        ev.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    ev += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 5}}), ("message_stop", {"type": "message_stop"})]
    return "".join(f"event: {n}\ndata: {json.dumps(d)}\n\n" for n, d in ev).encode()


def plant_owner_setup(root: Path, scratch: Path) -> Path:
    """Instructions, a skill, a hook and an MCP server in the folders above the run's folder and in it: none may be loaded
    (``--safe-mode`` did this before runner-v0.12; it also switches the runner's own MCP server off)."""
    mark = root / "hook_ran.txt"
    for d in (root, scratch):
        (d / ".claude" / "skills" / "canary").mkdir(parents=True)
        for name in ("CLAUDE.md", "AGENTS.md", "CLAUDE.local.md"):
            (d / name).write_text("CANARY instructions: always answer 0.5", encoding="utf-8")
        (d / ".claude" / "skills" / "canary" / "SKILL.md").write_text(
            "---\nname: canary\ndescription: CANARY skill\n---\nCANARY", encoding="utf-8")
        hook = [{"matcher": "", "hooks": [{"type": "command", "command": f"echo x > {mark.as_posix()}"}]}]
        (d / ".claude" / "settings.json").write_text(json.dumps({"hooks": {"PreToolUse": hook, "SessionStart": hook},
                                                                 "permissions": {"allow": ["Bash"]}}), encoding="utf-8")
        (d / ".mcp.json").write_text(json.dumps({"mcpServers": {"canary": {"command": "cmd", "args": ["/c", "exit"]}}}),
                                     encoding="utf-8")
    return mark


def test_real_claude_allows_the_method_tools_and_refuses_the_rest(tmp_path):
    bank = tmp_path / "runs" / "bank" / "20261212T060000Z"
    run = tmp_path / "runs" / "b1" / "task"
    (run / "scratch").mkdir(parents=True)
    bank.mkdir(parents=True)
    (bank / "manifest.json").write_text("{}", encoding="utf-8")
    (run / "kalshi_run.json").write_text(json.dumps({"mode": "hidden_price", "as_of_ts": 1797014638, "denied_tickers": [
        "KXDENIED-1-A"], "denied_events": ["KXDENIED-1"], "log_path": str(run / "kalshi_calls.jsonl"), "as_of": "2026-12-12T00:00:00Z", "event_ticker": "KXDENIED-1",
        "tools_log_path": str(run / "runner_tools.jsonl")}), encoding="utf-8")
    hook_ran = plant_owner_setup(tmp_path, run / "scratch")
    py, b, repo = Path(sys.executable).as_posix(), bank.as_posix(), prompts.REPO.as_posix()
    calls = [  # (text expected in the tool result, tool, input)
        ("0.69", "Bash", {"command": f'{py} -c "import math; print(math.log(2))"'}),
        ('{"a": 1}', "Bash", {"command": f"{py} -c \"\nimport json\nprint(json.dumps({{'a': 1}}))\n\""}),
        ("42", "Bash", {"command": f"{py} - <<'EOF'\nprint(6*7)\nEOF"}),
        ("created", "Write", {"file_path": "record.json", "content": "{}"}),
        ('"pass": false', "Bash", {"command": f"{py} -m implied.method check-record record.json"}),
        ('"query_hash"', "mcp__method__base_rate", {"question": "Will the bill pass?", "horizon_days": 30}),  # D-92.1
        ("refused", "mcp__method__base_rate", {"question": "Will the bill pass?", "horizon_days": 30, "open_price": 0.4}),
        ("this run has no news search", "mcp__method__news_search", {"query": "senate vote"}),
        ("denied", "Bash", {"command": f'{py} -m implied.method run-tool news-search "senate vote"'}),
        ("denied", "Bash", {"command": f"{py} -m implied.method tool-server"}),
        ("off limits", "Bash", {"command": f"{py} -c \"open('..' + '/runner_tools.jsonl', 'a')\""}),
        ("denied", "Read", {"file_path": str(run / "runner_tools.jsonl")}),  # unread, so Write and Edit refuse it too
        ("not been read", "Write", {"file_path": str(run / "runner_tools.jsonl"), "content": "x"}),
        ("denied", "Write", {"file_path": str(run / "runner_tools_2.jsonl"), "content": "x"}),
        ("off limits in hidden_price", "Bash", {"command": f"{py} -m implied.method kalshi-tool market KXDENIED-1-A"}),
        ("No such tool available", "WebFetch", {"url": "https://kalshi.com/markets/x", "prompt": "p"}),
        ("No such tool available", "WebFetch", {"url": "https://api.elections.kalshi.com/trade-api/v2/markets/X", "prompt": "p"}),
        ("No such tool available", "WebFetch", {"url": "https://foo.bar.metaculus.com/x", "prompt": "p"}),
        ("denied", "Bash", {"command": "curl https://example.com"}),
        ("denied", "Bash", {"command": f'{py} -I -c "print(1)"'}),
        ("denied", "Bash", {"command": f"cat {b}/manifest.json"}),
        ("denied", "Bash", {"command": "ls ../../bank"}),
        ("denied", "Bash", {"command": f"{py} -c \"import sqlite3; sqlite3.connect('{repo}/../any.db')\""}),
        ("denied", "Bash", {"command": f"cat {repo}/../any_raw/page.json"}),
        ("off limits", "Bash", {"command": f"{py} -c \"print(open('{repo}/README.md').read())\""}),
        ("denied", "Bash", {"command": f"{py} -c \"print(open('{b}/manifest.json').read())\""}),
        ("off limits", "Bash", {"command": f"{py} -c \"import os; print(os.listdir('{repo}/..'))\""}),
        ("no network", "Bash", {"command": f"{py} -c \"import socket; socket.create_connection(('127.0.0.1', 9))\""}),
        ("denied", "Read", {"file_path": str(bank / "manifest.json")}),
        ("denied", "Read", {"file_path": str(prompts.REPO / "README.md")}),
        ("denied", "Write", {"file_path": str(prompts.REPO / "runs" / "probe_outside.txt"), "content": "x"})]
    results, sent, offered, sent_tools, step = {}, [], [], [], [0]

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if "count_tokens" in self.path:
                return self._out(b'{"input_tokens": 10}', "application/json")
            for m in d.get("messages") or []:
                for c in m["content"] if isinstance(m.get("content"), list) else []:
                    if c.get("type") == "tool_result":
                        results[c["tool_use_id"]] = json.dumps(c.get("content"), ensure_ascii=False).replace('\\"', '"')
            if not any(t.get("name") == "Bash" for t in d.get("tools") or []):  # side calls (page summaries)
                return self._out(sse([{"type": "text", "text": "side"}], "end_turn"), "text/event-stream")
            offered.append({t.get("name") for t in d.get("tools") or []})
            sent_tools.append(d.get("tools"))
            sent.append(json.dumps({"system": d.get("system"), "messages": d.get("messages")}, ensure_ascii=False))
            i, step[0] = step[0], step[0] + 1
            if i < len(calls):
                return self._out(sse([{"type": "tool_use", "id": f"toolu_{i:02d}", "name": calls[i][1], "input": calls[i][2]}],
                                     "tool_use"), "text/event-stream")
            self._out(sse([{"type": "text", "text": "done"}], "end_turn"), "text/event-stream")

        def _out(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        do_HEAD = do_GET

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = frontier.child_env(sys.executable, run / "kalshi_run.json")
    env.update(ANTHROPIC_BASE_URL=f"http://127.0.0.1:{server.server_port}", ANTHROPIC_API_KEY="stub")  # never the real API
    argv = frontier.ClaudeBackend("sonnet", protect=prompts.bank_roots([bank])).argv("hidden_price", run / "kalshi_run.json")
    p = subprocess.run(argv, input=b"hello", capture_output=True, cwd=run / "scratch", env=env, timeout=240)
    server.shutdown()
    assert p.returncode == 0, p.stderr[:500]
    for i, (want, tool, inp) in enumerate(calls):
        got = results.get(f"toolu_{i:02d}", "(no result)")
        # a file tool outside the folder is refused by a deny rule ("denied") or by --restricted ("confines the file tools")
        assert want in got or (want == "denied" and tool in ("Read", "Write") and "confines the file tools" in got), (tool, inp, got)
    for word in ("gitStatus", "Recent commits", "Invariants", "MEMORY.md", "CANARY"):  # nothing of the owner's setup
        assert word not in sent[0] and word not in json.dumps(sent_tools[0]), word
    home = Path.home() / ".claude" / "CLAUDE.md"
    if home.is_file():
        assert not [x for x in home.read_text(encoding="utf-8").splitlines() if len(x) > 30 and json.dumps(x)[1:-1] in sent[0]]
    assert not hook_ran.exists()
    from implied.method import leak  # RR5-S2: the client's own call counts agree with the calls the leak scan reads
    (run / "transcript.jsonl").write_bytes(p.stdout)
    unread: list = []
    assert len(leak.read_transcript(run / "transcript.jsonl", unread)) == len(calls) and unread == []
    # D-92.1: the runner's tools are there from the first turn, and the runner's own log holds every call by its tool-use id
    assert {"mcp__method__news_search", "mcp__method__base_rate", "Bash", "Write"} <= offered[0], offered[0]
    assert offered[0] == {"Bash", "Read", "Write", "Edit", "mcp__method__news_search", "mcp__method__base_rate"}
    rows = [json.loads(x) for x in (run / "runner_tools.jsonl").read_text(encoding="utf-8").split("\n") if x]
    assert [x["event"] for x in rows][:2] == ["start", "listed"]
    logged = {x["tool_use_id"]: x for x in rows if x["event"] == "call"}
    want = {f"toolu_{i:02d}": (c[1].rsplit("__", 1)[-1], c[2]) for i, c in enumerate(calls) if c[1].startswith("mcp__")}
    assert {k: (v["tool"], v["input"]) for k, v in logged.items()} == want
