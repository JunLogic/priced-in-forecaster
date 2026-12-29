"""``python -m implied.method tool-server``: the MCP stdio server that gives the frontier arm (B) ``news_search``, ``base_rate`` and
``update_sizes``.

D-92.1. Sonnet wrote ``run-tool news-search`` as shell loops, variables and pipes; the strict matcher could not log those, so
genuine retrievals failed L1 (``sources_retrieved``). Now B calls the two functions as tools, as G0 does natively: the same code
(``local_tools.NewsSearch``, ``local_tools.base_rate_tool``), the same descriptions and arguments (``local_tools.tool_specs``).

* The RUNNER's facts come from the run file (``IMPLIED_METHOD_RUN_FILE``): mode, as_of, the task's own event, the news index. The
  model cannot set them. An ``as_of`` argument is accepted only when it is the run's as_of; any other one is refused.
* Every call and its full answer go to ``tools_log_path`` (``<run>/runner_tools.jsonl``), outside the agent's scratch folder,
  BEFORE the answer is sent. ``transcript.parse_run`` takes these answers, not the agent's output, for the retrieval log and
  the base-rate block; a call that this log does not hold lists nothing.
* The first rows of the log say that the server started and that the client listed the tools; a run without them had no tools
  and is an error (``frontier.ClaudeBackend``), never a forecast.

The protocol is JSON-RPC 2.0, one message per line (the MCP stdio transport); no package is needed. Calls run one at a time.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from ..provenance import RUNNER_TOOLS, SERVER_NAME
from .agent_tools import task_view
from .kalshi_tool import MAX_CALLS, RUN_FILE_ENV
from .local_tools import NewsSearch, _utc, answer_news, base_rate_tool, tool_specs, update_sizes_tool

__all__ = ["ToolServer", "main", "mcp_config"]

PROTOCOL = "2025-06-18"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def mcp_config(python: str, src: Path, run_file) -> dict:
    """The ``--mcp-config`` of one run. Its Python has the package only: no ``pyguard``, because this is the runner's process."""
    return {"mcpServers": {SERVER_NAME: {
        "type": "stdio", "command": str(python), "args": ["-m", "implied.method", "tool-server"],
        "env": {RUN_FILE_ENV: str(run_file), "PYTHONPATH": str(src), "PYTHONSAFEPATH": "1", "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "-1"}}}}


def _clean(x):
    """Lone surrogates (half an emoji) become "?": no file of the run could store them as UTF-8."""
    return json.loads(json.dumps(x, ensure_ascii=False).encode("utf-8", "replace"))


class ToolServer:
    """One run's tools. ``search``: (query, as_of=) -> hits; None = this run has no news index."""

    def __init__(self, run_file: dict, *, search: Optional[Callable] = None, base_rate_table=None):
        self.task = task_view(run_file)
        self.log = Path(run_file["tools_log_path"])
        self.search, self.table, self.n = search, base_rate_table, 0

    def _write(self, **row) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")      # ASCII: a lone surrogate cannot stop the write
            f.flush()
            os.fsync(f.fileno())

    # ------------------------------------------------------------ tools
    def specs(self) -> list[dict]:
        out = []
        for s in tool_specs(self.task["mode"], True, MAX_CALLS, coverage=self.task.get("news_coverage")):
            f = s["function"]
            if f["name"] in RUNNER_TOOLS:
                out.append({"name": f["name"], "description": f["description"], "inputSchema": f["parameters"]})
        return out

    def run(self, name: str, args: dict) -> tuple[str, bool]:
        """(answer text, is_error)."""
        spec = next((s for s in self.specs() if s["name"] == name), None)
        if spec is None:
            return f"error: unknown tool {name!r}", True
        args = dict(args)
        asked = args.pop("as_of", None)
        try:
            if asked not in (None, "") and _utc(asked) != _utc(self.task["as_of"]):
                return f"error: the runner sets as_of ({self.task['as_of']}); leave it out", True
            unknown = sorted(set(args) - set(spec["inputSchema"]["properties"]))
            if unknown and not (name == "base_rate" and unknown == ["open_price"]):  # base_rate_tool refuses it by mode itself
                return f"error: unknown argument(s) {unknown}; use {sorted(spec['inputSchema']['properties'])}", True
            missing = [k for k in spec["inputSchema"]["required"] if args.get(k) in (None, "")]
            if missing:
                return f"error: missing argument(s) {missing}", True
            if name == "base_rate":
                _, text, bad = base_rate_tool(args, self.task, self.table)
                return text, bad
            if name == "update_sizes":
                return update_sizes_tool(args, self.task)
            if self.search is None:
                return "error: this run has no news search", True
            return answer_news(self.search(str(args["query"]), as_of=self.task["as_of"]), self.task["mode"]), False
        except Exception as e:  # noqa: BLE001 - one bad call must not end the run's server
            return f"error: {type(e).__name__}: {str(e)[:300]}", True

    def call(self, params: dict) -> dict:
        name, args = str(params.get("name") or ""), params.get("arguments")
        args = _clean(args) if isinstance(args, dict) else {}
        self.n += 1
        at = _now()
        text, bad = _clean(self.run(name, args))
        self._write(event="call", n=self.n, tool=name, input=args, at=at, result_at=_now(), is_error=bad, result=text,
                    tool_use_id=(params.get("_meta") or {}).get("claudecode/toolUseId"))
        return {"content": [{"type": "text", "text": text}], "isError": bad}

    # ------------------------------------------------------------ protocol
    def handle(self, msg: dict) -> Optional[dict]:
        """The reply to one JSON-RPC message; None for a notification."""
        if not isinstance(msg, dict) or "id" not in msg:
            return None
        method, params = msg.get("method"), msg.get("params") or {}
        if method == "initialize":
            self._write(event="start", at=_now(), pid=os.getpid(), client=params.get("clientInfo"))
            result = {"protocolVersion": params.get("protocolVersion") or PROTOCOL, "capabilities": {"tools": {}},
                      "serverInfo": {"name": SERVER_NAME, "version": "1"}}
        elif method == "tools/list":
            result = {"tools": self.specs()}
            self._write(event="listed", at=_now(), tools=[t["name"] for t in result["tools"]])
        elif method == "tools/call":
            result = self.call(params)
        elif method == "ping":
            result = {}
        else:
            return {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": f"no method {method!r}"}}
        return {"jsonrpc": "2.0", "id": msg["id"], "result": result}

    def serve(self, inp=None, out=None) -> None:
        inp, out = inp or sys.stdin.buffer, out or sys.stdout.buffer
        for raw in inp:
            if not raw.strip():
                continue
            try:
                reply = self.handle(json.loads(raw))
            except ValueError:
                reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "not JSON"}}
            if reply is not None:
                out.write(json.dumps(reply).encode("ascii") + b"\n")  # ASCII escapes: no separator can cut the line (B2-S1)
                out.flush()


def main(argv: Optional[Sequence[str]] = None) -> int:
    path = os.environ.get(RUN_FILE_ENV)
    if not path:
        print("tool-server works only inside an agent run (no run file)", file=sys.stderr)
        return 2
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if not cfg.get("tools_log_path"):
        print("this run file names no tools_log_path", file=sys.stderr)
        return 2
    search = None
    if cfg.get("news_src"):
        search = NewsSearch(cfg["news_src"], index=cfg.get("news_index"))
    ToolServer(cfg, search=search).serve()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
