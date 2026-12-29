"""Read a Claude Code ``--output-format stream-json --verbose`` transcript: tool log, retrieval log, final result.

One parser for live runs (``feed`` with the arrival time of each line) and for saved files (``parse_file``; then the
times come from the runner's own marker lines and the events' ``timestamp`` where present). A saved transcript may hold
more than one invocation (a repair re-ask is appended); the runner writes ``{"type": "runner", ...}`` marker lines.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from .denylist import denied_by
from ..provenance import is_news_search_call, runner_tool

__all__ = ["EXCERPT", "RUNNER_LOG", "Transcript", "parse_file", "parse_run", "read_runner_log", "urls_in"]

RUNNER_LOG = "runner_tools.jsonl"  # the tool server's own log, in the run folder (tool_server.py)

EXCERPT = 4000  # characters of a tool result kept in tool_log.jsonl (the transcript keeps all of it)
_URL = re.compile(r"https?://[^\s\"'<>\\\])}]+")


def urls_in(text: str) -> list[str]:
    out = []
    for u in _URL.findall(text or ""):
        u = u.rstrip(".,;:")
        if u not in out:
            out.append(u)
    return out


def _text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for c in content or []:
        if isinstance(c, dict):
            parts.append(c.get("text") if c.get("type") == "text" else json.dumps(c, ensure_ascii=False))
        else:
            parts.append(str(c))
    return "\n".join(p for p in parts if p)


def _search_hits(text: str, query: str = "") -> list[tuple[str, Optional[str]]]:
    """(url, title) of each result of one WebSearch reply, in order: ONLY the ``Links: [...]`` line that follows the echoed
    query (B2-S2). The echo is removed first, since a query can hold an invented URL or Links line; an echo of anything but
    this query lists nothing, and neither does the prose after the links."""
    echo = f'Web search results for query: "{query}"'
    if text.startswith(echo):
        text = text[len(echo):]
    elif text.startswith("Web search results for query:"):
        return []
    return _run_tool_links(text)


def _run_tool_links(text: str) -> list[tuple[str, Optional[str]]]:
    """(url, title) from a successful news-search reply: ONLY its first non-empty line, which the tool
    writes as ``Links: [...]`` (agent_tools.py). Nothing else in the output (stderr, echoed arguments, a second Links
    line) can list a page (re-review A-M1)."""
    # only "\n" ends a line (B2-S1): splitlines() also cuts at U+0085/U+2028, which a genuine title can hold
    first = next((ln for ln in text.split("\n") if ln.strip()), "")
    m = re.fullmatch(r"\s*Links:\s*(\[.*\])\s*", first)
    if not m:
        return []
    try:
        return [(d["url"], d.get("title")) for d in json.loads(m.group(1)) if isinstance(d, dict) and d.get("url")]
    except (ValueError, TypeError):
        return []


def record_tool_calls(calls: list[dict]) -> list[dict]:
    """Keep the write boundary and timestamps without copying the contents of a saved draft."""
    rows = []
    for call in calls:
        name, data = call['tool'], call.get('input')
        if name.lower() in ('write', 'edit', 'multiedit'):
            path = data.get('file_path') if isinstance(data, dict) else None
            if not isinstance(path, str) or path.replace('\\', '/').rsplit('/', 1)[-1] != 'record.json':
                continue
            data = {'file_path': 'record.json'}
        rows.append({'tool': name, 'input': data, **{key: call.get(key) for key in
                     ('at', 'result_at', 'is_error', 'result_chars')}})
    return rows


class Transcript:
    def __init__(self):
        self.calls: list[dict] = []  # one per tool use, in order
        self._by_id: dict = {}
        self.inits: list[dict] = []
        self.results: list[dict] = []
        self.texts: list[str] = []
        self.assistant_turns = 0
        self.bad_lines = 0

    # ------------------------------------------------------------ input
    def feed(self, line: str, at: Optional[str] = None) -> None:
        line = line.strip()
        if not line:
            return
        try:
            e = json.loads(line)
        except ValueError:
            self.bad_lines += 1  # a line cut by a crash
            return
        if not isinstance(e, dict):
            return
        at = at or e.get("_at") or e.get("timestamp")
        kind = e.get("type")
        if kind == "system" and e.get("subtype") == "init":
            self.inits.append(e)
        elif kind == "assistant":
            self.assistant_turns += 1
            for c in (e.get("message") or {}).get("content") or []:
                if not isinstance(c, dict):
                    continue
                if c.get("type") == "text":
                    self.texts.append(c.get("text") or "")
                elif c.get("type") == "tool_use":
                    call = {"n": len(self.calls) + 1, "tool": c.get("name"), "input": c.get("input"), "at": at,
                            "result_at": None, "is_error": None, "result": None, "id": c.get("id")}
                    self.calls.append(call)
                    self._by_id[c.get("id")] = call
        elif kind == "user":
            content = (e.get("message") or {}).get("content")
            for c in content if isinstance(content, list) else []:
                if isinstance(c, dict) and c.get("type") == "tool_result" and c.get("tool_use_id") in self._by_id:
                    self._by_id[c["tool_use_id"]].update(result_at=at, is_error=bool(c.get("is_error")),
                                                         result=_text(c.get("content")))
        elif kind == "result":
            self.results.append(e)

    # ------------------------------------------------------------ output
    @property
    def result(self) -> Optional[dict]:
        return self.results[-1] if self.results else None

    @property
    def model(self) -> Optional[str]:
        return self.inits[-1].get("model") if self.inits else None

    def tool_log(self) -> list[dict]:
        """One row per call; ``result`` is cut to ``EXCERPT`` characters (``result_chars`` is its full length)."""
        return [{**{k: c[k] for k in ("n", "tool", "input", "at", "result_at", "is_error")},
                 "result_chars": len(c["result"] or ""), "result": (c["result"] or "")[:EXCERPT],
                 **({"log_mismatch": True} if c.get("log_mismatch") else {})} for c in self.calls]

    def retrieval_log(self, mode: str) -> list[dict]:
        """Every page the agent saw: ``via`` WebFetch (the page was opened) or WebSearch (listed, snippet only).
        ``denied_domain`` is set when the URL is on this mode's deny list (a blocked fetch, or a leaky search hit)."""
        rows = []
        for c in self.calls:
            if c["tool"] == "WebFetch":
                url = str((c["input"] or {}).get("url") or "")
                status = "no_result" if c["result"] is None else "error" if c["is_error"] else "ok"
                rows.append({"url": url, "retrieved_at": c["result_at"] or c["at"], "via": "WebFetch", "status": status,
                             "call": c["n"], "chars": len(c["result"] or ""), "denied_domain": denied_by(url, mode)})
            elif c["tool"] == "WebSearch" or is_news_search_call(c["tool"], c["input"]):
                # REV6 F3C-M1: only the real news-search CALL (nothing chained, no substitution) lists pages; a command
                # that merely mentions it could print an invented Links line. Re-review A-M1: a failed call lists
                # nothing, and a successful one only its first-line Links JSON (no URL scraping of the rest). The same
                # holds for WebSearch, whose reply starts with the echoed query (B2-S2).
                if c["is_error"]:
                    continue
                hits = _search_hits(c["result"] or "", str((c["input"] or {}).get("query") or "")) if c["tool"] == "WebSearch" else _run_tool_links(c["result"] or "")
                for url, title in hits:
                    rows.append({"url": url, "retrieved_at": c["result_at"] or c["at"], "via": "WebSearch",
                                 "status": "listed", "call": c["n"], "title": title,
                                 "query": (c["input"] or {}).get("query") or (c["input"] or {}).get("command"), "denied_domain": denied_by(url, mode)})
        return rows


def parse_file(path) -> Transcript:
    t = Transcript()
    with open(Path(path), encoding="utf-8", errors="replace") as f:
        for line in f:
            t.feed(line)
    return t


def read_runner_log(folder) -> list[dict]:
    """The rows of the tool server's log in a run folder ([] when there is none)."""
    p, out = Path(folder) / RUNNER_LOG, []
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").split("\n"):  # only "\n" ends a row (B2-S1)
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def use_runner_log(t: Transcript, rows: list[dict]) -> Transcript:
    """D-92.1: the answers of the runner's tools come from the runner's log, not from the agent's output. Each call is matched by
    its tool-use id, else by tool and arguments in order. A call the runner did not log counts as failed: it lists no page
    and gives no base rate. So does a call whose logged answer is not the one the transcript shows: one of the two files was
    changed (RR6-M2). Such calls are marked ``log_mismatch``. Claude Code also moves an answer over about 50,000 characters to
    a file, which looks the same here (RR7-N4); the runner's tools answer with at most a few thousand."""
    left = [r for r in rows if r.get("event") == "call"]
    for c in t.calls:
        name = runner_tool(c["tool"])
        if not name:
            continue
        same = [r for r in left if r.get("tool") == name and r.get("input") == (c["input"] or {})]
        row = next((r for r in left if r.get("tool_use_id") and r["tool_use_id"] == c["id"]), None) or next(
            (r for r in same if not r.get("tool_use_id")), None)
        if row is None:
            c.update(is_error=True, result=None)
            continue
        left.remove(row)
        text, seen = str(row.get("result") or ""), c["result"]
        if seen is not None and not row.get("is_error") and (c["is_error"] or seen.strip() != text.strip()):
            c.update(is_error=True, result=None, log_mismatch=True)
            continue
        c.update(is_error=bool(row.get("is_error")), result=text,
                 result_at=row.get("result_at") or c["result_at"])
    return t


def parse_run(folder) -> Transcript:
    """The transcript of a run folder with the runner's own tool answers in it."""
    return use_runner_log(parse_file(Path(folder) / "transcript.jsonl"), read_runner_log(folder))
