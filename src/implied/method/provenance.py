"""Where a record's numbers came from (D-87.5): the run's own tool and retrieval log.

A record made by a runner carries a COMPLETE log: ``log.tool_calls`` starts with the runner's ``runner:setup`` entry, and
``log.retrieval_log`` lists every page the run opened or a search listed. An empty retrieval log in such a record means
that nothing was retrieved, not that nobody kept a log (M3-S1). L1 then fails:

* an evidence URL (or a base-rate URL) that the retrieval log never opened or listed (``sources_retrieved``);
* a base rate whose count ``n`` no tool of the run produced (``base_rate_provenance``): it must occur in the output of a
  tool that brings in or computes data (a fetched page, a search result, code, or the base-rate command).
  Code output alone cannot substitute for the resolved-data base-rate answer.

``tool_outputs_for_run`` reads those outputs from a stored run folder (the full transcript when it parses, with the answers of
the runner's own tools taken from the runner's log ``runner_tools.jsonl``; else the tool log's excerpts), so stored records can be checked again without a model call.
"""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Optional

__all__ = ["SETUP_TOOL", "PRODUCING_TOOLS", "P0_TOL", "log_complete", "producing", "producing_calls", "texts_from_calls",
           "n_in_texts", "tool_outputs_for_run", "base_rate_outputs", "fill_base_rate", "p0_consistent", "BR_TAG",
           "is_base_rate_call", "is_run_tool_command", "is_news_search_call", "runner_tool", "SERVER_NAME", "RUNNER_TOOLS"]

P0_TOL = 0.005

SETUP_TOOL = "runner:setup"
# D-92.1: B's tools from the runner's own MCP server (``runners/tool_server.py``). Claude Code names them mcp__<server>__<tool>.
SERVER_NAME = "method"
RUNNER_TOOLS = ("news_search", "base_rate", "update_sizes")
# The broad count check includes code from either arm. The separate base-rate tool check still
# requires the resolved-data answer. ``update_sizes`` is not in the list: its counts are no base-rate counts. Kalshi search counts are never base-rate counts.
PRODUCING_TOOLS = ("webfetch", "websearch", "bash", "powershell", "fetch_url", "web_search",
                   "base_rate", "base-rate", "baserate", "news_search", "python_calc")
_NON_PRODUCING_CMD = re.compile(r"implied\.method\s+(?:check-record|check|kalshi-tool)\b", re.I)


def _get(x: Any, k: str, default=None):
    if isinstance(x, dict):
        return x.get(k, default)
    v = getattr(x, k, None)
    if v is None and getattr(x, "model_extra", None):
        v = x.model_extra.get(k)
    return default if v is None else v


def log_complete(rec: Any) -> bool:
    """True for a record whose log a runner wrote (it has the ``runner:setup`` entry): its retrieval log is the whole truth."""
    log = _get(rec, "log") or {}
    return any(_get(c, "tool") == SETUP_TOOL for c in (_get(log, "tool_calls") or []))


def _cmd(inp: Any) -> str:
    if isinstance(inp, dict):
        return " ".join(str(v) for k, v in inp.items() if k not in ("description", "timeout"))
    return "" if inp is None else str(inp)


def runner_tool(tool: Optional[str]) -> Optional[str]:
    """The name in ``RUNNER_TOOLS`` when ``tool`` is that tool of the runner's MCP server, else None."""
    head, _, name = str(tool or "").rpartition("__")
    return name if head == f"mcp__{SERVER_NAME}" and name in RUNNER_TOOLS else None


def producing(tool: Optional[str], inp: Any = None) -> bool:
    low = (runner_tool(tool) or tool or "").lower()
    if low in ("bash", "powershell"):
        return not _NON_PRODUCING_CMD.search(_cmd(inp))
    if low == "python_calc":
        code = inp.get("code") if isinstance(inp, dict) else None
        if not isinstance(code, str):
            return False
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        return any(isinstance(node, (ast.BinOp, ast.Call)) for node in ast.walk(tree))
    return low in PRODUCING_TOOLS or low.startswith("base_rate") or low.startswith("base-rate")


def producing_calls(calls: Iterable[Any]) -> list:
    """The calls (log.tool_calls entries or tool-log rows) that could have produced data and did not fail."""
    return [c for c in calls or [] if producing(_get(c, "tool"), _get(c, "input")) and not _get(c, "is_error", False)]


# F3-M3 (D-88.2): the base-rate block may come only from an answer of the real base-rate tool CALL, known by the logged tool
# name and command (G0: the native ``base_rate`` call; B: a Bash call ``<python> -m implied.method run-tool base-rate ...``
# with nothing chained to it), never by the JSON's shape. ``texts_from_calls`` marks those answers with BR_TAG and removes
# the tag from every other output, so a printed copy (``python -c "print(...)"``) can never pass for one.
BR_TAG = "[[implied.method base-rate tool answer]]"
_RUN_TOOL = r"""^\s*(?:"([^"]+)"|'([^']+)'|(\S+))\s+-m\s+implied\.method\s+run-tool\s+{sub}(?:\s|$)"""
_PYTHON = re.compile(r"(?:^|[\\/])python(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.I)
_CHAIN = re.compile(r"[;&|<>`\r\n]|\$\(")


def is_run_tool_command(tool: Optional[str], inp: Any, sub: str) -> bool:
    """A Bash call that is exactly ``<python> -m implied.method run-tool <sub> ...`` with nothing chained to it."""
    if str(tool or "").lower() != "bash":
        return False
    cmd = _get(inp, "command") if isinstance(inp, dict) else inp
    cmd = cmd if isinstance(cmd, str) else ""
    m = re.match(_RUN_TOOL.format(sub=re.escape(sub)), cmd)
    if not m or not _PYTHON.search(next(g for g in m.groups() if g)):
        return False
    return not _CHAIN.search(cmd)


def is_base_rate_call(tool: Optional[str], inp: Any = None) -> bool:
    return (str(tool or "").lower() == "base_rate" or runner_tool(tool) == "base_rate"
            or is_run_tool_command(tool, inp, "base-rate"))


def is_news_search_call(tool: Optional[str], inp: Any = None) -> bool:
    """B's news search: the runner's tool, or (records before runner-v0.12) the one plain ``run-tool news-search`` command."""
    return runner_tool(tool) == "news_search" or is_run_tool_command(tool, inp, "news-search")


def texts_from_calls(calls: Iterable[dict]) -> list[str]:
    """The result texts of the producing calls (transcript calls or tool-log rows with a ``result``). An answer of a real
    base-rate call starts with BR_TAG; the tag is taken out of every other text."""
    out = []
    for c in producing_calls(calls):
        if not c.get("result"):
            continue
        t = str(c.get("result")).replace(BR_TAG, "[tag removed]")
        out.append(BR_TAG + t if is_base_rate_call(c.get("tool"), c.get("input")) else t)
    return out


def n_in_texts(n: Any, texts: Iterable[str]) -> bool:
    """Does ``n`` occur as a number of its own (not inside a longer number, a decimal or a date/time) in one of ``texts``?"""
    if not isinstance(n, int) or isinstance(n, bool):
        return False
    pat = re.compile(rf"(?<![\d.,:/-]){n}(?![\d:/-]|[.,]\d)")
    return any(pat.search(t or "") for t in texts)


def tool_outputs_for_run(folder) -> Optional[list[str]]:
    """The producing outputs of a stored run: the full results from ``transcript.jsonl`` when it holds tool calls, else the
    excerpts in ``tool_log.jsonl``. None when the folder has neither file (nothing to compare with)."""
    folder = Path(folder)
    tr, tl = folder / "transcript.jsonl", folder / "tool_log.jsonl"
    if tr.is_file():
        from .runners.transcript import parse_run  # lazy: L1 itself needs no runner code
        calls = parse_run(folder).calls
        if calls:
            return texts_from_calls(calls)
    if tl.is_file():
        rows = []
        for line in tl.read_text(encoding="utf-8", errors="replace").split("\n"):  # not splitlines() (B2-S1)
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict):
                rows.append(d)
        return texts_from_calls(rows)
    return [] if tr.is_file() else None


# --------------------------------------------------------------------------- D-88.2: the runner fills the base-rate block
def _json_obj(text: str) -> Optional[dict]:
    t = (text or "").strip()
    for cand in (t, t[t.find("{"):t.rfind("}") + 1] if "{" in t else ""):
        if not cand:
            continue
        try:
            d = json.loads(cand)
        except ValueError:
            continue
        if isinstance(d, dict):
            return d
    return None


def _when(x: Any):
    from datetime import datetime, timezone
    try:
        d = datetime.fromisoformat(str(x).replace("Z", "+00:00"))
        return d.astimezone(timezone.utc) if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _query_ok(d: dict, as_of: Any = None, event: Optional[str] = None) -> bool:
    """The answer's query is the one it claims (query_hash = hash(query)), made as of the record's as_of and with the
    record's own event excluded."""
    q = d.get("query")
    if not isinstance(q, dict):
        return False
    from .signals.base_rate import query_hash
    if query_hash(q) != d.get("query_hash"):
        return False
    if as_of is not None and (_when(q.get("as_of")) is None or _when(q.get("as_of")) != _when(as_of)):
        return False
    if event and str(event).upper() not in [str(e).upper() for e in q.get("exclude_events") or []]:
        return False
    return True


def base_rate_outputs(texts: Iterable[str], as_of: Any = None, event: Optional[str] = None) -> list[dict]:
    """The answers of the real base-rate tool among a run's tool outputs (``texts_from_calls``: they start with BR_TAG), in
    order: JSON with n, n_yes, p0, query and query_hash, whose query hashes to query_hash and (when given) has the record's
    as_of and excludes its own event (F3-M3)."""
    out = []
    for t in texts or []:
        if not (t or "").startswith(BR_TAG):
            continue
        d = _json_obj(t[len(BR_TAG):])
        if d and all(k in d for k in ("n", "n_yes", "p0", "query_hash")) and isinstance(d["n"], int) \
                and _query_ok(d, as_of, event):
            out.append(d)
    return out


def p0_consistent(p0: float, out: dict, tol: float = P0_TOL) -> bool:
    """Apply D-89’s point tolerance, allowing for floating-point rounding at the boundary."""
    rate = out.get("p0")
    return isinstance(rate, (int, float)) and abs(p0 - rate) <= tol + math.ulp(1.0)


def fill_base_rate(raw: dict, mode: str, texts: Iterable[str]) -> dict:
    """Copy the logged base-rate answer into ``raw["base_rate"]["tool"]`` and set ``base_rate.n`` to the tool's n, so the
    model cannot type those numbers (D-88.2). The answer used: the one whose p0 is nearest the
    record's p0, the later one on a tie. stale_anchor: nothing to fill (its prior is the task's anchor). Returns a note."""
    br = raw.get("base_rate") if isinstance(raw, dict) else None
    if mode == "stale_anchor" or not isinstance(br, dict):
        return {"base_rate_filled": False, "base_rate_fill": "stale_anchor: the anchor is the prior" if mode == "stale_anchor"
                else "no base_rate object"}
    q = raw.get("question") if isinstance(raw.get("question"), dict) else {}
    outs = base_rate_outputs(texts, raw.get("as_of"), q.get("event_ticker"))
    if not outs:
        br.pop("tool", None)
        return {"base_rate_filled": False, "base_rate_fill": "no base-rate tool output in this run"}
    try:
        p0 = float(br.get("p0"))
    except (TypeError, ValueError):
        p0 = outs[-1]["p0"]

    best = min(range(len(outs)), key=lambda i: (abs(p0 - outs[i]["p0"]), -i))
    o = outs[best]
    n_model = br.get("n") if isinstance(br.get("n"), int) and not isinstance(br.get("n"), bool) else None
    br["tool"] = {"n": o["n"], "k": o["n_yes"], "rate": o["p0"], "query": o.get("query"), "query_hash": o["query_hash"],
                  "rate_event_weighted": o.get("p0_event_weighted"), "ci95": o.get("ci95"),
                  "ci95_event_weighted": o.get("ci95_event_weighted"), "n_model": n_model, "filled_by": "runner"}
    br["n"] = o["n"]
    return {"base_rate_filled": True, "base_rate_fill": f"answer {best + 1} of {len(outs)} (query {o['query_hash']})",
            "base_rate_n_model": n_model, "base_rate_p0_consistent": p0_consistent(p0, o)}
