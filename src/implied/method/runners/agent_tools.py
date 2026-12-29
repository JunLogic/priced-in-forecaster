"""``python -m implied.method run-tool base-rate|news-search ...``: the comparison tools for the frontier arm (D-88.1).

The same code G0 calls natively (``local_tools.base_rate_tool`` and ``local_tools.NewsSearch``), driven by the run file
(``IMPLIED_METHOD_RUN_FILE``, as kalshi-tool): the RUNNER's as_of, the task's own event and the denied events are applied, the
model never sets them; in hidden_price/stale_anchor ``--open-price`` is refused; news hits on the deny list are dropped.

    run-tool base-rate "<question>" --horizon-days N [--category C] [--series S]
    run-tool news-search "<key words>"

Output: base-rate = the JSON answer (with ``query`` and ``query_hash``: the runner copies it into ``base_rate.tool``);
news-search = a ``Links: [...]`` line (logged as listed pages) and one snippet per hit.

Since runner-v0.12 (D-92.1) B calls these two functions through the MCP server ``tool-server`` (``tool_server.py``) and no Bash
rule allows ``run-tool`` any more. The command stays for the records made before (L1 can still read their transcripts).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from .kalshi_tool import RUN_FILE_ENV
from .local_tools import answer_news

__all__ = ["main", "task_from_run_file", "task_view"]


def task_from_run_file() -> dict:
    path = os.environ.get(RUN_FILE_ENV)
    if not path:
        raise RuntimeError("run-tool works only inside an agent run (no run file)")
    return task_view(json.loads(Path(path).read_text(encoding="utf-8")))


def task_view(cfg: dict) -> dict:
    """What the tools need from a run file: the runner's facts, never the model's."""
    return {"mode": cfg.get("mode"), "as_of": cfg.get("as_of"), "event_ticker": cfg.get("event_ticker"),
            "denied_events": cfg.get("denied_events") or [], "news_src": cfg.get("news_src"),
            "news_index": cfg.get("news_index"), "news_coverage": cfg.get("news_coverage")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="python -m implied.method run-tool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base-rate")
    b.add_argument("question")
    b.add_argument("--horizon-days", type=float, required=True)
    b.add_argument("--category")
    b.add_argument("--series")
    b.add_argument("--open-price", type=float)
    n = sub.add_parser("news-search")
    n.add_argument("words", nargs="+")
    try:
        a = ap.parse_args(args)
    except SystemExit as e:
        return int(e.code or 0) and 2
    try:
        task = task_from_run_file()
    except (RuntimeError, OSError, ValueError) as e:
        print(json.dumps({"error": {"code": "no_run", "message": str(e)}}))
        return 2
    if a.cmd == "base-rate":
        from .local_tools import base_rate_tool
        _, out, bad = base_rate_tool({"question": a.question, "horizon_days": a.horizon_days, "category": a.category,
                                      "series": a.series, "open_price": a.open_price}, task)
        sys.stdout.buffer.write((out + "\n").encode("utf-8"))
        return 2 if bad else 0
    if not task.get("news_src"):
        print("error: this run has no news search")
        return 2
    from .local_tools import NewsSearch
    try:
        hits = NewsSearch(task["news_src"], index=task.get("news_index"))(" ".join(a.words), as_of=task["as_of"])
    except (RuntimeError, OSError, ValueError) as e:
        print(f"error: {e}"[:400])
        return 1
    sys.stdout.buffer.write((answer_news(hits, task["mode"]) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
