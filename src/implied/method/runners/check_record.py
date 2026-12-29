"""``python -m implied.method check-record record.json``: L1 on ONE record file, in the few lines an agent needs.

``check`` reads JSONL (one record per line); an agent writes one pretty-printed object. Same checks, same exit codes
(0 pass, 1 fail, 2 unreadable). Inside an agent run the record is also compared with its Task (``task_match``) and its URLs
with the pages of this run's transcript (``sources_retrieved``) and its base-rate n with the run's tool outputs
(``base_rate_provenance``), as the runner does at the end (D-87.5): the agent can still repair."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from ..l1 import check_records
from ..provenance import SETUP_TOOL, fill_base_rate, texts_from_calls
from .kalshi_tool import RUN_FILE_ENV
from .transcript import parse_run, record_tool_calls

TASK_FILE = "task.json"  # the agent view, next to kalshi_run.json


def run_context(rec: dict, outputs: Optional[dict] = None) -> Optional[dict]:
    """``tasks`` for ``check_records`` when this is an agent run, else None. Puts the run's real retrieval and tool log in
    ``rec`` (marked complete, as the runner will) and, in ``outputs``, its producing tool outputs under the record's id."""
    run_file = os.environ.get(RUN_FILE_ENV)
    if not run_file or not (task_file := Path(run_file).parent / TASK_FILE).exists():
        return None
    task = json.loads(task_file.read_text(encoding="utf-8"))
    transcript = task_file.with_name("transcript.jsonl")
    if isinstance(rec, dict) and isinstance(rec.get("log"), dict) and transcript.exists():
        t = parse_run(transcript.parent)
        rec["log"]["retrieval_log"] = t.retrieval_log(task["mode"])
        rec["log"]["tool_calls"] = [{"tool": SETUP_TOOL, "input": {"by": "check-record"}}]
        rec["log"]["tool_calls"] += record_tool_calls(t.tool_log())
        texts = texts_from_calls(t.calls)
        fill_base_rate(rec, task["mode"], texts)  # as the runner will (D-88.2): the agent sees the same base_rate_tool check
        if outputs is not None:
            outputs[str(rec.get("record_id"))] = texts
    return {task["task_id"]: task}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0].startswith("-"):
        print("usage: python -m implied.method check-record <record.json>", file=sys.stderr)
        return 2
    try:
        rec = json.loads(Path(args[0]).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        print(json.dumps({"pass": False, "failed": {"json": str(e)}}))
        return 2
    outputs: dict = {}
    rep = check_records([rec], tasks=run_context(rec, outputs), outputs=outputs)["records"][0]
    print(json.dumps({"pass": rep["pass"], "failed": {k: v["detail"] for k, v in rep["checks"].items() if not v["ok"]},
                      "warnings": [f"{w['check']}: {w['detail']}" for w in rep["warnings"]],
                      "ok": [k for k, v in rep["checks"].items() if v["ok"]]}, indent=1))
    return 0 if rep["pass"] else 1
