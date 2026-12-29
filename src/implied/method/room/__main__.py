"""``python -m implied.method.room tasks|run|score|page`` (docs/method/AUMANN_ROOM.md)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _say(text: str) -> None:
    try:
        from gpuq_job import progress
        progress(text)
    except ImportError:
        print(text, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method.room", description="The Aumann Room")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tasks", help="make the questions and their two halves")
    p.add_argument("--out", required=True)
    p.add_argument("--folder", action="append", default=[], help="a finished v0.4 forecast (repeat)")
    p.add_argument("--bank", help="a frozen benchmark bank")
    p.add_argument("--frozen", help="a folder with a frozen bank's tasks.json and frozen.json: code gathers the evidence from its snapshot")
    p.add_argument("--n", type=int, default=15, help="how many questions of the frozen bank")
    p.add_argument("--arm", default="V4+M", help="the bank's arm whose records hold the evidence")
    p = sub.add_parser("run", help="hold the conversations; start it again to go on")
    p.add_argument("--out", required=True)
    p.add_argument("--who", default="AB", choices=["A", "B", "AB"], help="A = Sonnet, B = the local model (only inside the GPU queue)")
    p.add_argument("--max-rounds", type=int, default=4)
    p.add_argument("--a-controls", type=int, default=0, help="ask Sonnet once more with no partner ('alone') on this many questions")
    p.add_argument("--sonnet-cap", type=int, required=True, help="the most lines the counter file may reach")
    p.add_argument("--counter", required=True)
    p.add_argument("--local-model", default="qwen3:30b-a3b")
    p.add_argument("--done", help="write this file when nothing is left to ask")
    p = sub.add_parser("score")
    p.add_argument("--out", required=True)
    p = sub.add_parser("page")
    p.add_argument("--out", action="append", required=True, help="room folders, the first is shown first")
    p.add_argument("--file", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "tasks":
        from . import tasks as T
        tasks, hidden, skipped = [], {}, {}
        for f in a.folder:
            t, h, why = T.from_folder(f)
            if t is None:
                skipped[Path(f).name] = why
            else:
                tasks.append(t)
                hidden.update({t["id"]: h} if h else {})
        if a.bank:
            t, h, s = T.from_bank(a.bank, a.arm)
            tasks, hidden, skipped = tasks + t, {**hidden, **h}, {**skipped, **s}
        if a.frozen:
            import hashlib
            from ..harness import snapshot as S
            d = Path(a.frozen)
            raw, frozen = (d / "tasks.json").read_bytes(), json.loads((d / "frozen.json").read_text(encoding="utf-8"))
            if hashlib.sha256(raw).hexdigest() != frozen["tasks_sha256"]:
                raise SystemExit("the bank is not the frozen one")
            b = json.loads(raw)
            a.bank = b["seed"]
            tasks, hidden, skipped = T.from_snapshot(b["tasks"], S.load(frozen["snapshot_path"]), a.n, say=lambda *x: print(*x, file=sys.stderr, flush=True))
        sha = T.write_tasks(a.out, tasks, hidden, skipped, a.bank or "folders")
        print(json.dumps({"questions": len(tasks), "with_price": len(hidden), "skipped": skipped, "sha256": sha, "halves": {t["id"]: t["halves"] for t in tasks}}, indent=1))
        return 0
    if a.cmd == "run":
        from .talk import Local, Room, Sonnet
        try:
            from gpuq_job import STOPPED, should_stop
        except ImportError:
            STOPPED, should_stop = 75, lambda: False
        local = Local(a.local_model)
        room = Room(a.out, Sonnet(a.counter, a.sonnet_cap), local, a.max_rounds, a_controls=a.a_controls, say=_say, should_stop=should_stop)
        try:
            res = room.run(a.who)
        finally:
            local.close()
        print(json.dumps(res), flush=True)
        if res["stopped"]:
            return STOPPED if should_stop() else 3
        if a.done and not res["open"]:
            Path(a.done).write_text(json.dumps(res), encoding="utf-8")
        return 0
    if a.cmd == "score":
        from .score import report
        rep = report(a.out)
        (Path(a.out) / "score.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
        return 0
    from .page import build
    build(a.out, a.file)
    print(a.file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
