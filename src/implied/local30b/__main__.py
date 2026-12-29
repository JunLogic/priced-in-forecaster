"""python -m implied.local30b supply | build | rehearse | technical | run | report | score | log-outcomes | final   (docs/method/LOCAL30B_BUILD.md)"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import run as Run, score as S

SNAPSHOTS = Path("E:/priced-in-pc/skill_data/snapshots")


def invented(text: str, form: dict, attempt: int) -> str:
    """The stand-in's answers: by hash, so that a rehearsal can be repeated. It fails now and then, as a model does."""
    from . import digest
    from .step import NONE, PUSH
    h = lambda *x: int(digest("stand-in", text, *x)[:8], 16)
    if h("break", str(attempt)) % 20 == 0:
        return '{"items": [{"id": "M1", "why": "cut o'
    out = []
    for i in form["properties"]["items"]["items"]["properties"]["id"]["enum"]:
        d = ("Yes", "No", "no effect", "no effect")[h(i) % 4]
        out.append({"id": i, "why": "An invented reason for a rehearsal.", "direction": d, "strength": NONE if d == "no effect" else list(PUSH)[h(i, "s") % 3]})
    return json.dumps({"items": out[1:] if h("leave out") % 25 == 0 else out})


def kalshi_answer(ticker: str) -> Optional[dict]:
    from .build import fetcher
    m = json.loads(fetcher().get(f"markets/{ticker}"))["market"]
    if m.get("status") not in ("finalized", "settled") or not m.get("result"):
        return None
    return {"result": m["result"] if m["result"] in ("yes", "no") else "void", "at": m.get("settlement_ts") or m.get("close_time")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.local30b", description=__doc__)
    sub = ap.add_subparsers(dest="do", required=True)
    for name in ("supply", "build", "rehearse", "technical", "run", "report", "score", "log-outcomes", "final"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True, type=Path, help="the folder of this run")
        if name in ("supply", "build"):
            p.add_argument("--snapshot", type=Path, help="default: the newest one")
    a = ap.parse_args(argv)
    if a.do in ("supply", "build"):
        import datetime as dt

        from ..method.harness import snapshot
        from .build import build
        snap = a.snapshot or snapshot.latest(SNAPSHOTS)
        made = dt.datetime.fromtimestamp(json.loads((snap / "snapshot.json").read_text(encoding="utf-8"))["as_of"], dt.timezone.utc)
        if a.do == "build" and dt.datetime.now(dt.timezone.utc) - made > dt.timedelta(hours=24):
            raise SystemExit("the snapshot is over a day old: the draw is made on the day of the run")
        out = build(snap, a.out, trial=a.do == "supply")
    elif a.do == "rehearse":
        if (a.out / "answers").exists():
            raise SystemExit("this folder has answers already: rehearse in a copy")
        if "rehears" not in a.out.resolve().name.lower():
            raise SystemExit("invented answers only go into a folder with 'rehearsal' in its name: the real one would then refuse the real run")
        out = Run.run(a.out, Run.StandIn(invented))
    elif a.do == "technical":
        out = {k: v for k, v in Run.technical(a.out).items()}
    elif a.do == "run":
        out = Run.run(a.out)
        print(out)
        return 0 if out == "done" else 75                        # 75: saved, start me again later (the GPU queue's word)
    elif a.do == "report":
        from .report import page
        (a.out / "report.html").write_text(page(a.out), encoding="utf-8")
        out = S.counts(a.out)
    elif a.do == "score":
        out = S.early(a.out)
    elif a.do == "log-outcomes":
        out = S.log_outcomes(a.out, kalshi_answer)
    else:
        out = S.final(a.out)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
