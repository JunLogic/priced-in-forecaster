"""The third run of the Asia brief (and Darwin Port once more), with Claude Sonnet. Rules and purpose: eval/asia_brief/RUNLOG.md, "Third run".

    python scripts/asia_brief/run_sonnet.py --questions FILE --out DIR --snapshot DIR --max-calls 100 [--lanes 2] [--only slug,slug]

* A question with a finished result is never asked again, valid or not. A run cut by the usage limit, a cap or a kill goes on where it stopped: finished steps are kept.
* A technical fault (no whole answer came back) is tried once more. Every call is counted in ``calls.json`` before it is made; at ``--max-calls`` nothing more is asked.
* It stops at 75% of the week (Arjun's rule until the live run of 28 December has ended) and at 85% of the five hours.
* It prints no forecast. Nothing is written to ``skill_data``.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.method.harness import compare as K, snapshot as S  # noqa: E402
from implied.method.harness.run4 import run_parts  # noqa: E402

LABEL = "Experimental forecast by a student project, made with an AI model (Claude Sonnet) and ordinary code. Nobody named here has endorsed it. Not advice."
FULL = {"five_hour": 0.85, "seven_day": 0.75}
ROOM = 7  # calls that one question needs at least: plan, choose, two counts, three judgements


class Cap(RuntimeError):
    """No call is left."""


def _read(p: Path, empty):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else empty


def full(seen: dict, now: float):
    return next((f"{x['used']:.0%} of the {w} allowance is used" for w, x in seen.items() if x["resets"] > now and x["used"] >= FULL.get(w, 0.95)), None)


def main(argv=None, ask=run_parts) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for x in ("questions", "out", "snapshot"):
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--max-calls", type=int, required=True)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = [x for x in a.only.split(",") if x]
    qs = [q for q in _read(Path(a.questions), {})["questions"] if not only or q["slug"] in only]
    snap = S.load(a.snapshot) if ask is run_parts else a.snapshot
    lock, calls, seen, state = threading.Lock(), _read(out / "calls.json", []), _read(out / "usage.json", {}), {"why": None}

    def log(**k):
        with lock, open(out / "runlog.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **k}, ensure_ascii=False) + "\n")
        print(k, flush=True)

    def counter(slug: str):
        def count(step):
            with lock:
                if len(calls) >= a.max_calls:
                    raise Cap(f"{a.max_calls} calls are used")
                calls.append([slug, str(step), round(time.time())])
                (out / "calls.json").write_text(json.dumps(calls), encoding="utf-8")
        return count

    def one(q: dict) -> None:
        d = out / q["slug"]
        for attempt in (1, 2):
            t0 = time.time()
            res = ask(snap, d, question_spec=q["spec"], model="claude", mode="live", votes=3, label=LABEL, counter=counter(q["slug"]))
            with lock:
                K.usage(res, seen)
                (out / "usage.json").write_text(json.dumps(seen), encoding="utf-8")
            why = K.trouble(res)
            if why:  # not an answer: keep it under another name, so that the finished steps are used again
                (d / "result.json").replace(d / f"result_{why}_{time.time_ns()}.json")
            log(slug=q["slug"], event=why or "finished", valid=res.get("valid"), failed=res.get("failed"), wall_s=round(time.time() - t0), attempt=attempt, calls=len(calls))
            if why == "limit":
                state["why"] = "the usage limit"
            if why != "fault":
                return

    todo = [q for q in qs if not (out / q["slug"] / "result.json").exists()]

    def lane() -> None:
        while True:
            with lock:
                state["why"] = state["why"] or full(seen, time.time()) or (todo and a.max_calls - len(calls) < ROOM and "too few calls left for another question") or None
                if state["why"] or not todo:
                    return
                q = todo.pop(0)
            try:
                one(q)
            except Cap as e:
                state["why"] = str(e)
                log(slug=q["slug"], event="cut", why=str(e))
            except Exception as e:  # noqa: BLE001 - one question may not stop the others
                log(slug=q["slug"], event="crash", error=f"{type(e).__name__}: {e}"[:500], trace=traceback.format_exc()[-1500:])
    ts = [threading.Thread(target=lane) for _ in range(a.lanes)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    left = [q["slug"] for q in qs if not (out / q["slug"] / "result.json").exists()]
    log(event="end", open=left, calls=len(calls), why=state["why"])
    return 0 if not left else 3


if __name__ == "__main__":
    raise SystemExit(main())
