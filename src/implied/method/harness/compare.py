"""``python -m implied.method harness-compare run|score``: the second comparison of the old forecaster with the new one, on new questions
(docs/method/REPEAT_PLAN.md; what it does not name holds as in docs/method/COMPARE_PLAN.md).

**run** asks every question of the frozen bank with both versions and stops by itself. The same command goes on after any stop.

* Budget: ``bench.Cap`` counts every model call BEFORE it is made, repairs and second tries included, in the bank's ``runs.json``; call ``MAX_CALLS`` + 1 is never made.
  A new question starts only if ``ROOM`` calls are left for each question in progress.
* Balance: one topic after the other, and the old version goes first in every second question, so a run that is cut off leaves mixed pairs.
* A stop (usage limit, kill, crash) never pays twice: a finished answer is never asked again, and the new version keeps its finished steps.
* A technical fault (no answer came back) gets ONE second try, the same for both versions; three faults in a row stop the run. An answer that fails its own checks stays as it is.

**score** scans the stored runs of both versions with one scanner and compares them. It refuses while questions are open, and nothing runs after it.
``--rehearse <folder>`` does either with invented answers of a stand-in for ``claude``, in that folder only: no model, no account, no number that means anything.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

from . import HARNESS_VERSION, HARNESS_VERSION_PARTS, bench as B

BANK, OLD, NEW = "compare-repeat-20261226", "S+M", "V4+M"
MAX_CALLS, ROOM, LANES = 420, 14, 2  # 10 calls for each of the 42 questions
FULL = {"five_hour": 0.90, "seven_day": 0.75}  # no new question once this much of the account's allowance is used
STALE, AGAIN = 30 * 60, 3 * 3600  # seconds: a full reading older than STALE lets one question through for a fresh one, but not twice within AGAIN
NOT_BEFORE, NOT_AFTER = datetime(2026, 12, 26, 6, 0), datetime(2026, 12, 27, 10, 0)  # this PC's clock: no question is asked outside of these
BOOTS, SEED, MIN_PAIRS = 10_000, 20261226, 20
FROZEN = B.ROOT / "eval/method_v1/compare_repeat"
REAL = B.BENCH_ROOT
WAIT = 5.0
FAKE = B.ROOT / "tests/method/fake_claude.py"
QUEUE = Path(r"E:\priced-in-pc\gpu_queue")


def _read(p: Path, empty=None):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else empty


def _write(p: Path, obj) -> None:
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    q.replace(p)


def calls(d: Path) -> int:
    """The calls counted so far. The other lane may be writing the file at this moment; a file that stays unreadable stops the run."""
    for k in range(40):
        try:
            return (_read(d / "runs.json") or {"total": 0})["total"]
        except (ValueError, OSError):
            time.sleep(0.05)
    raise SystemExit(f"{d / 'runs.json'} cannot be read: the calls cannot be counted, so nothing is run")


def live_run(root: Path = QUEUE, now: Optional[datetime] = None, machine=None) -> Optional[str]:
    """Why the live experiment needs the PC and the account now, or None. The rule is the GPU queue's own (gpuq_pilot.verdict), read-only: it knows the calendar,
    the scheduled tasks and the end line in day.log. Unsure means wait."""
    try:
        if str(root / "app") not in sys.path:
            sys.path.insert(0, str(root / "app"))
        import gpuq_core
        import gpuq_pilot
        import gpuq_win
        m, seen = machine or gpuq_win.Machine(), {datetime.fromisoformat(k).date(): v for k, v in (_read(root / "pilot_days_seen.json") or {}).items()}
        return gpuq_pilot.verdict(now or datetime.now(), m.tasks(), m.day_log_text(), gpuq_core.Queue(root).released(), seen).no_start
    except Exception as e:  # noqa: BLE001
        return f"the state of the live experiment cannot be read ({type(e).__name__}: {e})"


def hold(now: Optional[datetime] = None) -> Optional[str]:
    """Why no question may be asked now: the plan's last hour has passed, or the live experiment comes first."""
    now = now or datetime.now()
    return f"the last hour for a question, {NOT_AFTER:%d %B %H:%M}, has passed" if now >= NOT_AFTER else live_run(now=now)


def _say(text: str) -> None:
    print(f"{datetime.now():%H:%M} {text}", flush=True)


# ------------------------------------------------------------------ before the start
def install(check_code: bool = True) -> Path:
    """The folder of the bank, filled from the committed files; refuses if the questions, the prices or the code are not the frozen ones."""
    d, frozen = B._bank_dir(BANK), _read(FROZEN / "frozen.json")
    d.mkdir(parents=True, exist_ok=True)
    for f in ("tasks.json", "frozen.json"):
        if not (d / f).exists():
            shutil.copyfile(FROZEN / f, d / f)
        elif (d / f).read_bytes() != (FROZEN / f).read_bytes():
            raise SystemExit(f"{d / f} is not the frozen file")
    B._load_bank(BANK)  # checks the SHA-256 of the questions
    if hashlib.sha256((Path(frozen["snapshot_path"]) / "rows.json.gz").read_bytes()).hexdigest() != frozen["prices_sha256"]:
        raise SystemExit("the price snapshot is not the frozen one")
    if check_code:
        git = lambda *a: subprocess.run(["git", "-C", str(B.ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
        if git("status", "--porcelain", "--", "src") or git("rev-parse", "HEAD:src") != frozen["src_tree"]:
            raise SystemExit("src is not the frozen code: nothing is run")
    if not (d / "runs.json").exists() and any((d / a.replace("+", "p")).exists() for a in (OLD, NEW)):
        raise SystemExit("runs.json is missing although runs exist: the calls cannot be counted, so nothing is run")
    return d


@contextlib.contextmanager
def only_one(d: Path):
    """One runner at a time. The system lets go of the lock when the process ends, however it ends; so what an earlier runner left behind may be cleared."""
    with open(d / "compare.lock", "a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("the comparison is already running") from None
        for p in [*d.glob("*/runner-*.lock"), d / "runs.lock"]:
            p.unlink(missing_ok=True)
        yield


# ------------------------------------------------------------------ one answer
def trouble(res: dict) -> Optional[str]:
    """None: an answer, good or bad, and it stays. "limit": the account's usage limit cut it. "fault": no whole answer came back, for a technical reason."""
    meta, first = res.get("meta") or {}, str((res.get("failed") or [""])[0])
    s = first[6:] if first.startswith("model_") else "exception" if first == "exception" else meta.get("votes_stopped")
    s = s or next((c["status"] for c in meta.get("calls") or [] if c.get("step") == "E-repair" and c.get("status") != "ok"), None)
    return None if not s else "limit" if s == "limit" else "fault"


def folder(arm: str, ticker: str) -> Path:
    return B._bank_dir(BANK) / arm.replace("+", "p") / ticker


def finished(arm: str, ticker: str) -> bool:
    return (folder(arm, ticker) / "result.json").is_file()  # what is not to be kept is renamed at once (``ask``) or at the next start (``tidy``)


def put_aside(d: Path) -> Optional[str]:
    """Renames a result that is not an answer, and says why. A second technical fault stays: the question is then lost."""
    res = _read(d / "result.json")
    why = trouble(res) if res else None
    if why == "fault" and (d / "result_fault.json").exists():
        return "lost"
    if why:
        (d / "result.json").replace(d / ("result_fault.json" if why == "fault" else f"result_limit_{time.time_ns()}.json"))
    return why


def tidy(tasks: Sequence[dict]) -> None:
    for t in tasks:
        for arm in (OLD, NEW):
            d = folder(arm, t["ticker"])
            if finished(arm, t["ticker"]):
                put_aside(d)
            for p in d.glob("steps/*/reply.json"):  # a reply older than its prompt answers another prompt: the step was asked again and cut
                if p.stat().st_mtime_ns < (p.parent / "prompt.txt").stat().st_mtime_ns:
                    p.replace(p.with_name(f"reply_old_{time.time_ns()}.json"))


def usage(res: dict, seen: dict, now: Optional[float] = None) -> dict:
    """The last reading of each of the account's windows, and when it was taken ("at"). A reading from before a window's reset says nothing any more (A5 stopped on one
    twice). A reset by hand keeps the window's end and lowers the figure, so a lower reading replaces one that is older than ``STALE``."""
    now = time.time() if now is None else now
    for c in (res.get("meta") or {}).get("calls") or []:
        for w, x in ((c.get("rate_limit") or {}).get("unifiedWindows") or {}).items():
            if not c.get("reused") and isinstance(x, dict) and isinstance(x.get("utilization"), (int, float)):
                new, old = {"used": float(x["utilization"]), "resets": float(x.get("resetsAt") or 0), "at": now}, seen.get(w)
                if not old or now - old.get("at", 0) > STALE or (new["resets"], new["used"]) >= (old["resets"], old["used"]):  # the other lane may have read it later
                    seen[w] = {**new, **({"tried": old["tried"]} if old and "tried" in old else {})}
    return seen


def too_full(seen: dict, now: float) -> Optional[str]:
    for w, x in seen.items():
        if x["resets"] > now and x["used"] >= FULL.get(w, 0.95):
            return f"{x['used']:.0%} of the {w.replace('_', '-')} allowance is used; it starts again at {datetime.fromtimestamp(x['resets']):%a %H:%M}"
    return None


def try_one(seen: dict, now: float) -> bool:
    """The allowance looks full, but every full reading is old: one question may go through to get a fresh one (after a reset by hand the old figure would stay for ever)."""
    full = [x for w, x in seen.items() if too_full({w: x}, now)]
    return bool(full) and all(now - x.get("at", 0) > STALE and now - x.get("tried", 0) > AGAIN for x in full)


# ------------------------------------------------------------------ the run
def plan_of(tasks: Sequence[dict]) -> list:
    """[(ticker, arms in turn)]: topics alternate, and the arm that goes first alternates."""
    return [(x, (OLD, NEW) if i % 2 == 0 else (NEW, OLD)) for i, x in enumerate(B.paired_order(tasks))]


def run(lanes: int = LANES, say=_say, ask=None, held=lambda: None) -> dict:
    d = B._bank_dir(BANK)
    if (d / "closed.json").exists():
        raise SystemExit("the comparison was scored: no question is asked any more")
    ask, tasks = ask or B.run_arm, B._load_bank(BANK)[0]["tasks"]
    with only_one(d):
        calls(d)  # an unreadable count ends it here
        tidy(tasks)
        todo = lambda: [(x, arms) for x, arms in plan_of(tasks) if not all(finished(a, x) for a in arms)]  # noqa: E731
        seen, state, lock = _read(d / "usage.json", {}), {"why": None, "faults": 0, "busy": 0, "trying": False}, threading.Lock()

        def stop(why: str) -> None:
            state["why"] = state["why"] or why

        def next_one(queue: list):
            while (got := pick(queue)) == "wait":  # the other lane is getting a fresh reading of the allowance
                time.sleep(WAIT)
            return got

        def pick(queue: list):
            with lock:
                now, trying = time.time(), False
                full = too_full(seen, now)
                if full and queue and not state["why"]:
                    if state["trying"]:
                        return "wait"
                    trying = not state["busy"] and try_one(seen, now)
                full = not trying and full or not state["why"] and queue and held()
                if full:
                    stop(full)
                if state["why"] or not queue:
                    return None
                if MAX_CALLS - calls(d) < ROOM * (state["busy"] + 1):
                    if not state["busy"]:
                        stop("budget")
                    return None
                if trying:
                    state["trying"] = True
                    seen.update({w: {**x, "tried": now} for w, x in seen.items() if too_full({w: x}, now)})
                    _write(d / "usage.json", seen)
                    say("the last reading of the allowance is old: one question goes through to get a fresh one")
                state["busy"] += 1
                return queue.pop(0)

        def one(k: int, x: str, arms: Sequence[str]) -> None:
            for arm in (a for a in arms if not finished(a, x)):
                t0 = time.time()
                ask(BANK, arm, 10 ** 6, True, [x], say=lambda m: None, max_total=MAX_CALLS, lane=f"-{k}")
                res = _read(folder(arm, x) / "result.json")
                with lock:
                    if res is None:
                        return stop("budget")
                    _write(d / "usage.json", usage(res, seen))
                    state["trying"] = False
                    why = put_aside(folder(arm, x))
                    state["faults"] = state["faults"] + 1 if why in ("fault", "lost") else 0
                    say(f"{x} {arm}: {why or 'done'} ({time.time() - t0:.0f} s), {calls(d)} of {MAX_CALLS} calls")  # never the forecast itself
                    if why == "limit":
                        return stop("the account's usage limit")
                    if state["faults"] >= 3:
                        return stop("three technical faults in a row: look at the last folders first")

        def lane(k: int, queue: list) -> None:
            try:
                while (got := next_one(queue)) is not None:
                    try:
                        one(k, *got)
                    finally:
                        with lock:
                            state["busy"] -= 1
                            state["trying"] = False
            except BaseException as e:  # noqa: BLE001 - it ends the run, and the last line says why
                traceback.print_exc()
                stop(f"{type(e).__name__}: {e}")
        for _ in range(2):  # the second round is the one second try after a technical fault
            queue = todo()
            ts = [threading.Thread(target=lane, args=(k, queue), daemon=True) for k in range(lanes)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            if state["why"]:
                break
        left = len(todo())
        out = {"pairs": len(tasks) - left, "open": left, "calls": calls(d), "stopped": state["why"] or ("all done" if not left else "budget")}
        _write(d / "last_stop.json", out)
        return out


# ------------------------------------------------------------------ the score
def reading(d: dict) -> str:
    if d["n"] < MIN_PAIRS:
        return f"too few pairs ({d['n']}) to say anything"
    lo, hi = d["kl_ci95"]
    if lo > 0:
        return "the new version is WORSE"
    if hi < 0:
        return "the new version is BETTER"
    return f"no clear difference; the new version is not worse by more than {hi:.3f}, and not better by more than {-lo:.3f}"


def compare(a: dict, b: dict, clusters: dict, leave_out: str, valid_only: bool = False) -> dict:
    """a minus b, on the questions where both gave a number and neither carries a flag that counts. Lower is better, so above 0 means that a is worse."""
    from ...live.score import _cluster_mean_ci
    bad = lambda r: r["q"] is None or valid_only and not r["valid"] or (r["leak"] if leave_out == "any" else "odds_pattern" in r["leak_kinds"])  # noqa: E731
    both = sorted(t for t in a if t in b and not bad(a[t]) and not bad(b[t]))
    out = {"n": len(both), "clusters": len({clusters.get(t, t) for t in both}), "a_nearer": sum(a[t]["kl"] < b[t]["kl"] for t in both)}
    for k in ("kl", "brier"):
        by: dict = {}
        for t in both:
            by.setdefault(clusters.get(t, t), []).append(a[t][k] - b[t][k])
        ci = _cluster_mean_ci(by, boots=BOOTS, seed=SEED)
        out.update({k: ci["mean"], f"{k}_ci95": ci["ci95"], f"{k}_a": statistics.fmean(a[t][k] for t in both) if both else None, f"{k}_b": statistics.fmean(b[t][k] for t in both) if both else None})
    return out


def score(stop_here: str = "", say=print) -> dict:
    d, tasks = B._bank_dir(BANK), B._load_bank(BANK)[0]["tasks"]
    with only_one(d):
        todo = [x for x, arms in plan_of(tasks) if not all(finished(a, x) for a in arms)]
        spent = calls(d)
        if todo and MAX_CALLS - spent >= ROOM and not stop_here and not (d / "closed.json").exists():
            raise SystemExit(f"{len(todo)} questions are open and {MAX_CALLS - spent} calls are left: finish the run first. If it can never go on, say so with --stop-here \"why\"; then no run is possible any more.")
        if not (d / "closed.json").exists():
            _write(d / "closed.json", {"at": B._now(), "open": todo, "calls": spent, "why": stop_here or ("all done" if not todo else "budget")})
        rows, _ = B.bank_rows(BANK, (OLD, NEW))
        old, new, first, cl = rows.get(OLD, {}), rows.get(NEW, {}), rows.get(B.FIRST, {}), _read(FROZEN / "clusters.json")
        kinds = lambda rs: {k: sorted(t for t, r in rs.items() if k in r["leak_kinds"]) for k in sorted({k for r in rs.values() for k in r["leak_kinds"]})}  # noqa: E731
        out = {"bank": BANK, "label": "SMOKE: distance to a hidden market price, not to an outcome", "closed": _read(d / "closed.json"), "versions": [HARNESS_VERSION, HARNESS_VERSION_PARTS],
               "answers": {n: {"runs": len(rs), "with a number": sum(r["q"] is not None for r in rs.values()), "passed their own checks": sum(r["valid"] for r in rs.values()), "flags": kinds(rs)}
                           for n, rs in (("old", old), ("new", new))},
               "main": compare(new, old, cl, "odds"), "every flag": compare(new, old, cl, "any"), "both passed their checks": compare(new, old, cl, "odds", True),
               "first judge only": compare(first, old, cl, "odds"), "rows": {"old": old, "new": new, "first": first}}
        out["result"], out["result with every flag"] = reading(out["main"]), reading(out["every flag"])
        out["the two rules agree"] = out["result"].split(";")[0] == out["result with every flag"].split(";")[0]
        _write(d / "score.json", out)
    say(out["label"])
    for n, x in out["answers"].items():
        say(f"{n}: {x['runs']} runs, {x['with a number']} with a number, {x['passed their own checks']} passed their own checks; flags " + (", ".join(f"{k} {len(v)}" for k, v in x["flags"].items()) or "none"))
    for name in ("main", "every flag", "both passed their checks", "first judge only"):
        x = out[name]
        f = lambda k: f"{x[k]:+.3f} [{x[k + '_ci95'][0]:+.3f}, {x[k + '_ci95'][1]:+.3f}]" if x["n"] else "-"  # noqa: E731
        say(f"{name}: new minus old, {x['n']} pairs: KL {f('kl')}, Brier {f('brier')}; new nearer on {x['a_nearer']}")
    say(f"RESULT: {out['result']}" + ("" if out["the two rules agree"] else f". The stricter leak rule says something else: {out['result with every flag']}"))
    return out


# ------------------------------------------------------------------ command line
def rehearse(root: Path) -> None:
    """From now on this process works in ``root`` and asks the stand-in instead of Claude."""
    from . import cli
    from .judge import ClaudeJudge
    if REAL.resolve() in (root.resolve(), *root.resolve().parents):
        raise SystemExit("a rehearsal needs a folder of its own")
    root.mkdir(parents=True, exist_ok=True)
    B.BENCH_ROOT = root
    cli.judge_backend = lambda model: ("claude", ClaudeJudge(exe=[sys.executable, "-I", str(FAKE), str(root)]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method harness-compare", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "score"))
    ap.add_argument("--rehearse", metavar="FOLDER", help="invented answers, in this folder only")
    ap.add_argument("--stop-here", default="", metavar="WHY", help="score: the run can never be finished")
    a = ap.parse_args(argv)
    if a.rehearse:
        rehearse(Path(a.rehearse))
    elif REAL != B.ROOT / "runs/harness/bench":  # another folder would begin a second count of the calls
        raise SystemExit("IMPLIED_HARNESS_ROOT is set: take it away first")
    elif a.what == "run" and datetime.now() < NOT_BEFORE:
        raise SystemExit(f"not before {NOT_BEFORE:%d %B %H:%M}")
    install(check_code=not a.rehearse)
    if a.what == "score":
        score(a.stop_here)
        return 0
    out = run(held=(lambda: None) if a.rehearse else hold)
    print(json.dumps(out, indent=1))
    return 0 if out["stopped"] in ("all done", "budget") else 3


if __name__ == "__main__":
    raise SystemExit(main())
