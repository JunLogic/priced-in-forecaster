"""Label the Kalshi cohort's candidate pairs with Claude Haiku (D-60), in the pre-registered labels-v1 setup
"large-compact": 73 groups per call, effort high, compact format, ``claude -p`` with tools off.

    python -I run_haiku_kalshi.py --plan     # pairs, calls and estimates; calls no model
    python -I run_haiku_kalshi.py --check    # the 280 hand-judged rows (checked against Claude, not human)
    python -I run_haiku_kalshi.py            # every pair of pairs_to_label.json; resumable; rerun to continue

Progress: ``E:\\priced-in-pc\\kalshi_labels_progress_haiku.json``. Done marker:
``E:\\priced-in-pc\\kalshi_labels_haiku_done.json``. Labels, attempt log, lock and console log:
``runs\\kalshi_confirm\\labels\\``. ``kalshi.db`` and ``pm.db`` are hash-checked before and after; markets are read
only through the sealed loader. A prompt holds titles, rules, event titles, other titles in each event and listing
dates: no price, volume, outcome, settlement or close time.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src")]

import claude_cli  # noqa: E402
import label_engine as eng  # noqa: E402
from implied.data.models import to_ts  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
KALSHI_DB, PM_DB = WORK / "kalshi.db", WORK / "pm.db"
DB_SHA256 = {PM_DB: "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5",
             KALSHI_DB: "552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106"}
CONFIRM = ROOT / "eval" / "signal_confirm"
RUNS = ROOT / "runs" / "kalshi_confirm" / "labels"
PROGRESS = WORK / "kalshi_labels_progress_haiku.json"
DONE = WORK / "kalshi_labels_haiku_done.json"
LABELS = RUNS / "labels_haiku.jsonl"
ATTEMPTS = RUNS / "attempts_haiku.jsonl"
LOCK = RUNS / "haiku.lock"
LOG = RUNS / "runner.log"
WINDOW = ("2026-09-01", "2026-11-23")  # the cohort's window world (build_cohort.FIRST, LAST)

# The pre-registered labels-v1 pick (label-bakeoff eval/labels_v1/grid/choice.json).
PER_CALL, EFFORT, RATIO = 73, "high", 0.4213480764175662
VARIANT = "large-compact-73t-high"
TOKENS_PER_PAIR, SECONDS_PER_PAIR = 565, 0.83  # labels-v1 rates of that variant
LEAK_FLAG = 2

RELATION_ROWS = ROOT / "docs" / "build" / "KALSHI_RELATION_SAMPLE.csv"  # PR 3, 80 rows
CROSS_ROWS = ROOT / "docs" / "build" / "KALSHI_CROSS_SERIES_SAMPLE.csv"  # PR 3b, 200 rows
CROSS_WITHIN_KEY = 74  # KALSHI_STRUCTURE.md 9.5: a missed key inside one series, marked NOT cross-series
CROSS_BORDERLINE = 39  # not counted as a key there


def say(text: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
    if sys.stdout is not None:  # pythonw has no console
        print(line, flush=True)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def check_dbs(when: str) -> None:
    for path, want in DB_SHA256.items():
        got = sha256(path)
        say(f"{path.name} SHA-256 {when}: {got}")
        if got != want:
            raise eng.Stop(3, f"{path.name} hash {when} differs from {want}")


def cohort_pairs(confirm: Path = CONFIRM) -> tuple[list, dict]:
    """[(target, candidate, first as-of, same event)] of ``pairs_to_label.json``, checked against ``cohort.json``."""
    head = json.loads((confirm / "cohort.json").read_text(encoding="utf-8"))
    for name, key in (("pairs_to_label.json", "pairs_to_label_sha256"), ("tasks.json", "tasks_sha256")):
        if sha256(confirm / name) != head[key]:
            raise eng.Stop(3, f"{name} does not match the hash recorded in cohort.json")
    body = json.loads((confirm / "tasks.json").read_text(encoding="utf-8"))
    same: dict = {}
    for t in body["tasks"]:
        for c in body["contexts"][t["task_id"]]["candidates"]:
            same[(t["target_id"], c["id"], t["as_of"])] = c["same_event"]
    pairs = json.loads((confirm / "pairs_to_label.json").read_text(encoding="utf-8"))["pairs"]
    out = [(t, c, to_ts(day), same[(t, c, to_ts(day))]) for t, c, day in pairs]
    return out, {"pairs_to_label_sha256": head["pairs_to_label_sha256"], "tasks_sha256": head["tasks_sha256"]}


def check_rows() -> list:
    """The 280 hand-judged rows: [{set, n, as_of, target, clue, key, scope, borderline}]."""
    out = []
    with open(RELATION_ROWS, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.append({"set": "pr3-80", "n": int(r["n"]), "as_of": r["as_of"], "target": r["target_id"],
                        "clue": r["clue_id"], "key": r["answer_key"] == "1", "scope": r["key_scope"],
                        "borderline": False})
    with open(CROSS_ROWS, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            n = int(r["n"])
            cross = r["judgement"] == "CROSS_SERIES_ANSWER_KEY"
            key = cross or n == CROSS_WITHIN_KEY
            out.append({"set": "pr3b-200", "n": n, "as_of": r["as_of"], "target": r["target_id"], "clue": r["clue_id"],
                        "key": key, "scope": "cross-series" if cross else "within-series" if key else "",
                        "borderline": n == CROSS_BORDERLINE})
    return out


def load_world():
    from implied.data.kalshi_world import load_kalshi_world

    return load_kalshi_world(KALSHI_DB, window=WINDOW)


def build_groups(world, pairs: list) -> list:
    cache: dict = {}

    def text_of(market_id, as_of):
        if (market_id, as_of) not in cache:
            cache[(market_id, as_of)] = eng.market_text(world, market_id, as_of)
        return cache[(market_id, as_of)]

    return eng.ordered_groups(pairs, text_of)


def plan(groups: list) -> dict:
    """Calls, prompt sizes and the estimate from the labels-v1 rates. Calls no model."""
    pending, calls, chars = list(groups), [], 0
    while pending:
        batch = eng.next_batch(pending, PER_CALL, RATIO)
        pending = pending[len(batch):]
        prompt = eng.prompt_of(batch)
        calls.append(eng.estimate(prompt, RATIO))
        chars += len(prompt)
    pairs = sum(len(g["pairs"]) for g in groups)
    return {"pairs": pairs, "groups": len(groups), "calls": len(calls),
            "largest_prompt_tokens_est": round(max(calls)), "input_tokens_est_from_prompts": round(sum(calls)),
            "total_tokens_est_labels_v1_rate": pairs * TOKENS_PER_PAIR,
            "hours_est_labels_v1_rate": round(pairs * SECONDS_PER_PAIR / 3600, 2),
            "minimum_calls": math.ceil(len(groups) / PER_CALL)}


def job_of(tag: str, groups: list, labels: Path, attempts: Path, progress: Path) -> eng.Job:
    return eng.Job(tag=tag, variant=VARIANT, groups=groups, labels=str(labels), attempts=str(attempts),
                   progress=str(progress), per_call=PER_CALL, effort=EFFORT, ratio=RATIO)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(mid - half, 0.0), min(mid + half, 1.0)


def score_check(rows: list, said: dict, structural: set) -> dict:
    """``said`` = {(target, clue): label}. ``structural``: the (set, n) rows the structure rules label by themselves."""
    def block(part: list) -> dict:
        keys = [r for r in part if r["key"]]
        got = Counter(said.get((r["target"], r["clue"]), "MISSING") for r in keys)
        others = Counter(said.get((r["target"], r["clue"]), "MISSING") for r in part if not r["key"])
        caught, leaked = got["EQUIVALENT"] + got["BOUND"], got["CLUE"] + got["UNRELATED"]
        lo, hi = wilson(leaked, len(keys)) if keys else (0.0, 1.0)
        return {"rows": len(part), "keys": len(keys), "caught": caught, "leaked": leaked,
                "leaked_as_clue": got["CLUE"], "leaked_as_unrelated": got["UNRELATED"],
                "keys_invalid_or_missing": len(keys) - caught - leaked,
                "leak_rate": round(leaked / len(keys), 4) if keys else None,
                "leak_rate_wilson95": [round(lo, 4), round(hi, 4)],
                "keys_by_haiku_label": dict(sorted(got.items())),
                "non_keys": sum(others.values()), "non_keys_called_key": others["EQUIVALENT"] + others["BOUND"],
                "non_keys_by_haiku_label": dict(sorted(others.items()))}

    left = [r for r in rows if (r["set"], r["n"]) not in structural]
    listed = [{**{k: r[k] for k in ("set", "n", "target", "clue", "scope")},
               "haiku": said.get((r["target"], r["clue"]), "MISSING"),
               "structural_rules_label_it": (r["set"], r["n"]) in structural} for r in rows if r["key"]]
    return {"note": "checked against Claude hand judgements, not human",
            "all_rows": block(rows), "rows_the_structure_rules_leave_to_haiku": block(left),
            "by_set": {s: block([r for r in rows if r["set"] == s]) for s in ("pr3-80", "pr3b-200")},
            "hand_keys": listed,
            "borderline_row_not_counted": [{"set": r["set"], "n": r["n"],
                                            "haiku": said.get((r["target"], r["clue"]), "MISSING")}
                                           for r in rows if r["borderline"]],
            "leak_flag_threshold": LEAK_FLAG}


def run_check() -> int:
    from implied.forecaster import kalshi_structure as ks

    base = RUNS / "check"
    with eng.Lock(str(base / "check.lock")):
        check_dbs("before the check set")
        rows = check_rows()
        world = load_world()
        absent = [r for r in rows if r["target"] not in world.markets or r["clue"] not in world.markets]
        if absent:
            raise eng.Stop(3, f"{len(absent)} check rows name a market outside the window world")
        pairs, structural = {}, set()
        for r in rows:
            t = to_ts(r["as_of"])
            same = r["clue"] in set(world.index.siblings(r["target"], t))
            pairs.setdefault((r["target"], r["clue"]), (r["target"], r["clue"], t, same))
            if ks.label(world, r["target"], r["clue"], t)[0] is not None:
                structural.add((r["set"], r["n"]))
        groups = build_groups(world, list(pairs.values()))
        del world
        gc.collect()
        say(f"check set: {len(rows)} rows, {len(pairs)} pairs, {plan(groups)}")
        job = job_of("haiku-kalshi-check", groups, base / "labels_check.jsonl", base / "attempts_check.jsonl",
                     base / "progress_check.json")
        engine = eng.Engine(job, say=say)
        left = engine.run()
        said = {(r["target_id"], r["candidate_id"]): r["label"] for r in eng.read_rows(job.labels)}
        result = score_check(rows, said, structural)
        calls = [c for c in eng.read_rows(job.attempts) if c["status"] == "reply"]
        used = [t for t in map(claude_cli.tokens_of, calls) if t]
        result["run"] = {"variant": VARIANT, "model": claude_cli.MODEL, "pairs": len(pairs), "unlabelled": left,
                         "calls": len(calls), "input_tokens": sum(t["input"] for t in used),
                         "output_tokens": sum(t["output"] for t in used),
                         "thinking_tokens": sum(t["thinking"] for t in used),
                         "seconds": round(sum(c.get("wall_s") or 0 for c in calls), 1)}
        eng.write_atomic(str(CONFIRM / "labels_check.json"), result)
        check_dbs("after the check set")
        say(f"check set: all rows {result['all_rows']}")
    return 0


def done_marker(groups: list, inputs: dict, engine) -> dict:
    rows = eng.read_rows(str(LABELS))
    wanted = {(g["target_id"], p["candidate_id"]) for g in groups for p in g["pairs"]}
    mine = [r for r in rows if (r["target_id"], r["candidate_id"]) in wanted]
    calls = [c for c in eng.read_rows(str(ATTEMPTS)) if c["status"] == "reply"]
    used = [t for t in map(claude_cli.tokens_of, calls) if t]
    return {"runner": "kalshi-haiku", "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "variant": VARIANT,
            "model": claude_cli.MODEL, "pairs": len(wanted), "labelled": len(mine),
            "labels_by_class": dict(sorted(Counter(r["label"] for r in mine).items())),
            "labels_file": str(LABELS), "labels_sha256": sha256(LABELS), **inputs,
            "calls": len(calls), "input_tokens": sum(t["input"] for t in used),
            "output_tokens": sum(t["output"] for t in used), "thinking_tokens": sum(t["thinking"] for t in used),
            "call_hours": round(sum(c.get("wall_s") or 0 for c in calls) / 3600, 2),
            "limit_wait_hours_this_start": round(engine.waited / 3600, 2),
            "db_sha256_checked_before_and_after": {p.name: h for p, h in DB_SHA256.items()}}


def run_all() -> int:
    if DONE.exists():
        say(f"{DONE} exists: nothing to do")
        return 0
    engine = None
    try:
        with eng.Lock(str(LOCK)):
            eng.keep_awake()
            say(f"runner start, pid {os.getpid()}")
            job = job_of("haiku-kalshi", [], LABELS, ATTEMPTS, PROGRESS)
            engine = eng.Engine(job, say=say)
            engine.progress(status="checking database hashes")
            check_dbs("before")
            pairs, inputs = cohort_pairs()
            engine.progress(status="loading the Kalshi window world")
            world = load_world()
            job.groups = build_groups(world, pairs)
            del world
            gc.collect()
            say(f"plan: {plan(job.groups)}")
            left = engine.run()
            check_dbs("after")
            if left:
                raise eng.Stop(1, f"{left} pairs left unlabelled")
            eng.write_atomic(str(DONE), done_marker(job.groups, inputs, engine))
            engine.progress(status="finished", exit_code=0)
            say(f"finished: done marker {DONE}")
            try:
                import merge_labels

                merge_labels.main([])
                say("merge written")
            except (Exception, SystemExit) as e:  # the labels are safe; the merge can be run by hand
                say(f"merge failed: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
        return 0
    except eng.Stop as s:
        say(f"stopped (exit {s.code}): {s.reason}")
        if engine and s.code != 4:
            engine.progress(status=f"stopped: {s.reason}", exit_code=s.code)
        return s.code
    except Exception as e:  # unattended: record the crash
        say(f"crashed: {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
        if engine:
            engine.progress(status=f"crashed: {type(e).__name__}: {e}", exit_code=1)
        return 1


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.plan:
        pairs, _ = cohort_pairs()
        say(f"plan: {plan(build_groups(load_world(), pairs))}")
        return 0
    if args.check:
        try:
            return run_check()
        except eng.Stop as s:
            say(f"check set stopped (exit {s.code}): {s.reason}")
            return s.code
    return run_all()


if __name__ == "__main__":
    sys.exit(main())
