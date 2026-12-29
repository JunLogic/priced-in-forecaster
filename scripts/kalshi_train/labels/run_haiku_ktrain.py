"""Label the Kalshi TRAINING pairs with Claude Haiku (Prompt 21): a copy of the PR 5 runner
(``scripts/kalshi_confirm/labels/run_haiku_kalshi.py``) pointed at ``eval/kalshi_train/pairs_to_label.json``.

    python -I run_haiku_ktrain.py --plan             # pairs, calls and estimates; calls no model
    python -I run_haiku_ktrain.py --prepare          # pair texts from the two window worlds (no model)
    python -I run_haiku_ktrain.py --smoke            # 20 seeded pairs, 2 calls, separate files
    python -I run_haiku_ktrain.py --worker 0         # worker 0 of 2 (disjoint halves); resumable; rerun to continue
    python -I run_haiku_ktrain.py --worker 1
    python -I run_haiku_ktrain.py --finish           # join the halves, done marker, merge (each worker runs it too)

UNCHANGED from PR 5 (imported, not copied): the frozen compact prompt and rubric, the parser, the labels-v1 setup
"large-compact" (73 groups per call, effort high), grouping, batching, the retry, the lock, the attempt log, the
30-minute sleep on a usage limit, the error back-off (``label_engine``, ``claude_cli``, ``frozen_prompts``) and the
D-60 merge (``merge_labels.merge``).

New here: (1) pair texts come from the window world of each pair's split (TRAIN 2025-07-01..2026-08-24, TUNE the
cohort window), as PR 5 took them from the cohort's window world; they are built once into
``runs/kalshi_train/labels/texts.json``. (2) Two workers label disjoint halves (targets split with seed 20261208),
each with its own labels file, attempt log, lock, console log and progress file; the second to finish joins the
halves into ``labels_haiku.jsonl``, writes the done marker and runs the merge.

Progress: ``E:\\priced-in-pc\\ktrain_labels_progress.json`` (both workers) and ``..._w0.json`` / ``..._w1.json``.
Done marker: ``E:\\priced-in-pc\\ktrain_labels_done.json``. A prompt holds titles, rules, event titles, other titles
in each event and listing dates: no price, volume, outcome, settlement or close time.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PR5 = ROOT / "scripts" / "kalshi_confirm" / "labels"
sys.path[:0] = [str(PR5), str(ROOT / "src")]

import claude_cli  # noqa: E402
import label_engine as eng  # noqa: E402
import merge_labels  # noqa: E402
import run_haiku_kalshi as pr5  # noqa: E402  (constants and the plan/estimate code of PR 5)
from implied.data.models import to_ts  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
TRAIN_DIR = ROOT / "eval" / "kalshi_train"
RUNS = ROOT / "runs" / "kalshi_train" / "labels"
PROGRESS = WORK / "ktrain_labels_progress.json"
DONE = WORK / "ktrain_labels_done.json"
LABELS = RUNS / "labels_haiku.jsonl"
TEXTS = RUNS / "texts.json"
MERGED = ROOT / "runs" / "kalshi_train" / "labels_merged.json"
MERGED_SUMMARY = TRAIN_DIR / "labels_merged_summary.md"
WORKERS, SPLIT_SEED = 2, 20261208
SMOKE_PAIRS, SMOKE_CALLS, SMOKE_MAX_INVALID = 20, 2, 0.05
WINDOWS = {"train": ("2025-07-01", "2026-08-24"), "tune": ("2026-09-01", "2026-11-23")}
TUNE_FROM = to_ts("2026-09-01")
TOKENS_PER_PAIR, SECONDS_PER_PAIR = 718, 0.8  # PR 5 measured rates (Prompt 21)


def worker_paths(k: int) -> dict:
    return {"labels": RUNS / f"labels_haiku.w{k}.jsonl", "attempts": RUNS / f"attempts_haiku.w{k}.jsonl",
            "lock": RUNS / f"haiku.w{k}.lock", "log": RUNS / f"runner.w{k}.log",
            "progress": WORK / f"ktrain_labels_progress_w{k}.json", "done": RUNS / f"worker{k}_done.json"}


LOG = [RUNS / "runner.log"]


def say(text: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(LOG[0], "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
    if sys.stdout is not None:
        print(line, flush=True)




def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


# ------------------------------------------------------------------ inputs
def manifest(train_dir: Path = TRAIN_DIR) -> dict:
    return json.loads((train_dir / "build_summary.json").read_text(encoding="utf-8"))


def file_of(entry: dict) -> Path:
    return ROOT / entry["path"]


def train_pairs(train_dir: Path = TRAIN_DIR) -> tuple[list, dict]:
    """[(target, candidate, first as-of, same event)] of ``pairs_to_label.json``, checked against the build hashes."""
    files = manifest(train_dir)["files"]
    for name, entry in files.items():
        if sha256(file_of(entry)) != entry["sha256"]:
            raise eng.Stop(3, f"{name} does not match the hash in build_summary.json")
    same: dict = {}
    for name in ("tasks_train.json", "tasks_tune.json"):
        body = json.loads(file_of(files[name]).read_text(encoding="utf-8"))
        for t in body["tasks"]:
            for c in body["contexts"][t["task_id"]]["candidates"]:
                same[(t["target_id"], c["id"], t["as_of"])] = c["same_event"]
    pairs = json.loads(file_of(files["pairs_to_label.json"]).read_text(encoding="utf-8"))["pairs"]
    out = [(t, c, to_ts(day), same[(t, c, to_ts(day))]) for t, c, day in pairs]
    from implied.forecaster import exclusions

    exclusions.check_ids({i for t, c, _, _ in out for i in (t, c)}, "kalshi_train labelling")
    return out, {"pairs_to_label_sha256": files["pairs_to_label.json"]["sha256"],
                 "tasks_train_sha256": files["tasks_train.json"]["sha256"],
                 "tasks_tune_sha256": files["tasks_tune.json"]["sha256"]}


def split_of(as_of: int) -> str:
    return "tune" if as_of >= TUNE_FROM else "train"


def prepare(pairs: list, inputs: dict) -> dict:
    """``market_text`` of every (market, as-of) the prompts need, from the window world of the pair's split."""
    from implied.data.kalshi_world import load_kalshi_world

    texts: dict = {}
    for name, window in WINDOWS.items():
        need = sorted({(m, a) for t, c, a, _ in pairs if split_of(a) == name for m in (t, c)})
        if not need:
            continue
        say(f"prepare: loading the {name} window world {window} for {len(need):,} texts")
        world = load_kalshi_world(pr5.KALSHI_DB, window=window)
        for m, a in need:
            texts[f"{m}|{a}"] = eng.market_text(world, m, a)
        del world
        gc.collect()
    out = {**inputs, "texts": texts}
    eng.write_atomic(str(TEXTS), out)
    say(f"prepare: {len(texts):,} texts written to {TEXTS}")
    return out


def load_texts(pairs: list, inputs: dict) -> dict:
    """The prepared texts, rebuilt if missing or built from other inputs. One process prepares at a time."""
    while True:
        if TEXTS.exists():
            d = json.loads(TEXTS.read_text(encoding="utf-8"))
            if all(d.get(k) == v for k, v in inputs.items()):
                return d["texts"]
            say("texts.json was built from other inputs: rebuilding")
        try:
            with eng.Lock(str(RUNS / "prepare.lock")):
                if TEXTS.exists() and all(json.loads(TEXTS.read_text(encoding="utf-8")).get(k) == v
                                          for k, v in inputs.items()):
                    continue
                return prepare(pairs, inputs)["texts"]
        except eng.Stop as s:
            if s.code != 4:
                raise
            say("another process is preparing the texts; waiting 2 minutes")
            time.sleep(120)


def halves(pairs: list, n: int = WORKERS, seed: int = SPLIT_SEED) -> list:
    """Disjoint parts of the pair list by target (a target's groups stay together), balanced by pair count:
    targets in seeded order, each to the part with fewer pairs so far."""
    per = Counter(t for t, _, _, _ in pairs)
    order = sorted(per)
    random.Random(seed).shuffle(order)
    load, home = [0] * n, {}
    for t in order:
        k = min(range(n), key=lambda i: (load[i], i))
        home[t] = k
        load[k] += per[t]
    return [[p for p in pairs if home[p[0]] == k] for k in range(n)]


def groups_of(pairs: list, texts: dict) -> list:
    return eng.ordered_groups(pairs, lambda m, a: texts[f"{m}|{a}"])


# ------------------------------------------------------------------ progress over both workers
class Engine(eng.Engine):
    def progress(self, **changes) -> None:
        super().progress(**changes)
        aggregate()


def aggregate() -> None:
    parts = {}
    for k in range(WORKERS):
        p = worker_paths(k)["progress"]
        try:
            parts[f"w{k}"] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            parts[f"w{k}"] = None
    live = [v for v in parts.values() if v]
    done = sum(v.get("pairs_done") or 0 for v in live)
    total = sum(v.get("pairs_total") or 0 for v in live)
    etas = [v.get("eta_hours") for v in live if v.get("eta_hours") is not None]
    eng.write_atomic(str(PROGRESS), {
        "runner": "kalshi-train-haiku", "pairs_done": done, "pairs_total": total,
        "invalid": sum(v.get("invalid") or 0 for v in live), "eta_hours": max(etas) if etas else None,
        "done_marker": str(DONE), "done": DONE.exists(), "workers": parts,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S")})


def job_of(tag: str, groups: list, paths: dict) -> eng.Job:
    return pr5.job_of(tag, groups, paths["labels"], paths["attempts"], paths["progress"])


def calls_summary(attempt_files: list) -> dict:
    calls = [c for f in attempt_files for c in eng.read_rows(str(f)) if c["status"] == "reply"]
    used = [t for t in map(claude_cli.tokens_of, calls) if t]
    return {"calls": len(calls), "input_tokens": sum(t["input"] for t in used),
            "output_tokens": sum(t["output"] for t in used), "thinking_tokens": sum(t["thinking"] for t in used),
            "call_hours": round(sum(c.get("wall_s") or 0 for c in calls) / 3600, 2)}


# ------------------------------------------------------------------ smoke, worker, finish
def run_smoke() -> int:
    base = RUNS / "smoke"
    LOG[0] = base / "smoke.log"
    with eng.Lock(str(base / "smoke.lock")):
        pairs, inputs = train_pairs()
        texts = load_texts(pairs, inputs)
        pick = random.Random(SPLIT_SEED).sample(sorted(pairs), SMOKE_PAIRS)
        groups = groups_of(pick, texts)
        per_call = -(-len(groups) // SMOKE_CALLS)
        job = eng.Job(tag="ktrain-smoke", variant=pr5.VARIANT, groups=groups, labels=str(base / "labels_smoke.jsonl"),
                      attempts=str(base / "attempts_smoke.jsonl"), progress=str(base / "progress_smoke.json"),
                      per_call=per_call, effort=pr5.EFFORT, ratio=pr5.RATIO)
        left = eng.Engine(job, say=say).run(max_calls=SMOKE_CALLS)
        rows = eng.read_rows(job.labels)
        invalid = sum(r["label"] == "INVALID" for r in rows)
        result = {"pairs": len(pick), "groups": len(groups), "per_call": per_call, "labelled": len(rows),
                  "unlabelled": left, "invalid": invalid, "invalid_rate": round(invalid / max(len(rows), 1), 4),
                  "labels_by_class": dict(sorted(Counter(r["label"] for r in rows).items())),
                  **calls_summary([job.attempts]), "stop_rule_invalid_rate_above": SMOKE_MAX_INVALID}
        result["tokens_per_pair"] = round((result["input_tokens"] + result["output_tokens"]) / len(pick))
        result["seconds_per_pair"] = round(result["call_hours"] * 3600 / len(pick), 2)
        result["pass"] = left == 0 and result["invalid_rate"] <= SMOKE_MAX_INVALID
        eng.write_atomic(str(base / "smoke_result.json"), result)
        say(f"smoke: {result}")
        return 0 if result["pass"] else 1


def run_worker(k: int) -> int:
    paths = worker_paths(k)
    LOG[0] = paths["log"]
    if DONE.exists():
        say(f"{DONE} exists: nothing to do")
        return 0
    engine = None
    try:
        with eng.Lock(str(paths["lock"])):
            eng.keep_awake()
            say(f"worker {k} start, pid {os.getpid()}")
            engine = Engine(job_of(f"haiku-ktrain-w{k}", [], paths), say=say)
            if not paths["done"].exists():
                engine.progress(status="checking database hashes")
                pr5.check_dbs("before")
                pairs, inputs = train_pairs()
                texts = load_texts(pairs, inputs)
                mine = halves(pairs)[k]
                engine.job.groups = groups_of(mine, texts)
                del texts
                gc.collect()
                say(f"worker {k} plan: {pr5.plan(engine.job.groups)}")
                left = engine.run()
                pr5.check_dbs("after")
                if left:
                    raise eng.Stop(1, f"{left} pairs left unlabelled")
                rows = eng.read_rows(str(paths["labels"]))
                eng.write_atomic(str(paths["done"]), {
                    "worker": k, "pairs": len(mine), "labels_sha256": sha256(paths["labels"]), **inputs,
                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": len(rows),
                    "limit_wait_hours_this_start": round(engine.waited / 3600, 2)})
                engine.progress(status="worker finished", exit_code=0)
            return finish()
    except eng.Stop as s:
        say(f"worker {k} stopped (exit {s.code}): {s.reason}")
        if engine and s.code != 4:
            engine.progress(status=f"stopped: {s.reason}", exit_code=s.code)
        return s.code
    except Exception as e:  # unattended: record the crash
        say(f"worker {k} crashed: {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
        if engine:
            engine.progress(status=f"crashed: {type(e).__name__}: {e}", exit_code=1)
        return 1


def join_halves(pairs: list, parts: list) -> list:
    """Rows of every wanted pair from the worker files: each pair exactly once, none missing."""
    wanted = {(t, c) for t, c, _, _ in pairs}
    out, seen = [], set()
    for rows in parts:
        for r in rows:
            key = (r["target_id"], r["candidate_id"])
            if key not in wanted:
                continue
            if key in seen:
                raise eng.Stop(1, f"pair labelled twice: {key}")
            seen.add(key)
            out.append(r)
    if seen != wanted:
        raise eng.Stop(1, f"{len(wanted - seen)} pairs have no label")
    return out


def finish() -> int:
    """If both workers are done: labels_haiku.jsonl, the done marker, the merge. Otherwise nothing."""
    if DONE.exists():
        return 0
    missing = [k for k in range(WORKERS) if not worker_paths(k)["done"].exists()]
    if missing:
        say(f"finish: waiting for worker(s) {missing}")
        return 0
    with eng.Lock(str(RUNS / "finish.lock")):
        if DONE.exists():
            return 0
        pairs, inputs = train_pairs()
        for k in range(WORKERS):
            d = json.loads(worker_paths(k)["done"].read_text(encoding="utf-8"))
            if d["labels_sha256"] != sha256(worker_paths(k)["labels"]) or d["pairs_to_label_sha256"] != \
                    inputs["pairs_to_label_sha256"]:
                raise eng.Stop(3, f"worker {k} done marker does not match its files")
        rows = join_halves(pairs, [eng.read_rows(str(worker_paths(k)["labels"])) for k in range(WORKERS)])
        tmp = LABELS.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        os.replace(tmp, LABELS)
        marker = {"runner": "kalshi-train-haiku", "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "variant": pr5.VARIANT, "model": claude_cli.MODEL, "pairs": len(pairs), "labelled": len(rows),
                  "labels_by_class": dict(sorted(Counter(r["label"] for r in rows).items())),
                  "labels_file": str(LABELS), "labels_sha256": sha256(LABELS), **inputs,
                  **calls_summary([worker_paths(k)["attempts"] for k in range(WORKERS)]),
                  "workers": WORKERS, "db_sha256_checked_before_and_after": {p.name: h for p, h in
                                                                             pr5.DB_SHA256.items()}}
        eng.write_atomic(str(DONE), marker)
        say(f"finished: done marker {DONE}")
        try:
            merge(pairs, rows, marker)
            say("merge written")
        except (Exception, SystemExit) as e:  # the labels are safe; the merge can be run by hand (--finish)
            say(f"merge failed: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
        aggregate()
    return 0


def merge(pairs: list, rows: list, marker: dict) -> dict:
    """The PR 5 merge (D-60) over TRAIN and TUNE together."""
    files = manifest()["files"]
    tasks, contexts = [], {}
    for name in ("tasks_train.json", "tasks_tune.json"):
        body = json.loads(file_of(files[name]).read_text(encoding="utf-8"))
        tasks += body["tasks"]
        contexts.update(body["contexts"])
    result = merge_labels.merge({"tasks": tasks, "contexts": contexts}, [[t, c, a] for t, c, a, _ in pairs], rows)
    head = {"decisions": ["D-50", "D-60"], "labeller": marker["model"], "variant": marker["variant"],
            "labels_sha256": marker["labels_sha256"], "pairs_to_label_sha256": marker["pairs_to_label_sha256"],
            "tasks_train_sha256": marker["tasks_train_sha256"], "tasks_tune_sha256": marker["tasks_tune_sha256"]}
    parts = [f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True)}"
             for k, v in {**head, "summary": result["summary"], "pair_columns": result["pair_columns"]}.items()]
    for name in ("pairs_removed_per_target", "contexts"):
        body_ = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True)}"
                           for k, v in result[name].items())
        parts.append(f" {json.dumps(name)}: {{\n{body_}\n }}")
    parts.append(' "pairs": [\n' + ",\n".join(f"  {json.dumps(p, ensure_ascii=False)}" for p in result["pairs"])
                 + "\n ]")
    text = "{\n" + ",\n".join(parts) + "\n}\n"
    json.loads(text)
    MERGED.parent.mkdir(parents=True, exist_ok=True)
    MERGED.write_bytes(text.encode("utf-8"))
    md = merge_labels.markdown(result["summary"]).replace(
        "# Kalshi cohort labels, merged (D-60)", "# Kalshi TRAINING labels (TRAIN + TUNE), merged (D-60 rules)")
    md += f"\n- labels_merged.json (uncommitted, runs/kalshi_train/) SHA-256 {sha256(MERGED)}.\n" \
          f"- labels_haiku.jsonl SHA-256 {marker['labels_sha256']}.\n"
    by_split = Counter()
    for tid, ctx in result["contexts"].items():
        split = "tune" if tid.split(":")[-2] >= "2026-09-01" else "train"
        by_split[split + "_tasks"] += 1
        by_split[split + "_clue_rows"] += sum(c["label"] == "CLUE" for c in ctx["candidates"])
        by_split[split + "_clue_free_tasks"] += not any(c["label"] == "CLUE" for c in ctx["candidates"])
    md += "- By split: " + ", ".join(f"{k} {v:,}" for k, v in sorted(by_split.items())) + ".\n"
    MERGED_SUMMARY.write_bytes(md.encode("utf-8"))
    return result


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--prepare", action="store_true")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--worker", type=int, choices=range(WORKERS))
    g.add_argument("--finish", action="store_true")
    args = ap.parse_args(argv)
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pr5.say = say  # PR 5's check_dbs reports through this (set here, not at import: tests share the module)
    try:
        if args.plan:
            pairs, inputs = train_pairs()
            texts = load_texts(pairs, inputs)
            parts = halves(pairs)
            out = {"all": pr5.plan(groups_of(pairs, texts)),
                   "workers": [pr5.plan(groups_of(p, texts)) for p in parts],
                   "estimate_prompt21_rates": {"tokens": len(pairs) * TOKENS_PER_PAIR,
                                               "hours_one_worker": round(len(pairs) * SECONDS_PER_PAIR / 3600, 2),
                                               "hours_two_workers": round(max(map(len, parts)) * SECONDS_PER_PAIR
                                                                          / 3600, 2)}}
            say(f"plan: {json.dumps(out)}")
            return 0
        if args.prepare:
            pairs, inputs = train_pairs()
            load_texts(pairs, inputs)
            return 0
        if args.smoke:
            return run_smoke()
        if args.finish:
            return finish()
        return run_worker(args.worker)
    except eng.Stop as s:
        say(f"stopped (exit {s.code}): {s.reason}")
        return s.code


if __name__ == "__main__":
    sys.exit(main())
