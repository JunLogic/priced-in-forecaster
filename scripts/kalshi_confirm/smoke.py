"""Smoke test of the Kalshi confirmation's Haiku calls (D-67b): one batch of 20 tasks per arm, scores never used.

    python -I scripts/kalshi_confirm/smoke.py build   # writes eval/signal_confirm/smoke.json; no model call, no truth
    python -I scripts/kalshi_confirm/smoke.py run     # AFTER the freeze: the two smoke calls (one re-ask each at most)

``build``: 20 tasks from the B-fit pool of ``fit_b.py`` (pre-September Kalshi, as-of 2025-07-01 to 2026-08-24, the
cohort's rules and the recurring cap, no event or market of ``excluded_from_training.json``; the 2% cluster cap is not
applied, D-67c). Events of that pool are visited in a seeded order (seed ``20261205|smoke``); an event's tasks are the
ones ``fit_b.py`` draws for it (same rules and seed), and its first drawn task is taken, until 20 events have one.
Contexts are the cohort's candidate lists (``build_context``, k = 20) with the structural answer keys removed
(``kalshi_structure.label``), shown with a fixed placeholder strength (no labels exist for these pairs) and without
any market of the exclusion list or of the cohort. The build checks the tasks, events, targets and clues against
``cohort.json`` and ``excluded_from_training.json`` and refuses any overlap. Prices are read at the as-of only; no
truth, outcome or settlement is read (truth existence is checked from timestamps, as in ``fit_b.py``).

``run``: refuses unless ``docs/build/SIGNAL_CONFIRM_FREEZE.md`` is committed on its own and unchanged. The HP batch,
then the HP0 batch, with the frozen CLI (``frozen.command``), the frozen messages (``frozen.task_message``, {b} = the
Kalshi B of the task's stratum) and the per-key amended parser; keys still missing are asked once more. Writes
``eval/signal_confirm/smoke_result.json`` (valid keys, re-asks, tokens per call; never a score) and the attempt log
``runs/signal_confirm/smoke/attempts.jsonl``. Exit 0 only if every key of both batches is valid after its re-ask.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src")]

CONFIRM = ROOT / "eval" / "signal_confirm"
SMOKE = CONFIRM / "smoke.json"
RESULT = CONFIRM / "smoke_result.json"
RUNS = ROOT / "runs" / "signal_confirm" / "smoke"
FREEZE = "docs/build/SIGNAL_CONFIRM_FREEZE.md"
N_TASKS = 20
PLACEHOLDER_STRENGTH = 0.25
SMOKE_SEED = "20261205|smoke"
CUTOFF = "2026-09-01"  # every smoke as-of is before this (the cohort window starts here)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


# ------------------------------------------------------------------ overlap check (pure; tested)
def cohort_names(cohort: dict) -> dict:
    """Events, task ids and target market ids of the frozen cohort (``cohort.json``)."""
    tasks = [t for e in cohort["events"] for t in e["tasks"]]
    return {"events": {e["event"] for e in cohort["events"]}, "tasks": set(tasks),
            "markets": {t.removeprefix("masked:").rsplit(":", 2)[0] for t in tasks}}  # masked:<market>:<date>:h7


def excluded_names(excluded: dict) -> dict:
    ev = excluded["kalshi_events"]
    return {"events": set(ev) | set(excluded.get("dropped_from_cohort_still_excluded_d59", [])),
            "markets": {m for v in ev.values() for m in v["market_ids"]}}


def overlap(rows: dict, cohort: dict, excluded: dict) -> dict:
    """Every name of the smoke rows that is in the cohort or on the exclusion list. Empty lists = no overlap."""
    c, x = cohort_names(cohort), excluded_names(excluded)
    out = {"task_in_cohort": [], "event_in_cohort": [], "target_in_cohort": [], "event_excluded": [],
           "target_excluded": [], "clue_in_cohort": [], "clue_excluded": [], "as_of_not_before_cutoff": []}
    for tid, r in sorted(rows.items()):
        out["task_in_cohort"] += [tid] if tid in c["tasks"] else []
        out["event_in_cohort"] += [r["event"]] if r["event"] in c["events"] else []
        out["target_in_cohort"] += [r["target_id"]] if r["target_id"] in c["markets"] else []
        out["event_excluded"] += [r["event"]] if r["event"] in x["events"] else []
        out["target_excluded"] += [r["target_id"]] if r["target_id"] in x["markets"] else []
        for cl in r["clues"]:
            out["clue_in_cohort"] += [cl["id"]] if cl["id"] in c["markets"] else []
            out["clue_excluded"] += [cl["id"]] if cl["id"] in x["markets"] else []
        out["as_of_not_before_cutoff"] += [tid] if r["as_of_date"] >= CUTOFF else []
    return out


def refuse_overlap(rows: dict, cohort: dict, excluded: dict) -> dict:
    found = overlap(rows, cohort, excluded)
    bad = {k: v for k, v in found.items() if v}
    if bad:
        raise SystemExit(f"STOP: smoke tasks overlap the cohort or the exclusion list: {json.dumps(bad)[:800]}")
    return {k: 0 for k in found}


def batches(rows: dict) -> dict:
    """One batch per arm, the same 20 tasks in one seeded order; keys k01..k20 by position."""
    ids = sorted(rows)
    random.Random(SMOKE_SEED + "|order").shuffle(ids)
    return {"HP": ids, "HP0": list(ids)}


def prompts(smoke: dict) -> dict:
    from implied.confirm import frozen

    out = {}
    for arm, ids in smoke["batches"].items():
        items = [(k, frozen.task_message(arm, smoke["rows"][t], smoke["b"][smoke["rows"][t]["stratum"]]))
                 for k, t in zip(frozen.keys_for(len(ids)), ids)]
        out[arm] = frozen.batch_prompt(items)
    return out


# ------------------------------------------------------------------ build (database, no model)
def build(events_cache: str | None) -> int:
    import pickle

    import build_cohort as bc
    import fit_b

    from implied.confirm.contexts import is_crypto
    from implied.data.kalshi_world import load_kalshi_events, load_kalshi_world
    from implied.data.models import from_ts
    from implied.forecaster import exclusions
    from implied.forecaster import kalshi_structure as ks
    from implied.forecaster.tasks import TaskBuilder, build_context

    dbs = {"pm.db": bc.PM_DB, "kalshi.db": bc.KALSHI_DB}
    bc.check_dbs(dbs, "before")
    cohort = json.loads((CONFIRM / "cohort.json").read_text(encoding="utf-8"))
    excluded = json.loads((CONFIRM / "excluded_from_training.json").read_text(encoding="utf-8"))
    fit = json.loads((CONFIRM / "b_fit.json").read_text(encoding="utf-8"))
    if events_cache and Path(events_cache).exists():
        with open(events_cache, "rb") as f:
            kalshi, _ = pickle.load(f)
    else:
        kalshi, universe = load_kalshi_events(bc.KALSHI_DB)
        if events_cache:
            with open(events_cache, "wb") as f:
                pickle.dump((kalshi, universe), f)
    banned = exclusions.load_exclusions(exclusions.EXCLUSION_FILE)
    capped = [e for e in kalshi if (not e.recurring or e.cap_pick)]  # as fit_b.py
    allowed = sorted(e.ticker for e in capped if not banned.has_event(e.ticker))
    bc.log(f"B-fit pool events (cap, exclusion list): {len(allowed)}")
    world = load_kalshi_world(bc.KALSHI_DB, window=(fit_b.FIT_FIRST, fit_b.FIT_LAST))
    bc.FIRST, bc.LAST = fit_b.FIT_FIRST, fit_b.FIT_LAST
    builder = TaskBuilder(world, seed=bc.SEED)
    cohort_markets = cohort_names(cohort)["markets"]
    order = list(allowed)
    random.Random(SMOKE_SEED).shuffle(order)
    rows, visited, dropped_clues = {}, 0, Counter()
    for e in order:
        if len(rows) == N_TASKS:
            break
        visited += 1
        markets = [m for m in sorted(world.index.by_series.get(e, [])) if not banned.has_id(m)]
        if not markets:
            continue
        stages = bc.eligible_pairs(world, markets)
        if not stages["truth"]:
            continue
        drawn = bc.draw_tasks(e, stages["truth"])
        mid, t = drawn[0]
        structure = ks.classify_event([world.markets[m] for m in ks.listed_members(world, e, t)]).kind
        task, kept = bc.make_task(world, builder, mid, t, structure)
        shown = {c.market_id: c for c in build_context(world, task, k=bc.K).candidates}
        clues = []
        for c in kept["candidates"]:
            if banned.has_id(c["id"]) or c["id"] in cohort_markets:
                dropped_clues["excluded_or_cohort"] += 1
                continue
            clues.append({"id": c["id"], "question": world.markets[c["id"]].title, "price": shown[c["id"]].price,
                          "strength": PLACEHOLDER_STRENGTH})
        dropped_clues["structural_keys"] += len(kept["removed_keys"])
        target = world.markets[mid]
        rows[task.task_id] = {
            "task_id": task.task_id, "target_id": mid, "event": e, "stratum": task.stratum,
            "category": target.category, "structure_class": structure, "as_of": t, "as_of_date": from_ts(t)[:10],
            "question": target.title, "crypto": is_crypto(target.title, e), "clues": clues}
    if len(rows) < N_TASKS:
        raise SystemExit(f"STOP: only {len(rows)} smoke tasks found")
    checked = refuse_overlap(rows, cohort, excluded)
    body = {"decisions": ["D-67b"], "purpose": "smoke test of parsing and tokens; scores are never computed or used",
            "rule": __doc__.split("``build``: ")[1].split("\n\n")[0].replace("\n", " "),
            "seed": SMOKE_SEED, "placeholder_strength": PLACEHOLDER_STRENGTH, "b": fit["b"],
            "inputs_sha256": {**bc.DB_SHA256, "cohort.json": sha256(CONFIRM / "cohort.json"),
                              "excluded_from_training.json": sha256(CONFIRM / "excluded_from_training.json"),
                              "b_fit.json": sha256(CONFIRM / "b_fit.json")},
            "pool": {"events_after_cap_and_exclusions": len(allowed), "events_visited": visited},
            "overlap_check": checked, "clues_dropped": dict(dropped_clues),
            "summary": {"tasks": len(rows), "events": len({r["event"] for r in rows.values()}),
                        "by_stratum": dict(sorted(Counter(r["stratum"] for r in rows.values()).items())),
                        "clues_per_task": [len(r["clues"]) for r in rows.values()],
                        "as_of_range": [min(r["as_of_date"] for r in rows.values()),
                                        max(r["as_of_date"] for r in rows.values())]},
            "rows": rows}
    body["batches"] = batches(rows)
    ps = prompts(body)
    body["prompt_sha256"] = {a: hashlib.sha256(p.encode("utf-8")).hexdigest() for a, p in ps.items()}
    body["prompt_chars"] = {a: len(p) for a, p in ps.items()}
    SMOKE.write_bytes((json.dumps(body, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    bc.check_dbs(dbs, "after")
    print(json.dumps({k: body[k] for k in ("summary", "overlap_check", "clues_dropped", "prompt_chars", "pool")},
                     indent=1))
    print("smoke.json SHA-256", sha256(SMOKE))
    return 0


# ------------------------------------------------------------------ run (two model calls, after the freeze)
def git(*args) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def require_freeze() -> str:
    commit = git("log", "-1", "--format=%H", "--", FREEZE)
    if not commit or git("diff-tree", "--no-commit-id", "--name-only", "-r", commit) != FREEZE:
        raise SystemExit(f"STOP: {FREEZE} must be committed on its own before the smoke calls")
    if git("diff", commit, "--", FREEZE):
        raise SystemExit(f"STOP: {FREEZE} differs from its freeze commit")
    return commit


def run_arm(arm: str, ids: list, smoke: dict, call, journal: Path) -> dict:
    """One call, then one re-ask for the keys still without a valid answer. Returns valid keys, calls and tokens."""
    from implied.confirm import frozen, runner
    from implied.confirm.parse import parse_amended

    keys = dict(zip(frozen.keys_for(len(ids)), ids))
    msgs = {k: frozen.task_message(arm, smoke["rows"][t], smoke["b"][smoke["rows"][t]["stratum"]])
            for k, t in keys.items()}
    valid, calls = {}, []
    for attempt in (1, 2):
        left = [k for k in keys if k not in valid]
        if not left:
            break
        prompt = frozen.batch_prompt([(k, msgs[k]) for k in left])
        if attempt == 1 and hashlib.sha256(prompt.encode("utf-8")).hexdigest() != smoke["prompt_sha256"][arm]:
            raise SystemExit(f"STOP: the {arm} smoke prompt differs from the one recorded in smoke.json")
        rec = call(prompt)
        got = parse_amended(rec.get("raw_reply", ""), left) if rec["status"] == "reply" else {}
        valid.update(got)
        row = {"arm": arm, "attempt": attempt, "keys_asked": len(left), "valid": len(got), "status": rec["status"],
               "tokens": rec.get("tokens"), "wall_seconds": round(rec.get("wall_seconds") or 0, 1),
               "stop_reason": rec.get("stop_reason"), "models_reported": rec.get("models_reported"),
               "prompt_chars": len(prompt), "error": (rec.get("error") or "")[-300:] or None}
        runner.append_record(journal, {**row, "raw_reply": rec.get("raw_reply"), "at": runner.utc_now().isoformat()})
        calls.append(row)
        if rec["status"] != "reply":
            break  # a limit or an error is reported, not retried, in the smoke
    return {"keys": len(keys), "valid_after_reask": len(valid), "all_valid": len(valid) == len(keys),
            "missing": [k for k in keys if k not in valid], "calls": calls}


def run() -> int:
    from implied.confirm import frozen, runner

    commit = require_freeze()
    if RESULT.exists():
        raise SystemExit(f"STOP: {RESULT} exists: the smoke has run")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    call = runner.CliCaller(RUNS)
    journal = RUNS / "attempts.jsonl"
    out = {"freeze_commit": commit, "smoke_sha256": sha256(SMOKE), "model": frozen.MODEL, "effort": frozen.EFFORT,
           "command": frozen.command("claude.exe"), "started_utc": runner.utc_now().isoformat(), "arms": {}}
    for arm in frozen.ARMS:
        out["arms"][arm] = run_arm(arm, smoke["batches"][arm], smoke, call, journal)
    out["finished_utc"] = runner.utc_now().isoformat()
    out["passed"] = all(a["all_valid"] for a in out["arms"].values())
    out["note"] = "parsing and tokens only; no prediction is scored or compared with any truth"
    RESULT.write_bytes((json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps(out, indent=1))
    return 0 if out["passed"] else 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("build", "run"))
    ap.add_argument("--events-cache")
    args = ap.parse_args(argv)
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    code = build(args.events_cache) if args.what == "build" else run()
    print(f"done in {time.time() - t0:.0f} s")
    return code


if __name__ == "__main__":
    sys.exit(main())
