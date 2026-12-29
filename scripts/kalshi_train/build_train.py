"""Build the Kalshi TRAINING task set (Prompt 21): clue-only tasks for TRAIN and TUNE, and the pairs to label.

    python -I scripts/kalshi_train/build_train.py [--events-cache runs/kalshi_train/events.pkl]

Nothing here is new selection logic. The cohort builder (``scripts/kalshi_confirm/build_cohort.py``, PR 4) supplies
the eligibility test (stated deadline, as-of history and margin, not closed by the as-of, a fresh price in
[0.03, 0.97], >= 5,000 contracts by the as-of, a truth price at as-of + 7 d decided from timestamps only), the task
draw (at most 4 tasks per event, as-ofs >= 7 days apart), the hidden-event draw and the task and candidate builder
(``build_context``, k = 20, structural answer keys removed by ``kalshi_structure.label``). The B-fit pool
(``scripts/kalshi_confirm/fit_b.py``, D-64e) supplies the pre-September pool: recurring cap, no event or market of
``excluded_from_training.json``.

Splits (dates are the split, D-32 style):

* TRAIN: as-of 2025-07-01 .. 2026-08-24, so as-of + 7 d <= 2026-08-31 (the B-fit pool rules).
* TUNE: as-of 2026-09-01 .. 2026-11-23 (the cohort window), freshness as the cohort (the event's first market
  opened >= 2026-07-01). An event with TRAIN tasks is dropped from TUNE.

Unlike the cohort: no signal-cohort twin step (F8), no 2% situation-cluster cap and no 300-event selection: every
eligible event, at most 4 tasks each. Seed 20261208 for every seeded step (task draw, hidden-event draw).

**Training guard (D-54).** Each split's world is ``exclusions.training_world(...)``: the listed markets are gone
before the TF-IDF index is fitted, so they can be neither targets, siblings nor candidates, and their text does not
enter the index. Every output passes ``exclusions.check_*`` before it is written.

**Blindness.** No outcome and no truth price is read: truth existence comes from timestamps (as in the cohort) and
tasks carry ``truth: null``. Read-only on ``kalshi.db`` and ``pm.db`` (hashes checked before and after); no network,
no model.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "kalshi_confirm"), str(ROOT / "src")]

import build_cohort as bc  # noqa: E402

SEED = 20261208  # main() sets build_cohort.SEED to it: seeded() reads that module global (task and hidden draws)

from implied.data.kalshi_world import SEAL_TS, count_sealed, load_kalshi_events, load_kalshi_world  # noqa: E402
from implied.data.models import from_ts, to_ts  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402
from implied.forecaster import kalshi_structure as ks  # noqa: E402
from implied.forecaster.splits import is_sports  # noqa: E402
from implied.forecaster.tasks import TaskBuilder  # noqa: E402
from implied.forecaster.world import DAY  # noqa: E402

OUT = ROOT / "eval" / "kalshi_train"
RUNS = ROOT / "runs" / "kalshi_train"
SPLITS = {
    "train": {"first": "2025-07-01", "last": "2026-08-24", "truth_by": "2026-08-31", "fresh_from": None},
    "tune": {"first": "2026-09-01", "last": "2026-11-23", "truth_by": "2026-11-30", "fresh_from": bc.FRESH_FROM},
}
MAX_FILE_BYTES = 50 * 2 ** 20  # larger task files stay in runs/kalshi_train/ uncommitted; only their hash is committed


# ------------------------------------------------------------------ pure steps (tested on synthetic data)
def group_by_event(stage: dict, event_of) -> dict:
    """{market: [days]} -> {event: {market: [days]}}, sorted."""
    out: dict = defaultdict(dict)
    for mid in sorted(stage):
        out[event_of(mid)][mid] = stage[mid]
    return dict(out)


def split_events(train: dict, tune: dict) -> tuple[dict, dict, list]:
    """Event-disjoint TRAIN and TUNE pools: an event eligible in both keeps its TRAIN days and leaves TUNE.
    Returns (train, tune, events dropped from TUNE)."""
    both = sorted(set(train) & set(tune))
    return dict(train), {e: v for e, v in tune.items() if e not in train}, both


def draw_all(pool: dict) -> dict:
    """{event: [(market, as-of)]}: the cohort's draw (at most 4 per event, >= 7 days apart), seeded per event."""
    return {e: bc.draw_tasks(e, pool[e]) for e in sorted(pool)}


def unique_pairs(tasks: list, contexts: dict) -> dict:
    """{(target, candidate): earliest as-of} over every candidate the structural rules leave (cohort rule)."""
    pairs: dict = {}
    for t in tasks:
        for c in contexts[t.task_id]["candidates"]:
            key = (t.target_id, c["id"])
            pairs[key] = min(pairs.get(key, t.as_of), t.as_of)
    return pairs


def check_split_dates(tasks: list, split: dict) -> None:
    """TRAIN as-of + 7 <= 2026-08-31; every as-of inside its window; no truth date at or after the seal."""
    lo, hi, by = to_ts(split["first"]), to_ts(split["last"]), to_ts(split["truth_by"])
    for t in tasks:
        due = t.as_of + int(round(t.horizon_days * DAY))
        if not lo <= t.as_of <= hi or due > by or due >= SEAL_TS:
            sys.exit(f"STOP: {t.task_id} outside its split window {split}")
        if t.truth is not None:
            sys.exit(f"STOP: {t.task_id} carries a truth value")


def guard(tasks: list, contexts: dict, world, where: str) -> None:
    """D-54: no task, target, hidden market, sibling, candidate or removed key of a listed event or market."""
    exclusions.check_tasks(tasks, where, world)
    ids = [c["id"] for ctx in contexts.values() for c in ctx["candidates"]]
    ids += [k["id"] for ctx in contexts.values() for k in ctx["removed_keys"]]
    exclusions.check_ids(ids, where + " candidates")
    exclusions.check_markets([world.markets[i] for i in set(ids)], where + " candidate events")


# ------------------------------------------------------------------ one split
def build_split(name: str, spec: dict, allowed: list, banned, skip_events: set) -> dict:
    """Tasks and contexts of one split on its own window world (the cohort's world rule), without listed markets."""
    bc.log(f"[{name}] loading window world {spec['first']} .. {spec['last']}")
    full = load_kalshi_world(bc.KALSHI_DB, window=(spec["first"], spec["last"]))
    report = dict(full.load_report)
    world = exclusions.training_world(full)
    del full
    report["markets_removed_by_exclusion_list"] = report["markets"] - len(world.markets)
    bc.log(f"[{name}] world {report}")
    events = allowed
    funnel = [bc.funnel_row("allowed: core non-sports, recurring cap, not on the exclusion list", events)]
    if spec["fresh_from"]:
        events = [e for e in events if e.open_time >= to_ts(spec["fresh_from"])]
        funnel.append(bc.funnel_row(f"first market opened >= {spec['fresh_from']}", events))
    priced = {e.ticker: sorted(world.index.by_series.get(e.ticker, [])) for e in events}
    priced = {k: v for k, v in priced.items() if v}
    markets = [m for e in sorted(priced) for m in priced[e] if not banned.has_id(m)]
    funnel.append(bc.funnel_row("a market with candles in the window world", priced, markets))
    bc.FIRST, bc.LAST = spec["first"], spec["last"]
    stages = bc.eligible_pairs(world, markets)
    labels = {"deadline": "stated deadline", "asof": "as-of eligibility (history, deadline margin, not closed, "
              "fresh price in band)", "volume": ">= 5,000 contracts by the as-of", "truth": "truth price exists at t+7"}
    for stage, label in labels.items():
        got = group_by_event(stages[stage], lambda m: world.markets[m].series)
        funnel.append(bc.funnel_row(label, got, stages[stage],
                                    None if stage == "deadline" else sum(map(len, stages[stage].values()))))
        bc.log(f"[{name}] {funnel[-1]}")
    pool = group_by_event(stages["truth"], lambda m: world.markets[m].series)
    dropped = sorted(set(pool) & skip_events)
    pool = {e: v for e, v in pool.items() if e not in skip_events}
    if skip_events:
        funnel.append({**bc.funnel_row("not an event with TRAIN tasks (event-disjoint)", pool),
                       "events_dropped": len(dropped)})
    drawn = draw_all(pool)
    funnel.append({**bc.funnel_row("tasks drawn: <= 4 per event, >= 7 days apart, seed 20261208", drawn),
                   "tasks": sum(map(len, drawn.values()))})
    bc.log(f"[{name}] {funnel[-1]}")

    builder = TaskBuilder(world, seed=SEED)
    last = to_ts(spec["last"])
    structure = {e: ks.classify_event([world.markets[m] for m in ks.listed_members(world, e, last)]).kind
                 for e in drawn}
    tasks, contexts = [], {}
    for n, e in enumerate(sorted(drawn)):
        for mid, t in drawn[e]:
            task, context = bc.make_task(world, builder, mid, t, structure[e])
            tasks.append(task)
            contexts[task.task_id] = context
        if n % 200 == 0:
            bc.log(f"[{name}] tasks for {n:,}/{len(drawn):,} events")
    tasks.sort(key=lambda t: t.task_id)
    check_split_dates(tasks, spec)
    guard(tasks, contexts, world, f"kalshi_train {name}")
    sports = sum(is_sports(world.markets[t.target_id]) for t in tasks)
    if sports:
        sys.exit(f"STOP: {sports} sports tasks in {name} (D-48)")
    return {"tasks": tasks, "contexts": contexts, "structure": structure, "funnel": funnel, "world_report": report,
            "eligible_events": set(group_by_event(stages["truth"], lambda m: world.markets[m].series)),
            "dropped_for_train": dropped}


def summarise(tasks: list, contexts: dict, structure: dict, by_ticker: dict, sealed: tuple) -> dict:
    per_event = Counter(t.meta["event"] for t in tasks)
    per_target = Counter(t.target_id for t in tasks)
    series = Counter(by_ticker[e].series_ticker for e in per_event for _ in range(per_event[e]))
    rows = [len(c["candidates"]) for c in contexts.values()]
    removed = [k for c in contexts.values() for k in c["removed_keys"]]
    return {
        "events": len(per_event), "tasks": len(tasks), "targets": len(per_target),
        "tasks_per_event": bc.table(Counter(per_event.values())),
        "mean_tasks_per_event": round(len(tasks) / max(len(per_event), 1), 3),
        "tasks_by_stratum": bc.table(Counter(t.stratum for t in tasks)),
        "events_by_structure_class": bc.table(Counter(structure[e] for e in per_event)),
        "tasks_by_structure_class": bc.table(Counter(t.meta["structure_class"] for t in tasks)),
        "events_by_category": bc.table(Counter(by_ticker[e].category for e in per_event)),
        "tasks_by_category": bc.table(Counter(t.meta["category"] for t in tasks)),
        "tasks_by_as_of_month": bc.table(Counter(from_ts(t.as_of)[:7] for t in tasks)),
        "as_of_range": [from_ts(min(t.as_of for t in tasks))[:10], from_ts(max(t.as_of for t in tasks))[:10]],
        "recurring_events": sum(by_ticker[e].recurring for e in per_event),
        "series": len(series),
        "largest_series": [[s, n, round(n / len(tasks), 4)] for s, n in
                           sorted(series.items(), key=lambda x: (-x[1], x[0]))[:5]],
        "sealed_targets": sealed[0], "sealed_tasks": sealed[1],
        "sports_tasks": 0, "sports_share": 0.0,
        "task_candidate_rows": sum(rows), "structural_keys_removed_rows": len(removed),
        "tasks_without_candidates": sum(not r for r in rows),
        "candidates_per_task_min_median_max": [min(rows), sorted(rows)[len(rows) // 2], max(rows)],
    }


def sealed_counts(tasks: list) -> tuple:
    per_target = Counter(t.target_id for t in tasks)
    targets = count_sealed(bc.KALSHI_DB, per_target)
    n_tasks = sum(n * count_sealed(bc.KALSHI_DB, [m for m in per_target if per_target[m] == n])
                  for n in sorted(set(per_target.values())))
    return targets, n_tasks


def write_or_park(name: str, text: str) -> dict:
    """Write to eval/kalshi_train/ if <= 50 MB, else to runs/kalshi_train/ (uncommitted). Returns path and hash."""
    size = len(text.encode("utf-8"))
    where = OUT if size <= MAX_FILE_BYTES else RUNS
    return {"path": str((where / name).relative_to(ROOT)).replace("\\", "/"), "bytes": size,
            "sha256": bc.write(where / name, text), "committed": where == OUT}


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-cache", help="pickle of load_kalshi_events (runs/ only; skips a 7-minute read)")
    args = ap.parse_args(argv)
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bc.SEED = SEED  # one seed for every seeded step of this build
    dbs ={"pm.db": bc.PM_DB, "kalshi.db": bc.KALSHI_DB}
    bc.check_dbs(dbs, "before")
    if args.events_cache and os.path.exists(args.events_cache):
        with open(args.events_cache, "rb") as f:
            kalshi, universe = pickle.load(f)
        bc.log("events from cache")
    else:
        kalshi, universe = load_kalshi_events(bc.KALSHI_DB)
        if args.events_cache:
            Path(args.events_cache).parent.mkdir(parents=True, exist_ok=True)
            with open(args.events_cache, "wb") as f:
                pickle.dump((kalshi, universe), f)
    by_ticker = {e.ticker: e for e in kalshi}
    banned = exclusions.load_exclusions(exclusions.EXCLUSION_FILE)
    capped = [e for e in kalshi if not e.recurring or e.cap_pick]
    allowed = [e for e in capped if not banned.has_event(e.ticker)]
    head_funnel = {"core_non_sports_events": len(kalshi), "after_recurring_cap": len(capped),
                   "on_exclusion_list": len(capped) - len(allowed), "allowed": len(allowed)}
    bc.log(head_funnel)

    built = {}
    built["train"] = build_split("train", SPLITS["train"], allowed, banned, set())
    built["tune"] = build_split("tune", SPLITS["tune"], allowed, banned, built["train"]["eligible_events"])
    train_events = {t.meta["event"] for t in built["train"]["tasks"]}
    tune_events = {t.meta["event"] for t in built["tune"]["tasks"]}
    if train_events & tune_events:
        sys.exit(f"STOP: {len(train_events & tune_events)} events in both splits")

    pairs: dict = {}
    for name in ("train", "tune"):
        for key, day in unique_pairs(built[name]["tasks"], built[name]["contexts"]).items():
            pairs[key] = min(pairs.get(key, day), day)
    exclusions.check_ids({i for k in pairs for i in k}, "kalshi_train pairs")
    cohort_pairs = json.loads((ROOT / "eval" / "signal_confirm" / "pairs_to_label.json").read_text(
        encoding="utf-8"))["pairs"]
    listed = exclusions.load_exclusions()
    clean = [p for p in cohort_pairs if not (listed.has_id(p[0]) or listed.has_id(p[1]))]
    overlap = {(a, b) for a, b, _ in cohort_pairs} & set(pairs)
    if clean or overlap:
        sys.exit(f"STOP: {len(clean)} cohort pairs without a listed market; {len(overlap)} overlap this set")
    bc.log(f"pairs {len(pairs):,}; cohort pairs reusable 0 of {len(cohort_pairs):,} (all touch a listed market)")

    summary, shas, files = {}, {}, {}
    for name in ("train", "tune"):
        b = built[name]
        summary[name] = summarise(b["tasks"], b["contexts"], b["structure"], by_ticker, sealed_counts(b["tasks"]))
        summary[name]["events_dropped_for_train"] = len(b["dropped_for_train"])
        text = bc.one_per_line(
            {"note": "Masked Kalshi TRAINING tasks without truth (Prompt 21). contexts: candidates the structural "
                     "rules leave (to be labelled) and the structural answer keys removed.", "split": name,
             "seed": SEED, "rules": SPLITS[name]},
            tasks=[json.loads(t.to_json()) for t in b["tasks"]], contexts=b["contexts"])
        files[f"tasks_{name}.json"] = write_or_park(f"tasks_{name}.json", text)
    pair_rows = [[a, c, from_ts(d)[:10]] for (a, c), d in sorted(pairs.items())]
    files["pairs_to_label.json"] = write_or_park("pairs_to_label.json", bc.one_per_line(
        {"columns": ["target_id", "candidate_id", "earliest_as_of"]}, pairs=pair_rows))
    labelling = {"unique_target_candidate_pairs": len(pairs),
                 "by_split": {n: sum((d < to_ts("2026-09-01")) == (n == "train") for d in pairs.values())
                              for n in ("train", "tune")},
                 "targets": len({a for a, _ in pairs}), "unique_candidates": len({c for _, c in pairs}),
                 "cohort_pairs_reused": 0, "labels_v1_reused": 0,
                 "estimate_tokens_718_per_pair": len(pairs) * 718,
                 "estimate_hours_0_8_s_per_pair": round(len(pairs) * 0.8 / 3600, 2)}
    manifest = {
        "prompt": "Prompt 21 kalshi_train", "seed": SEED, "splits": SPLITS, "decisions": ["D-32", "D-48", "D-49",
        "D-52", "D-54", "D-56", "D-64e"], "inputs_sha256": {**bc.DB_SHA256, "excluded_from_training.json":
                                                            bc.sha256(exclusions.EXCLUSION_FILE)},
        "universe_report": universe, "pool": head_funnel,
        "world_reports": {n: built[n]["world_report"] for n in built},
        "funnel": {n: built[n]["funnel"] for n in built}, "summary": summary, "labelling": labelling, "files": files,
        "events_eligible_in_both_dropped_from_tune": built["tune"]["dropped_for_train"]}
    bc.write(OUT / "build_summary.json", json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    bc.check_dbs(dbs, "after")
    print(json.dumps({"summary": summary, "labelling": labelling, "files": files}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
