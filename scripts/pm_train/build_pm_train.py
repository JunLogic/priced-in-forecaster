"""Build the Polymarket TRAINING task set for the clue-reader (Prompt 28): masked tasks and clue-only contexts from
labels_v1, in the kalshi-train format plus a ``venue`` field. No model call, no GPU, no truth read.

    python -I scripts/pm_train/build_pm_train.py [--out eval/pm_train] [--events-cache runs/pm_train/kalshi_events.pkl]

**Eligibility** is the signal-test cohort's: the signal test scored train-v1's registered train tasks
(``scripts/train_v1/build_tasks.py`` -> ``TaskBuilder.build``), so the rules are train-v1's (D-32): masked, horizon
7 d, non-sports (``splits.is_sports``, D-48), zero days of minimum history, a 3-day margin before the market's last
price or ``close_time`` (``World.task_bounds``), an as-of price in [0.03, 0.97] (``PriceCache.at``, at most 4 days
old), a price at as-of + 7 d at most 2 days old, whole UTC days, as-of 2025-07-01 .. 2026-08-24 (as-of + 7 d <=
2026-08-31). The truth price's *existence* is decided from timestamps only (the Kalshi builder's way); its value is
never read and tasks carry ``truth: null``.

Where this differs from the Kalshi TRAIN rules (``scripts/kalshi_train/build_train.py``, PR 4 cohort rules):

* price source: pm.db ``prices`` rows, bid/ask mid when both exist else the last price (``PriceCache``), read through
  ``World.View``; Kalshi uses daily candles through ``KalshiView``;
* volume: none. pm.db has no as-of volume (``World.cumulative_volume`` raises; the snapshot's lifetime volume in USD
  would be look-ahead), whereas Kalshi needs >= 5,000 contracts traded by the as-of;
* end of the eligible interval: the market's last price / ``close_time`` minus 10 days (train-v1), not Kalshi's
  stated deadline; minimum history 0 days (D-32) instead of Kalshi's 14;
* events: Polymarket event slug (``Market.series``, else the market id); no recurring cap (Kalshi-only notion).

**Task draw** is the Kalshi TRAIN draw (``build_cohort.draw_tasks``): at most 4 tasks per event, as-ofs >= 7 days
apart, seeded per event; hidden-event with probability 0.25 (``build_cohort.make_task`` rule; train-v1 used 0.25
too). Seed 20261208 for every seeded step.

**D-54 guard.** The world is ``exclusions.training_world(...)``: listed markets are gone before the TF-IDF index is
fitted (no target, hidden market, sibling or candidate of a listed event). Every output passes ``exclusions.check_*``.
Cross-venue: a Polymarket event that is a K3 twin (``data.kalshi_twins``) of a Kalshi TUNE event of
``origin/kalshi-train`` is dropped and counted.

**Contexts (D-50/D-60 merge, D-64b).** k = 20 contexts. A pair is an answer key if the Polymarket structural rules
(``scripts/label_bakeoff/rules.py``, in any task of that target) or Haiku (labels_v1) call it EQUIVALENT or BOUND;
otherwise it keeps Haiku's CLUE or UNRELATED label. The context shows only CLUE (``confirm.contexts.build_rows``).
A non-rule candidate without a usable labels_v1 label (none, or one made from text as of a later date than the task)
is dropped from the context and counted; a task that loses more than 25% of its candidates that way is dropped.

Read-only: pm.db, kalshi.db (twin check only: event titles and dates), labels_v1 (only ``labels_haiku.jsonl`` under
the label worktree's ``eval/labels_v1``), train-v1's task file (descriptive overlap count only).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "kalshi_confirm"), str(ROOT / "scripts" / "label_bakeoff")]

import build_cohort as bc  # noqa: E402
import rules as pm_rules  # noqa: E402  (scripts/label_bakeoff/rules.py)

from implied.confirm.contexts import build_rows, is_crypto  # noqa: E402
from implied.context import v4  # noqa: E402
from implied.data.kalshi_twins import k3_match, pairs_above, tfidf  # noqa: E402
from implied.data.kalshi_world import SEAL_TS  # noqa: E402
from implied.data.models import from_ts, to_ts  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402
from implied.forecaster.shrinkage import SHRINK_CONFIGS, STRATA  # noqa: E402
from implied.forecaster.splits import is_sports  # noqa: E402
from implied.forecaster.tasks import ForecastTask, TaskBuilder, build_context  # noqa: E402
from implied.forecaster.world import DAY  # noqa: E402

SEED = 20261208
VENUE = "polymarket"
SPLIT = {"first": "2025-07-01", "last": "2026-08-24", "truth_by": "2026-08-31", "fresh_from": None}
HORIZON, MARGIN, MIN_HISTORY, BAND = 7, 3.0, 0, (0.03, 0.97)  # train-v1 (scripts/train_v1/build_tasks.py)
TRUTH_MAX_AGE = 2 * DAY
HIDE_FRAC = bc.HIDE_FRAC  # 0.25
K = 20
MAX_UNLABELLED_SHARE = 0.25
KEY = ("EQUIVALENT", "BOUND")
KEPT = ("CLUE", "UNRELATED")

PM_DB = bc.PM_DB
KALSHI_DB = bc.KALSHI_DB
LABEL_DIR = (ROOT.parent / "priced-in-label" / "eval" / "labels_v1").resolve()
LABELS_FILE = LABEL_DIR / "labels_haiku.jsonl"
LABEL_ROWS = 47_522
TRAIN_V1_TASKS = Path(r"E:\priced-in-pc\priced-in\runs\tasks\train_v1_d32\train_masked.jsonl")
TRAIN_V1_SHA256 = "0056D972058A1585D87F3D5E0219708BAB7B82E3509AE5248FD43E8D08FD095F"
KTRAIN_REF = "origin/kalshi-train"
KTRAIN_TUNE = "eval/kalshi_train/tasks_tune.json"
OUT = ROOT / "eval" / "pm_train"
B_SOURCE = ("heuristic v1.2 base rates, implied.forecaster.shrinkage.SHRINK_CONFIGS['v1.2'] (D-45, frozen "
            "2026-12-01): mean target price at as-of + 7 d per stratum over train-v1's 6,000 Polymarket train tasks "
            "(runs/tasks/train_v1_d32/train_masked.jsonl, as-of 2025-07-01..2026-08-24); the B of the Polymarket "
            "signal test (scripts/signal_test/baselines.py: anchor_value(policy.shrink, ctx))")


def stratum_b() -> dict:
    return dict(SHRINK_CONFIGS["v1.2"].base_rates)


# ------------------------------------------------------------------ labels (labels_v1 only)
@dataclass(frozen=True)
class Label:
    kind: str
    strength: Optional[float]
    as_of: int


def read_haiku_labels(path: Path = LABELS_FILE, label_dir: Path = LABEL_DIR,
                      expected_rows: Optional[int] = LABEL_ROWS) -> dict:
    """{(target, candidate): Label} from labels_v1's Haiku file. Refuses any file outside ``label_dir``, any row that
    is not a Haiku labels-v1 row, duplicates, and a row count other than the frozen 47,522."""
    path, label_dir = Path(path).resolve(), Path(label_dir).resolve()
    if path.parent != label_dir or path.name != "labels_haiku.jsonl":
        raise ValueError(f"labels must come from {label_dir / 'labels_haiku.jsonl'}, not {path}")
    out, n = {}, 0
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            r = json.loads(line)
            key = (r["target_id"], r["candidate_id"])
            if r["label"] not in (*KEY, *KEPT):
                raise ValueError(f"{path}:{n}: label {r['label']!r}")
            if r.get("prompt_version") != "labels-v1" or "haiku" not in str(r.get("model", "")):
                raise ValueError(f"{path}:{n}: not a Haiku labels-v1 row")
            if type(r["as_of"]) is not int:
                raise ValueError(f"{path}:{n}: as_of")
            if key in out:
                raise ValueError(f"{path}:{n}: pair labelled twice {key}")
            s = r.get("strength")
            if r["label"] == "CLUE" and not (isinstance(s, (int, float)) and 0 <= s <= 1):
                raise ValueError(f"{path}:{n}: clue strength {s!r}")
            out[key] = Label(r["label"], float(s) if r["label"] == "CLUE" else None, r["as_of"])
    if expected_rows is not None and n != expected_rows:
        raise ValueError(f"{path}: {n} rows, expected {expected_rows}")
    return out


# ------------------------------------------------------------------ eligibility (no truth value is read)
def eligible_days(world, mid: str, first: int, last: int) -> dict:
    """{'bounds': bool, 'asof': [days], 'truth': [days]} for one market, train-v1 rules (see module doc).
    The as-of price is read at the as-of; the truth test looks at price *timestamps* only."""
    out = {"bounds": False, "asof": [], "truth": []}
    bounds = world.task_bounds(world.markets[mid], HORIZON, MARGIN, MIN_HISTORY)
    if bounds is None:
        return out
    lo, hi = max(bounds[0], first), min(bounds[1], last)
    lo = (lo + DAY - 1) // DAY * DAY
    hi = hi // DAY * DAY
    if lo > hi:
        return out
    out["bounds"] = True
    stamps = world.cache.series[mid][0]
    for t in range(int(lo), int(hi) + 1, DAY):
        if not world.task_open(mid, t):
            continue
        p = world.cache.at(mid, t)
        if p is None or not BAND[0] <= p <= BAND[1]:
            continue
        out["asof"].append(t)
        due = t + HORIZON * DAY
        i = int(np.searchsorted(stamps, due, side="right")) - 1
        if i >= 0 and due - int(stamps[i]) <= TRUTH_MAX_AGE:
            out["truth"].append(t)
    return out


def event_of(m) -> str:
    return m.series or m.id


def pool_by_event(world, markets: list, first: int, last: int) -> tuple[dict, dict]:
    """({event: {market: [days]}} after the truth-timestamp test, funnel counts)."""
    funnel = Counter()
    pool: dict = defaultdict(dict)
    stage_events = defaultdict(set)
    for mid in markets:
        e = eligible_days(world, mid, first, last)
        ev = event_of(world.markets[mid])
        for stage in ("bounds", "asof", "truth"):
            if e[stage]:
                stage_events[stage].add(ev)
                funnel[f"{stage}_markets"] += 1
        funnel["asof_market_days"] += len(e["asof"])
        funnel["truth_market_days"] += len(e["truth"])
        if e["truth"]:
            pool[ev][mid] = e["truth"]
    for stage, evs in stage_events.items():
        funnel[f"{stage}_events"] = len(evs)
    return {e: dict(sorted(v.items())) for e, v in sorted(pool.items())}, dict(funnel)


# ------------------------------------------------------------------ tasks
def make_task(world, builder: TaskBuilder, mid: str, t: int):
    """The Kalshi TRAIN task maker (``build_cohort.make_task``) with the Polymarket structural rules."""
    stratum, sibs, meta = builder._classify(mid, t)
    task_id = f"masked:{mid}:{from_ts(t)[:10]}:h{HORIZON}"
    hidden: list = []
    if sibs and bc.seeded("hide", task_id).random() < HIDE_FRAC:
        stratum, hidden, meta = "hidden-event", sorted(sibs), {"hidden_stratum": stratum}
    if "ladder_siblings" in meta:
        meta["ladder_siblings"] = sorted(meta["ladder_siblings"])
    m = world.markets[mid]
    stated = v4.deadline_for(v4.Contract(mid, m.title or "", m.rules or "", m.series, m.open_time, None), t)
    meta.update(event=event_of(m), category=m.category, venue=VENUE, deadline=stated.date,
                deadline_source=stated.source)
    task = ForecastTask(task_id, mid, t, float(HORIZON), "masked", stratum, hidden, None, meta)
    context = build_context(world, task, k=K)
    keep, removed = [], []
    for c in context.candidates:
        label, why = pm_rules.label(world, mid, c.market_id, t)
        if label is None:
            keep.append({"id": c.market_id, "same_event": c.same_event})
        else:
            removed.append({"id": c.market_id, "label": label, "why": why})
    return task, {"candidates": keep, "removed_keys": removed}


def check_split_dates(tasks: list) -> None:
    lo, hi, by = to_ts(SPLIT["first"]), to_ts(SPLIT["last"]), to_ts(SPLIT["truth_by"])
    for t in tasks:
        due = t.as_of + int(round(t.horizon_days * DAY))
        if not lo <= t.as_of <= hi or due > by or due >= SEAL_TS or t.as_of % DAY:
            raise ValueError(f"{t.task_id} outside the train window {SPLIT}")
        if t.truth is not None:
            raise ValueError(f"{t.task_id} carries a truth value")


def guard(tasks: list, contexts: dict, world, where: str) -> None:
    """D-54: no task, target, hidden market, sibling, candidate or removed key of a listed event or market."""
    exclusions.check_tasks(tasks, where, world)
    ids = [c["id"] for ctx in contexts.values() for c in ctx["candidates"]]
    ids += [k["id"] for ctx in contexts.values() for k in ctx["removed_keys"]]
    exclusions.check_ids(ids, where + " candidates")
    exclusions.check_markets([world.markets[i] for i in set(ids)], where + " candidate events")


# ------------------------------------------------------------------ D-50/D-60 merge with labels_v1
def merge(tasks: list, contexts: dict, labels: dict, max_share: float = MAX_UNLABELLED_SHARE) -> dict:
    """The D-60 merge (``scripts/kalshi_confirm/labels/merge_labels.merge``) on labels_v1, with one change: a non-rule
    candidate without a usable Haiku label is dropped from the context (counted), and a task whose dropped share of
    its k = 20 candidates (structural keys included) is above ``max_share`` is dropped.

    A label is usable for a task if it was made from text as of a date <= the task's as-of. A Haiku key still removes
    the candidate whatever its date (removing is the conservative side). Returns contexts, kept and dropped tasks and
    counts."""
    rules: dict = {}
    for t in tasks:
        for k in contexts[t.task_id]["removed_keys"]:
            rules.setdefault((t.target_id, k["id"]), {"label": k["label"], "why": k["why"]})
    merged, dropped_tasks = {}, {}
    rows = Counter()
    for t in sorted(tasks, key=lambda t: t.task_id):
        here = contexts[t.task_id]
        shown = [(c["id"], c["same_event"]) for c in here["candidates"]]
        shown += [(k["id"], None) for k in here["removed_keys"]]
        keep, removed, missing, later = [], [], [], []
        for cid, same in shown:
            pair = (t.target_id, cid)
            rule, lab = rules.get(pair), labels.get(pair)
            haiku = lab.kind if lab else None
            by = (["rules"] if rule else []) + (["haiku"] if haiku in KEY else [])
            if by:
                removed.append({"id": cid, "by": by, "rules": rule["label"] if rule else None, "haiku": haiku})
                rows["removed_key_by_" + "_and_".join(by)] += 1
            elif lab is None:
                missing.append(cid)
            elif lab.as_of > t.as_of:
                later.append(cid)
            else:
                keep.append({"id": cid, "same_event": same, "label": haiku,
                             "strength": lab.strength if haiku == "CLUE" else None})
                rows["kept_" + haiku] += 1
        n = len(shown)
        lost = len(missing) + len(later)
        entry = {"target_id": t.target_id, "candidates": keep, "removed_keys": removed,
                 "no_label": sorted(missing), "label_after_as_of": sorted(later), "shown": n,
                 "lost_share": round(lost / n, 4) if n else 0.0}
        rows["candidate_rows"] += n
        if n and lost / n > max_share:
            dropped_tasks[t.task_id] = entry
            rows["rows_in_dropped_tasks"] += n
            continue
        rows["candidates_dropped_no_label"] += len(missing)
        rows["candidates_dropped_label_after_as_of"] += len(later)
        merged[t.task_id] = entry
    return {"contexts": merged, "dropped_tasks": dropped_tasks, "rows": dict(sorted(rows.items()))}


# ------------------------------------------------------------------ cross-venue twins (K3) with Kalshi TUNE
def tune_events_from_git(ref: str = KTRAIN_REF, path: str = KTRAIN_TUNE) -> tuple[list, dict]:
    """Kalshi TUNE event tickers of the kalshi-train task file at ``ref`` (git object read; nothing checked out)."""
    commit = subprocess.run(["git", "rev-parse", ref], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    blob = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout
    body = json.loads(blob.decode("utf-8"))
    if body["split"] != "tune":
        raise ValueError(f"{ref}:{path} is not the TUNE file")
    import hashlib

    events = sorted({t["meta"]["event"] for t in body["tasks"]})
    return events, {"ref": ref, "commit": commit.strip(), "path": path,
                    "sha256": hashlib.sha256(blob).hexdigest().upper(), "events": len(events),
                    "tasks": len(body["tasks"])}


def k3_twins(k_events: list, p_events_text: list, p_events_match: list, tune_idx: list, pm_idx: list) -> dict:
    """{pm event index: (kalshi event key, cosine)} for each Polymarket event in ``pm_idx`` with a K3 twin among the
    Kalshi events ``tune_idx``. TF-IDF over every Kalshi and Polymarket event, as the cohort's exclusion list; the
    match errs wide (``undated_ok=True``; Polymarket dates include ``close_time``)."""
    nk = len(k_events)
    X = tfidf([e.text for e in k_events + p_events_text])
    everything = k_events + p_events_match
    out: dict = {}
    for i, j, s in pairs_above(X, tune_idx, [nk + j for j in pm_idx]):
        if k3_match(everything[i], everything[j], undated_ok=True):
            p = j - nk
            if s > out.get(p, (None, 0.0))[1]:
                out[p] = (everything[i].key, round(s, 4))
    return out


def twin_drop(pool: dict, events_cache: Optional[str]) -> tuple[dict, dict]:
    """Drop Polymarket events that are K3 twins of a Kalshi TUNE event. Returns (pool, report)."""
    from implied.data.kalshi_world import load_kalshi_events

    tune, meta = tune_events_from_git()
    if events_cache and os.path.exists(events_cache):
        with open(events_cache, "rb") as f:
            kalshi, _ = pickle.load(f)
    else:
        kalshi, universe = load_kalshi_events(KALSHI_DB)
        if events_cache:
            Path(events_cache).parent.mkdir(parents=True, exist_ok=True)
            with open(events_cache, "wb") as f:
                pickle.dump((kalshi, universe), f)
    k_events = [bc.kalshi_event(e) for e in kalshi]
    index = {e.key: i for i, e in enumerate(k_events)}
    missing = [e for e in tune if e not in index]
    if missing:
        raise ValueError(f"{len(missing)} TUNE events not among the Kalshi core events, e.g. {missing[:3]}")
    pm = bc.pm_events(PM_DB)
    slugs = sorted(pm)
    absent = [e for e in pool if e not in pm]
    if absent:
        raise ValueError(f"{len(absent)} pool events not found by pm_events, e.g. {absent[:3]}")
    text = [bc.pm_event(s, pm[s], with_close=False) for s in slugs]
    match = [bc.pm_event(s, pm[s], with_close=True) for s in slugs]
    pos = {s: j for j, s in enumerate(slugs)}
    hits = k3_twins(k_events, text, match, [index[e] for e in tune], [pos[e] for e in sorted(pool)])
    dropped = {slugs[j]: {"kalshi_tune_event": k, "cosine": s} for j, (k, s) in sorted(hits.items())}
    kept = {e: v for e, v in pool.items() if e not in dropped}
    return kept, {**meta, "rule": "K3: title cosine >= 0.5, activity overlap >= 1 day, dates within 45 days "
                  "(undated_ok, close_time counted: errs wide)", "events_dropped": len(dropped),
                  "market_days_dropped": sum(len(d) for e in dropped for d in pool[e].values()),
                  "dropped": dropped}


# ------------------------------------------------------------------ descriptive overlap with train-v1
def train_v1_overlap(tasks: list, path: Path = TRAIN_V1_TASKS, sha: str = TRAIN_V1_SHA256) -> dict:
    """How many of these events / tasks / targets are NOT in train-v1's 6,000 train tasks. Ids only."""
    got = bc.sha256(path)
    if got != sha:
        raise ValueError(f"{path} hash {got} != {sha}")
    old = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    ev = {(o["meta"].get("event") or o["target_id"]) for o in old}
    tg = {o["target_id"] for o in old}
    ta = {(o["target_id"], o["as_of"]) for o in old}
    mine_ev = {t.meta["event"] for t in tasks}
    new_ev = mine_ev - ev
    return {"train_v1_tasks": len(old), "train_v1_events": len(ev),
            "events": len(mine_ev), "events_not_in_train_v1": len(new_ev),
            "tasks_on_events_not_in_train_v1": sum(t.meta["event"] in new_ev for t in tasks),
            "tasks": len(tasks), "tasks_not_in_train_v1": sum((t.target_id, t.as_of) not in ta for t in tasks),
            "targets": len({t.target_id for t in tasks}),
            "targets_not_in_train_v1": len({t.target_id for t in tasks} - tg),
            "train_v1_sha256": got}


# ------------------------------------------------------------------ summary
def summarise(tasks: list, rows: dict) -> dict:
    per_event = Counter(t.meta["event"] for t in tasks)
    month_events = defaultdict(set)
    for t in tasks:
        month_events[from_ts(t.as_of)[:7]].add(t.meta["event"])
    clues = [len(r["clues"]) for r in rows.values()]
    crypto_tasks = sum(r["crypto"] for r in rows.values())
    crypto_events = {r["event"] for r in rows.values() if r["crypto"]}
    return {
        "events": len(per_event), "tasks": len(tasks), "targets": len({t.target_id for t in tasks}),
        "tasks_per_event": bc.table(Counter(per_event.values())),
        "mean_tasks_per_event": round(len(tasks) / max(len(per_event), 1), 3),
        "tasks_by_stratum": bc.table(Counter(t.stratum for t in tasks)),
        "tasks_by_category": bc.table(Counter(t.meta["category"] or "?" for t in tasks)),
        "events_by_category": bc.table(Counter(next(t.meta["category"] or "?" for t in tasks if t.meta["event"] == e)
                                               for e in per_event)),
        "tasks_by_as_of_month": bc.table(Counter(from_ts(t.as_of)[:7] for t in tasks)),
        "events_by_as_of_month": {k: len(v) for k, v in sorted(month_events.items())},
        "as_of_range": [from_ts(min(t.as_of for t in tasks))[:10], from_ts(max(t.as_of for t in tasks))[:10]]
        if tasks else None,
        "crypto_tasks": crypto_tasks, "crypto_task_share": round(crypto_tasks / max(len(tasks), 1), 4),
        "crypto_events": len(crypto_events), "crypto_event_share": round(len(crypto_events) / max(len(per_event), 1), 4),
        "sports_tasks": 0, "sports_share": 0.0,
        "clues_per_task_min_median_max_mean": [min(clues), int(np.median(clues)), max(clues),
                                               round(float(np.mean(clues)), 2)] if clues else None,
        "tasks_without_clues": sum(c == 0 for c in clues),
        "v12_fallbacks": sum(r["v"]["fallback"] for r in rows.values()),
    }


def report_md(s: dict) -> str:
    sm, mg, tw, ov, fu = s["summary"], s["merge"], s["twins"], s["train_v1_overlap"], s["funnel"]

    def tab(d: dict, head: str) -> list:
        return [f"| {head} | n |", "|---|---:|", *[f"| {k} | {v:,} |" for k, v in d.items()], ""]

    lines = [
        "# Polymarket TRAIN tasks for the clue-reader (Prompt 28, `pm_train`)", "",
        "Masked Polymarket TRAINING tasks (horizon 7 d, as-of 2025-07-01 .. 2026-08-24, as-of + 7 d <= 2026-08-31, "
        "non-sports) with clue-only contexts from labels_v1 (Haiku, no new model call). Same task format as "
        "`eval/kalshi_train/tasks_train.json` plus `venue` (file head and each task's `meta`). Tasks carry "
        "`truth: null`; no truth price or outcome was read.", "",
        "## Counts", "",
        "| | n |", "|---|---:|",
        f"| events | {sm['events']:,} |", f"| tasks | {sm['tasks']:,} |", f"| targets | {sm['targets']:,} |",
        f"| sports tasks | {sm['sports_tasks']} |",
        f"| crypto tasks (D-61) | {sm['crypto_tasks']:,} ({sm['crypto_task_share']:.1%}) |",
        f"| crypto events | {sm['crypto_events']:,} ({sm['crypto_event_share']:.1%}) |",
        f"| tasks without any clue | {sm['tasks_without_clues']:,} |",
        f"| clues per task min / median / max / mean | {sm['clues_per_task_min_median_max_mean']} |",
        f"| events / tasks NOT in train-v1's 6,000 tasks | {ov['events_not_in_train_v1']:,} / "
        f"{ov['tasks_not_in_train_v1']:,} (targets {ov['targets_not_in_train_v1']:,}) |", "",
        "## Funnel", "",
        "| step | events | tasks / market-days |", "|---|---:|---:|",
        *[f"| {r['step']} | {r.get('events', '')} | {r.get('n', '')} |" for r in fu], "",
        "## Dropped", "",
        f"- K3 twins of a Kalshi TUNE event ({tw['ref']} {tw['commit'][:7]}, {tw['events']} TUNE events): "
        f"{tw['events_dropped']} Polymarket events dropped ({tw['market_days_dropped']:,} eligible market-days): "
        + "; ".join(f"`{e}` (twin of `{d['kalshi_tune_event']}`, cosine {d['cosine']})"
                    for e, d in tw["dropped"].items()) + ".",
        f"- D-54: {s['world_markets_removed_by_exclusion_list']:,} pm.db markets of listed events removed from the "
        "world before the TF-IDF index was fitted (not targets, siblings or candidates).",
        f"- Candidates without a labels_v1 label, dropped from kept tasks' contexts: "
        f"{mg['rows'].get('candidates_dropped_no_label', 0):,}; with a label made from text after the task's as-of: "
        f"{mg['rows'].get('candidates_dropped_label_after_as_of', 0):,}.",
        f"- Tasks dropped for losing more than 25% of their candidates that way: {mg['tasks_dropped']:,} "
        f"of {mg['tasks_before']:,} ({mg['events_lost']:,} events left with no task).", "",
        "## Strata, B", "", "| stratum | tasks | B |", "|---|---:|---:|",
        *[f"| {k} | {sm['tasks_by_stratum'].get(k, 0):,} | {s['b'][k]} |" for k in STRATA], "",
        f"B source: {B_SOURCE}.", "",
        "## As-of months", "", "| month | tasks | events |", "|---|---:|---:|",
        *[f"| {m} | {n:,} | {sm['events_by_as_of_month'][m]:,} |" for m, n in sm["tasks_by_as_of_month"].items()], "",
        "## Categories", "",
        *tab(sm["tasks_by_category"], "category (tasks)"),
        "## Rules and where they differ from Kalshi TRAIN", "",
        "- Same eligibility as the signal-test cohort (train-v1 `TaskBuilder.build` rules, D-32): zero days of "
        "history, 3-day margin before the last price / close_time, as-of price in [0.03, 0.97] (at most 4 days old), "
        "a price at as-of + 7 d at most 2 days old (decided from timestamps), whole days.",
        "- Price source: pm.db `prices` (bid/ask mid, else last price) through `World.View`; Kalshi: daily candles "
        "through `KalshiView`.",
        "- Volume: no rule. pm.db has no as-of volume (its lifetime USD volume would be look-ahead); Kalshi requires "
        ">= 5,000 contracts traded by the as-of.",
        "- Interval end: last price / close_time minus 10 days (train-v1), not Kalshi's stated deadline; history "
        "0 days, not 14. No recurring cap (Kalshi only).",
        "- Draw: Kalshi TRAIN draw (`build_cohort.draw_tasks`, <= 4 per event, >= 7 days apart), hidden-event 0.25 "
        "(`build_cohort.make_task` rule), seed 20261208.",
        "- Merge (D-50/D-60, D-64b): key if Polymarket structural rules (any task of the target) or Haiku say "
        "EQUIVALENT/BOUND; only Haiku CLUE is shown; UNRELATED hidden.", "",
        "## Files", "", "| file | bytes | SHA-256 |", "|---|---:|---|",
        *[f"| `{v['path']}` | {v['bytes']:,} | `{v['sha256']}` |" for k, v in s["files"].items()
          if k != "build_report.md"], "",
        "This report's own hash is in `build_summary.json`.", "",
        "Inputs: " + ", ".join(f"{k} `{v}`" for k, v in s["inputs_sha256"].items()) + ".", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--events-cache", help="pickle of load_kalshi_events (runs/ only)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import implied

    bc.log(f"implied from {implied.__file__}")
    if Path(implied.__file__).resolve().parents[2] != ROOT:
        raise SystemExit(f"STOP: implied imported from {implied.__file__}, not this worktree")
    bc.SEED = SEED  # bc.seeded() and bc.draw_tasks read this module global
    dbs ={"pm.db": PM_DB, "kalshi.db": KALSHI_DB}
    bc.check_dbs(dbs, "before")

    labels = read_haiku_labels()
    labels_sha = bc.sha256(LABELS_FILE)
    bc.log(f"labels_v1 Haiku pairs {len(labels):,}")

    from implied.data import MarketStore
    from implied.forecaster.world import World

    full = World(MarketStore(PM_DB, readonly=True))
    world = exclusions.training_world(full)
    removed = len(full.markets) - len(world.markets)
    del full
    bc.log(f"world: {len(world.markets):,} markets after removing {removed:,} listed (D-54)")
    first, last = to_ts(SPLIT["first"]), to_ts(SPLIT["last"])
    indexed = [m for m in world.index.markets]
    nonsports = [m.id for m in indexed if not is_sports(m)]
    funnel = [{"step": "pm.db markets with prices, not on the D-54 list", "events": len({event_of(m) for m in indexed}),
               "n": len(indexed)},
              {"step": "non-sports (D-48)", "events": len({event_of(world.markets[m]) for m in nonsports}),
               "n": len(nonsports)}]
    pool, f = pool_by_event(world, nonsports, first, last)
    funnel += [{"step": "eligible interval meets the train window", "events": f.get("bounds_events", 0),
                "n": f.get("bounds_markets", 0)},
               {"step": "as-of price in band (market-days)", "events": f.get("asof_events", 0),
                "n": f.get("asof_market_days", 0)},
               {"step": "price at as-of + 7 d exists (market-days)", "events": f.get("truth_events", 0),
                "n": f.get("truth_market_days", 0)}]
    bc.log(funnel)

    pool, twins = twin_drop(pool, args.events_cache)
    funnel.append({"step": "not a K3 twin of a Kalshi TUNE event", "events": len(pool),
                   "n": sum(len(d) for v in pool.values() for d in v.values())})
    drawn = {e: bc.draw_tasks(e, pool[e]) for e in sorted(pool)}
    funnel.append({"step": "tasks drawn: <= 4 per event, >= 7 days apart, seed 20261208", "events": len(drawn),
                   "n": sum(map(len, drawn.values()))})
    bc.log(funnel[-1])

    builder = TaskBuilder(world, seed=SEED)
    tasks, contexts = [], {}
    for e in sorted(drawn):
        for mid, t in drawn[e]:
            task, ctx = make_task(world, builder, mid, t)
            tasks.append(task)
            contexts[task.task_id] = ctx
    tasks.sort(key=lambda t: t.task_id)
    check_split_dates(tasks)
    guard(tasks, contexts, world, "pm_train tasks")
    if any(is_sports(world.markets[t.target_id]) for t in tasks):
        raise ValueError("sports task (D-48)")

    m = merge(tasks, contexts, labels)
    kept = [t for t in tasks if t.task_id in m["contexts"]]
    events_before = {t.meta["event"] for t in tasks}
    events_after = {t.meta["event"] for t in kept}
    funnel.append({"step": "tasks losing <= 25% of candidates to missing labels", "events": len(events_after),
                   "n": len(kept)})
    bc.log(funnel[-1])
    kept_ctx = {t.task_id: contexts[t.task_id] for t in kept}
    guard(kept, kept_ctx, world, "pm_train kept tasks")

    task_dicts = [json.loads(t.to_json()) for t in kept]
    body = {"tasks": task_dicts, "contexts": kept_ctx}
    for_rows = {tid: {**c, "unlabelled": []} for tid, c in m["contexts"].items()}  # no-label candidates are not
    rows = build_rows(world, task_dicts, body, for_rows)  # in c["candidates"], so they cannot be shown
    b = stratum_b()
    for t in kept:
        r = rows[t.task_id]
        r.update(venue=VENUE, split="train", b=b[t.stratum])
        shown = {c["id"] for c in r["clues"]}
        assert shown <= {c["id"] for c in m["contexts"][t.task_id]["candidates"] if c["label"] == "CLUE"}
    exclusions.check_events((r["event"] for r in rows.values()), "pm_train contexts: events")
    exclusions.check_ids([i for r in rows.values() for i in [r["target_id"], *(c["id"] for c in r["clues"])]],
                         "pm_train contexts: ids")
    exclusions.check_rows(list(rows.values()), "pm_train contexts: rows")
    exclusions.check_rows(task_dicts, "pm_train tasks: rows")

    overlap = train_v1_overlap(kept)
    summary = summarise(kept, rows)
    mg = {"rows": m["rows"], "tasks_before": len(tasks), "tasks_dropped": len(m["dropped_tasks"]),
          "events_lost": len(events_before - events_after),
          "dropped_task_ids": sorted(m["dropped_tasks"]),
          "kept_context_rows": dict(sorted(Counter(c["label"] for x in m["contexts"].values()
                                                   for c in x["candidates"]).items()))}

    out.mkdir(parents=True, exist_ok=True)
    head = {"note": "Masked Polymarket TRAINING tasks without truth (Prompt 28). contexts: candidates the structural "
                    "rules leave and the structural answer keys removed (kalshi-train format); the clue-only contexts "
                    "are in contexts_train.json.", "split": "train", "venue": VENUE, "seed": SEED, "rules": SPLIT}
    files = {}
    text = bc.one_per_line(head, tasks=task_dicts, contexts=kept_ctx)
    files["tasks_train.json"] = {"path": "eval/pm_train/tasks_train.json", "bytes": len(text.encode()),
                                 "sha256": bc.write(out / "tasks_train.json", text)}
    meta = {"decisions": ["D-32", "D-45", "D-48", "D-49", "D-50", "D-54", "D-60", "D-61", "D-64b"], "venue": VENUE,
            "split": "train", "rule": "only pairs Haiku (labels_v1) labelled CLUE after the D-60 merge (structural "
            "keys and Haiku EQUIVALENT/BOUND removed; UNRELATED not shown); prices at the as-of through World.View; "
            "v = heuristic v1.2 on the same clue-only context", "b": b, "b_source": B_SOURCE,
            "labels_v1_haiku_sha256": labels_sha, "tasks_sha256": files["tasks_train.json"]["sha256"],
            "max_unlabelled_share": MAX_UNLABELLED_SHARE}
    text = bc.one_per_line(meta, rows=rows, merge={k: {kk: vv for kk, vv in v.items() if kk != "candidates"}
                                                   for k, v in m["contexts"].items()})
    files["contexts_train.json"] = {"path": "eval/pm_train/contexts_train.json", "bytes": len(text.encode()),
                                    "sha256": bc.write(out / "contexts_train.json", text)}
    s = {"prompt": "Prompt 28 pm_train", "seed": SEED, "split": SPLIT, "venue": VENUE, "b": b,
         "parameters": {"horizon_days": HORIZON, "margin_days": MARGIN, "min_history_days": MIN_HISTORY,
                        "price_band": list(BAND), "truth_max_age_days": TRUTH_MAX_AGE // DAY,
                        "hide_event_frac": HIDE_FRAC, "context_k": K, "tasks_per_event": bc.TASKS_PER_EVENT,
                        "as_of_spacing_days": bc.SPACING_DAYS, "max_unlabelled_share": MAX_UNLABELLED_SHARE},
         "inputs_sha256": {**bc.DB_SHA256, "labels_v1/labels_haiku.jsonl": labels_sha,
                           "excluded_from_training.json": bc.sha256(exclusions.EXCLUSION_FILE),
                           "train_v1 train_masked.jsonl": overlap["train_v1_sha256"],
                           "kalshi-train tasks_tune.json": twins["sha256"]},
         "world_markets_removed_by_exclusion_list": removed, "funnel": funnel, "summary": summary, "merge": mg,
         "twins": twins, "train_v1_overlap": overlap, "files": files}
    s["files"]["build_report.md"] = {"path": "eval/pm_train/build_report.md", "bytes": 0, "sha256": "(this file)"}
    rep = report_md(s)
    s["files"]["build_report.md"].update(bytes=len(rep.encode()), sha256=write_text(out / "build_report.md", rep))
    bc.write(out / "build_summary.json", json.dumps(s, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    bc.check_dbs(dbs, "after")
    print(json.dumps({"summary": summary, "merge": {k: v for k, v in mg.items() if k != "dropped_task_ids"},
                      "twins": {k: v for k, v in twins.items() if k != "dropped"}, "overlap": overlap,
                      "files": files}, indent=1))
    return 0


def write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return bc.sha256(path)


if __name__ == "__main__":
    sys.exit(main())
