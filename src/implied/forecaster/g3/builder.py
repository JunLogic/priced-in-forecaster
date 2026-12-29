"""Event-balanced G3 task builder (§4.2, §4.3, §13). Reads one snapshot, writes the task file, the truth file and the
manifest, and builds ONCE.

What is frozen by the text (§4.3): the D-32 filters and eligibility rules (``common.enumerate_eligible``), builder seed
4040, seeded round-robin over events within each stratum, equal strata, q = min(800, smallest stratum), run only if
N >= 800 and E >= 100 (§4.2), the snapshot's recorded SHA-256, stratum assignment with hiding at 0.25.

Details the text leaves to stage 2 (to be recorded in DECISIONS in the stage-2 commit; A1.4). The most literal reading
is implemented:

1. **Hidden-event pools.** As in ``TaskBuilder.build``, hiding is a per-task draw: every eligible market-day that has
   same-event siblings (pre-hiding stratum ladder or siblings) is hidden with probability 0.25 and then belongs to the
   ``hidden-event`` pool (its siblings are hidden from the policy, ``meta["hidden_stratum"]`` keeps the old stratum);
   otherwise it stays in its own pool. Each market-day is in exactly one pool, so pools are disjoint. The "supply" of a
   stratum for q is the size of its pool AFTER this draw.
2. **Order and random generator.** One ``numpy.random.SeedSequence([4040, k])`` per purpose: k = 1 the hiding draw
   (market-days visited sorted by event, market id, day; one ``random()`` for each day with siblings); k = 11..14 the
   round-robin of ladder, siblings, isolated, hidden-event in that order (event order = ``permutation`` of the sorted
   event keys; each visit draws one unused market-day uniformly with ``integers``). Each stratum has its own stream, so a
   stratum's draw does not depend on the others.
3. **Truth.** The task file carries no truth (``truth`` is null); truth is in a separate file with its own SHA-256, so
   the scorer can write its predictions and its TEST_LOG row before any truth is parsed.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ...data import MarketStore
from ...data.models import to_ts
from ..splits import G3, TASK_DATE_LIMIT, Split, is_sports
from ..tasks import ForecastTask, save_tasks
from ..world import World
from .common import (BAND, BUILDER_SEED, HIDE, HORIZON, MARGIN, MIN_EVENTS, MIN_HISTORY, MIN_N, PM_DB_SHA256, Q_MAX,
                     STRATA, EligibleDay, day_str, enumerate_eligible, sha256_file, slice_counts)
from .supply import audit_drawn, supply_report

TASKS_FILE, TRUTH_FILE, SUPPLY_FILE, MANIFEST_FILE = "g3_tasks.jsonl", "g3_truth.jsonl", "g3_supply.json", "manifest.json"
HIDE_STREAM = 1
STRATUM_STREAM = {"ladder": 11, "siblings": 12, "isolated": 13, "hidden-event": 14}


class BuildRefused(RuntimeError):
    """The builder refused to run (wrong snapshot hash, second build, wrong split ...)."""


@dataclass(frozen=True)
class BuildParams:
    seed: int = BUILDER_SEED
    q_max: int = Q_MAX
    min_n: int = MIN_N
    min_events: int = MIN_EVENTS
    hide_frac: float = HIDE


FROZEN = BuildParams()


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def hide_draw(days, params: BuildParams = FROZEN) -> set:
    """The per-market-day hiding draw: keys (market_id, t) of the days that become ``hidden-event``."""
    rng = _rng(params.seed, HIDE_STREAM)
    hidden = set()
    for d in sorted(days, key=lambda x: (x.event, x.market_id, x.t)):
        if d.sibs and rng.random() < params.hide_frac:
            hidden.add((d.market_id, d.t))
    return hidden


def make_pools(days, params: BuildParams = FROZEN) -> dict:
    """{stratum: {event: [EligibleDay, ...]}}: ladder / siblings / isolated after the hiding draw, plus hidden-event."""
    hidden = hide_draw(days, params)
    pools: dict = {s: defaultdict(list) for s in STRATA}
    for d in days:  # ``days`` is in (market id, day) order, so each event's list is too
        s = "hidden-event" if (d.market_id, d.t) in hidden else d.stratum
        pools[s][d.event].append(d)
    return {s: dict(p) for s, p in pools.items()}


def round_robin(pool: dict, q: int, rng: np.random.Generator) -> list:
    """Seeded round-robin over events: visit events in a seeded random order, draw one unused market-day uniformly
    from each, repeat in rounds until ``q`` are drawn or the pool is empty (§4.3 item 2)."""
    events = sorted(pool)
    order = [events[i] for i in rng.permutation(len(events))]
    left = {e: list(pool[e]) for e in events}
    out: list = []
    while len(out) < q:
        progressed = False
        for e in order:
            if not left[e]:
                continue
            out.append(left[e].pop(int(rng.integers(len(left[e])))))
            progressed = True
            if len(out) == q:
                break
        if not progressed:
            break
    return out


@dataclass
class Plan:
    pools: dict
    supply: dict  # stratum -> market-days in its pool after the hiding draw
    q: int
    drawn: dict = field(default_factory=dict)  # stratum -> [EligibleDay] in draw order
    n: int = 0
    events: int = 0
    run: bool = False
    reason: str = ""


def plan_draw(days, params: BuildParams = FROZEN) -> Plan:
    pools = make_pools(days, params)
    supply = {s: sum(len(v) for v in pools[s].values()) for s in STRATA}
    q = min(params.q_max, min(supply.values()))
    plan = Plan(pools, supply, q)
    for s in STRATA:
        plan.drawn[s] = round_robin(pools[s], q, _rng(params.seed, STRATUM_STREAM[s])) if q > 0 else []
    plan.n = sum(len(v) for v in plan.drawn.values())
    plan.events = len({d.event for v in plan.drawn.values() for d in v})
    bad = []
    if plan.n < params.min_n:
        bad.append(f"N = {plan.n} < {params.min_n}")
    if plan.events < params.min_events:
        bad.append(f"E = {plan.events} < {params.min_events}")
    plan.run = not bad
    plan.reason = "; ".join(bad) if bad else "N and E meet the §4.2 floor"
    return plan


def m_eff(sizes) -> Optional[float]:
    s = np.asarray(list(sizes), float)
    return float((s ** 2).sum() / s.sum()) if len(s) and s.sum() else None


def to_tasks(plan: Plan, markets_by_id: dict, split: Split) -> tuple[list, dict]:
    """Public tasks (truth = None) in draw order (strata in ``STRATA`` order), and {task_id: truth}."""
    tasks, truth = [], {}
    for s in STRATA:
        for d in plan.drawn[s]:
            m = markets_by_id[d.market_id]
            meta = d.meta_dict()
            hidden: list = []
            if s == "hidden-event":
                hidden, meta = list(d.sibs), {"hidden_stratum": d.stratum}
            meta.update({"event": m.series, "category": m.category, "price_at_as_of": d.p_now})
            t = ForecastTask(f"masked:{m.id}:{day_str(d.t)}:h{HORIZON:g}", m.id, d.t, HORIZON, "masked", s, hidden,
                             None, meta)
            assert split.start_ts <= t.as_of and t.eval_time <= split.end_ts, t.task_id
            tasks.append(t)
            truth[t.task_id] = d.truth
    return tasks, truth


def describe_plan(plan: Plan, tasks, markets_by_id: dict, q_max: int = Q_MAX) -> dict:
    per, all_sizes = {}, defaultdict(int)
    for s in STRATA:
        ev = defaultdict(int)
        for d in plan.drawn[s]:
            ev[d.event] += 1
            all_sizes[d.event] += 1
        per[s] = {"tasks": len(plan.drawn[s]), "events": len(ev), "m_eff": m_eff(ev.values()),
                  "max_tasks_per_event": max(ev.values()) if ev else 0, "pool_market_days": plan.supply[s],
                  "pool_events": len(plan.pools[s])}
    ao = [t.as_of for t in tasks]
    return {"n": plan.n, "events": plan.events, "q": plan.q, "m_eff": m_eff(all_sizes.values()),
            "fallback": plan.q < q_max, "run": plan.run, "reason": plan.reason, "per_stratum": per,
            "as_of_range": [day_str(min(ao)), day_str(max(ao))] if ao else None,
            "slices": slice_counts(tasks, markets_by_id) if tasks else None}


def _load_world(path: str) -> World:
    return World(MarketStore(path, readonly=True))


def compute_plan(world: World, split: Split, params: BuildParams = FROZEN):
    """The whole pre-draw pipeline on one world: eligible days, supply counts, pools, draw. No file is written."""
    markets = world.index.markets
    ns = [m for m in markets if not is_sports(m)]
    sp = [m for m in markets if is_sports(m)]
    ns_days = enumerate_eligible(world, ns, split.start_ts, split.end_ts)
    sp_days = enumerate_eligible(world, sp, split.start_ts, split.end_ts)
    supply = supply_report(world, split, ns_days, sp_days)  # BEFORE sampling
    plan = plan_draw(ns_days, params)
    by_id = {m.id: m for m in markets}
    tasks, truth = to_tasks(plan, by_id, split)
    supply["title_audit_drawn_tasks"] = audit_drawn(tasks, by_id)
    return plan, tasks, truth, supply, by_id


def _write_x(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as f:  # exclusive: never overwrite
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def build_once(snapshot: str, out_dir: str, recorded_sha256: str, *, split: Split = G3,
               params: BuildParams = FROZEN, code_commit: Optional[str] = None) -> dict:
    """The one official build. Refuses a snapshot whose SHA-256 is not the recorded one, the pm.db snapshot, a split
    other than G3, and any second build into the same directory (a finished build has a manifest)."""
    if split.name != "g3":
        raise BuildRefused(f"build_once builds the g3 split only (got {split.name!r}); use dry_run for the train window")
    snap = Path(snapshot)
    if snap.name == "pm.db":
        raise BuildRefused("pm.db is never a G3 snapshot")
    if not snap.is_file():
        raise BuildRefused(f"snapshot {snap} does not exist")
    if not recorded_sha256 or len(recorded_sha256) != 64:
        raise BuildRefused("no recorded snapshot SHA-256 (it must be committed before any task is built, §5.1)")
    sha = sha256_file(snap)
    if sha == PM_DB_SHA256:
        raise BuildRefused("the snapshot is pm.db (by hash)")
    if sha.lower() != recorded_sha256.lower():
        raise BuildRefused(f"snapshot SHA-256 {sha} != recorded {recorded_sha256}")
    out = Path(out_dir)
    if (out / MANIFEST_FILE).exists() or any((out / f).exists() for f in (TASKS_FILE, TRUTH_FILE, SUPPLY_FILE)):
        raise BuildRefused(f"{out} already holds a G3 build: the tasks are built once (§8.1 step 4)")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    world = _load_world(str(snap))
    plan, tasks, truth, supply, by_id = compute_plan(world, split, params)
    world.store.conn.close()
    if sha256_file(snap) != sha:
        raise BuildRefused("the snapshot changed while it was read")
    # supply first (it was computed before the draw), then tasks, truth, manifest last: the manifest marks "built"
    _write_x(out / SUPPLY_FILE, json.dumps(supply, indent=1, sort_keys=True) + "\n")
    tp = out / TASKS_FILE
    with open(tp, "x", encoding="utf-8", newline="\n") as f:  # save_tasks opens "w"; keep the exclusive create here
        for t in tasks:
            f.write(t.to_json() + "\n")
        f.flush()
        os.fsync(f.fileno())
    _write_x(out / TRUTH_FILE, "".join(json.dumps({"task_id": k, "truth": v}) + "\n" for k, v in truth.items()))
    desc = describe_plan(plan, tasks, by_id, params.q_max)
    manifest = {
        "label": "G3 December 2026 task build (once)", "split": {"name": split.name, "from": split.start,
                                                                 "until": split.end, "seed": split.seed},
        "builder_seed": params.seed, "params": {"horizon_days": HORIZON, "min_history_days": MIN_HISTORY,
                                                "margin_days": MARGIN, "price_band": list(BAND),
                                                "hide_fraction": params.hide_frac, "q_max": params.q_max,
                                                "min_n": params.min_n, "min_events": params.min_events},
        "snapshot": {"name": snap.name, "sha256": sha, "recorded_sha256": recorded_sha256.lower()},
        "files": {TASKS_FILE: {"sha256": sha256_file(tp), "rows": len(tasks)},
                  TRUTH_FILE: {"sha256": sha256_file(out / TRUTH_FILE), "rows": len(truth)},
                  SUPPLY_FILE: {"sha256": sha256_file(out / SUPPLY_FILE)}},
        "code_commit": code_commit, "seconds": round(time.time() - t0, 1), **desc,
        "eligible_non_sports": supply["non_sports"],
    }
    _write_x(out / MANIFEST_FILE, json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def dry_run(db: str, split: Split, out_json: Optional[str] = None, params: BuildParams = FROZEN,
            expected_sha256: Optional[str] = PM_DB_SHA256) -> dict:
    """The builder end to end on a window that is already open (the train window of pm.db). Writes no task file;
    refuses the G3 split and any window ending on or after ``TASK_DATE_LIMIT`` (so no December data, ever)."""
    if split.name == "g3" or split.end_ts >= to_ts(TASK_DATE_LIMIT):
        raise BuildRefused(f"dry run refused for {split.name} {split.start}..{split.end}: only windows before "
                           f"{TASK_DATE_LIMIT} may be dry-run")
    before = sha256_file(db)
    if expected_sha256 and before.lower() != expected_sha256.lower():
        raise BuildRefused(f"{db}: SHA-256 {before} != expected {expected_sha256}")
    t0 = time.time()
    world = _load_world(db)
    plan, tasks, _truth, supply, by_id = compute_plan(world, split, params)
    world.store.conn.close()
    after = sha256_file(db)
    res = {"label": "DRY RUN (not a G3 build): event-balanced builder on an open window; nothing scored",
           "window": {"name": split.name, "from": split.start, "until": split.end},
           "db_sha256": {"before": before, "after": after}, "seconds": round(time.time() - t0, 1),
           **describe_plan(plan, tasks, by_id, params.q_max), "supply": supply}
    if after != before:
        raise BuildRefused("the database changed during the dry run")
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
    return res
