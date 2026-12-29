"""Prompt 33 STEP 2: can heuristic v1.1 and v1.2 be tested on Kalshi masked tasks with FULL contexts? (no truth)

    python -I scripts/v12_transfer/feasibility.py [--events-cache runs/v12_transfer/events.pkl]

What it does, in one pass over the as-of days of the window 2026-09-01 .. 2026-11-23, newest day first:

1. rebuilds the TUNE pool of ``kalshi-train`` (Prompt 21) up to the volume filter, WITHOUT the truth-existence filter
   (so no price after an as-of is looked at, not even a timestamp), and counts events / markets / market-days per
   stratum with the cohort eligibility rules (stated deadline, history, not closed, fresh price in the band, >= 5,000
   contracts by the as-of);
2. counts the G3-style draw (event-balanced round-robin, equal strata) that pool could fill;
3. runs ``HeuristicPolicy()`` (v1.1) and ``HeuristicPolicy("v1.2")`` on the FULL context (``build_context(k = 20)``,
   structural keys NOT removed) of the 604 TUNE tasks and records only the spec family and whether the spec failed
   to execute (the scorer would then fall back to the nearest market). The predictions are not compared with
   anything: no truth exists in the file (``truth: null``).

**Blindness.** After each day's step the price series of every market are cut to ``ts <= that day`` in the in-memory
copy (never the database), going from the last day backwards, so no price after the as-of of the step is even in
memory while its tasks are processed. (A market whose first price lies after the day keeps that one row; the cache
returns nothing for it before its first timestamp.) The truth step of the cohort builder is NOT run. Read-only on
``kalshi.db``; ``pm.db`` is not opened. No model, no network, no GPU.

D-54: the world is ``exclusions.training_world`` (listed markets removed before the TF-IDF index is fitted), and every
task, candidate and pool market passes ``exclusions.check_*``. The exclusion file is used only as the filter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "scripts" / "kalshi_confirm"), str(ROOT / "src")]

import numpy as np  # noqa: E402

import build_cohort as bc  # noqa: E402
import transfer_lib as tl  # noqa: E402

import implied  # noqa: E402
from implied.confirm.contexts import is_crypto  # noqa: E402
from implied.data.kalshi_world import load_kalshi_events, load_kalshi_world  # noqa: E402
from implied.data.models import from_ts, to_ts  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402
from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.policies import HeuristicPolicy  # noqa: E402
from implied.forecaster.tasks import ForecastTask, TaskBuilder, build_context  # noqa: E402
from implied.forecaster.world import DAY, LeakError  # noqa: E402

OUT = ROOT / "eval" / "v12_transfer"
RUNS = ROOT / "runs" / "v12_transfer"
TUNE_FILE = RUNS / "tasks_tune.json"  # `git show kalshi-train:eval/kalshi_train/tasks_tune.json`
TUNE_SHA256 = "BC83676FF3B935313D0829BCA4BF88358B0962436BA968B6DB8DAC15561883DC"
SUMMARY_FILE = RUNS / "build_summary_ktrain.json"  # `git show kalshi-train:eval/kalshi_train/build_summary.json`
SEED = 20261208  # the seed of the kalshi-train build (the hide draw reproduces its stratum labels)
K = 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def cut_prices(cache, t: int) -> None:
    """Keep only prices with ts <= t in the in-memory series (see the module docstring)."""
    for mid, (ts, vs) in list(cache.series.items()):
        if ts[-1] > t:
            n = max(int(np.searchsorted(ts, t, side="right")), 1)
            cache.series[mid] = (ts[:n].copy(), vs[:n].copy())


def predict_or_fallback(ex: Executor, task: ForecastTask, ctx, spec: dict) -> tuple:
    """(prediction, fell back). A failing spec falls back to the nearest context market, as the G1/G2 scorer does."""
    nearest = max(ctx.candidates, key=lambda c: c.similarity, default=None)
    try:
        return ex.predict(spec, task), False
    except LeakError:
        raise
    except Exception:  # noqa: BLE001 - as scripts/shrinkage/build_table.py
        return (nearest.price if nearest else 0.5), True


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-cache", default=str(RUNS / "events.pkl"))
    args = ap.parse_args(argv)
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    RUNS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not Path(implied.__file__).resolve().is_relative_to(ROOT):
        sys.exit(f"STOP: implied imported from {implied.__file__}, not from this worktree")
    bc.log("implied from", implied.__file__)
    if sha256_file(TUNE_FILE) != TUNE_SHA256:
        sys.exit("STOP: tasks_tune.json is not the kalshi-train file")
    tune = json.loads(TUNE_FILE.read_text(encoding="utf-8"))
    tune_tasks = tune["tasks"]
    ktrain = json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))
    bc.SEED = SEED
    bc.FIRST, bc.LAST = "2026-09-01", "2026-11-23"

    # ---------------------------------------------------------------- pool: events and the D-54 filter
    banned = exclusions.load_exclusions(exclusions.EXCLUSION_FILE)
    if os.path.exists(args.events_cache):
        with open(args.events_cache, "rb") as f:
            kalshi, universe = pickle.load(f)
        bc.log("events from cache")
    else:
        kalshi, universe = load_kalshi_events(bc.KALSHI_DB)
        with open(args.events_cache, "wb") as f:
            pickle.dump((kalshi, universe), f)
    capped = [e for e in kalshi if not e.recurring or e.cap_pick]
    allowed = [e for e in capped if not banned.has_event(e.ticker)]
    events = [e for e in allowed if e.open_time >= to_ts(bc.FRESH_FROM)]
    bc.log(f"events: core {len(kalshi)}, capped {len(capped)}, allowed {len(allowed)}, fresh {len(events)}")

    full = load_kalshi_world(bc.KALSHI_DB, window=(bc.FIRST, bc.LAST))
    world = exclusions.training_world(full)
    del full
    bc.log("world", world.load_report, "markets after the D-54 filter:", len(world.markets))
    priced = {e.ticker: sorted(world.index.by_series.get(e.ticker, [])) for e in events}
    priced = {k: v for k, v in priced.items() if v}
    markets = [m for e in sorted(priced) for m in priced[e] if not banned.has_id(m)]
    exclusions.check_markets([world.markets[m] for m in markets], "v12_transfer pool")
    bounds = {m: world.task_bounds(world.markets[m], bc.HORIZON, bc.MARGIN, bc.MIN_HISTORY) for m in markets}
    stated = [m for m in markets if bounds[m] is not None]
    bc.log(f"markets with candles {len(markets)}, with a stated deadline {len(stated)}")

    # ---------------------------------------------------------------- one pass over the days, newest first
    days = list(range(to_ts(bc.FIRST), to_ts(bc.LAST) + 1, DAY))
    by_day: dict = defaultdict(list)
    for d in tune_tasks:
        by_day[d["as_of"]].append(d)
    builder = TaskBuilder(world, seed=SEED)
    ex = Executor(world)
    pol11, pol12 = HeuristicPolicy(), HeuristicPolicy("v1.2")
    n_stage = Counter()
    stage_events = {"deadline": set(), "asof": set(), "volume": set()}
    stage_markets = {"deadline": set(stated), "asof": set(), "volume": set()}
    stage_days = Counter()
    pool_rows = []  # (event, market, day, pre-hiding stratum, final stratum)
    parse_rows = []
    preds = []
    for e in {world.markets[m].series for m in stated}:
        stage_events["deadline"].add(e)
    t0 = time.time()
    for n, t in enumerate(sorted(days, reverse=True)):
        cut_prices(world.cache, t)
        for mid in stated:
            lo, hi = bounds[mid]
            if not lo <= t <= hi or not world.task_open(mid, t):
                continue
            price = world.cache.at(mid, t)
            if price is None or not bc.BAND[0] <= price <= bc.BAND[1]:
                continue
            ev = world.markets[mid].series
            stage_days["asof"] += 1
            stage_events["asof"].add(ev)
            stage_markets["asof"].add(mid)
            if world.cumulative_volume(mid, t) < bc.MIN_CUM_VOLUME:
                continue
            stage_days["volume"] += 1
            stage_events["volume"].add(ev)
            stage_markets["volume"].add(mid)
            pre, sibs, _meta = builder._classify(mid, t)
            final = pre
            task_id = f"masked:{mid}:{from_ts(t)[:10]}:h{bc.HORIZON}"
            if sibs and bc.seeded("hide", task_id).random() < bc.HIDE_FRAC:
                final = "hidden-event"
            pool_rows.append((ev, mid, t, pre, final, bool(is_crypto(world.markets[mid].title, ev))))
        for d in by_day.get(t, []):
            task = ForecastTask(**d)
            if task.truth is not None:
                sys.exit(f"STOP: {task.task_id} carries a truth")
            ctx = build_context(world, task, k=K)
            exclusions.check_context(world, ctx, "v12_transfer full context")
            s11 = pol11.propose(ctx, 1)[0].spec
            s12 = pol12.propose(ctx, 1)[0].spec
            p11, fb11 = predict_or_fallback(ex, task, ctx, s11)
            p12, fb12 = predict_or_fallback(ex, task, ctx, s12)
            parse_rows.append({
                "task_id": task.task_id, "event": task.meta["event"], "stratum": task.stratum,
                "crypto": bool(is_crypto(world.markets[task.target_id].title, task.meta["event"])),
                "structure_class": task.meta["structure_class"], "v11_family": tl.spec_family(s11),
                "v12_family": tl.spec_family(s12), "v11_fallback": fb11, "v12_fallback": fb12,
                "v12_is_frozen_wrapper": tl.is_v12_wrapper(s12, task.stratum), "n_candidates": len(ctx.candidates),
                "n_same_event": sum(c.same_event for c in ctx.candidates),
                "same_event_price_sum": round(sum(c.price for c in ctx.candidates if c.same_event), 4)})
            preds.append((p11, p12))
        if n % 10 == 0:
            bc.log(f"day {from_ts(t)[:10]} ({n + 1}/{len(days)}): volume-stage market-days {stage_days['volume']:,}, "
                   f"tasks parsed {len(parse_rows)}/{len(tune_tasks)}, {time.time() - t0:.0f}s")
    if len(parse_rows) != len(tune_tasks):
        sys.exit(f"STOP: parsed {len(parse_rows)} of {len(tune_tasks)} tasks")

    # ---------------------------------------------------------------- reconcile with the published TUNE funnel
    published = {r["filter"]: r for r in ktrain["funnel"]["tune"]}
    want = published[">= 5,000 contracts by the as-of"]
    got = {"events": len(stage_events["volume"]), "markets": len(stage_markets["volume"]),
           "market_days": stage_days["volume"]}
    match = {"events": want["events"], "markets": want["markets"], "market_days": want["market_days"]}
    bc.log("volume stage: mine", got, "published", match)

    # ---------------------------------------------------------------- aggregates
    tune_events = {d["meta"]["event"] for d in tune_tasks}
    dropped_train = set(ktrain["events_eligible_in_both_dropped_from_tune"])
    pool_events = {r[0] for r in pool_rows}
    rest = pool_events - tune_events
    supply: dict = {s: Counter() for s in tl.STRATA}
    supply_pre: dict = {s: Counter() for s in tl.STRATA}
    for ev, _mid, _t, pre, final, _c in pool_rows:
        supply[final][ev] += 1
        supply_pre[pre][ev] += 1
    crypto_pool = {"market_days": sum(r[5] for r in pool_rows), "events": len({r[0] for r in pool_rows if r[5]}),
                   "tune_tasks": sum(r["crypto"] for r in parse_rows),
                   "tune_events": len({r["event"] for r in parse_rows if r["crypto"]})}
    pool_by_stratum = {s: {"market_days": sum(supply[s].values()), "events": len(supply[s])} for s in tl.STRATA}
    pool_by_stratum_pre = {s: {"market_days": sum(supply_pre[s].values()), "events": len(supply_pre[s])}
                           for s in tl.STRATA}
    alloc_all = tl.allocation(supply, SEED)
    supply_disjoint = {s: Counter({e: n for e, n in supply[s].items() if e in dropped_train}) for s in tl.STRATA}
    alloc_disjoint = tl.allocation(supply_disjoint, SEED)
    tune_sizes = tl.sizes_of_tasks(tune_tasks)
    dispersions = {"train_oof": (0.332, 0.071), "val": (0.356, 0.281), "dev": (0.417, 0.153)}
    scen = {"TUNE as drawn (<= 4 per event)": tune_sizes,
            "G3-style draw on the whole TUNE-window pool": alloc_all["event_sizes"],
            "TUNE-disjoint pool (the 38 events TRAIN took)": alloc_disjoint["event_sizes"]}
    scen = {k: v for k, v in scen.items() if v}
    power = tl.power_rows(scen, dispersions)
    power_sd15 = tl.power_rows(scen, {k: (sd * 1.5, r) for k, (sd, r) in dispersions.items()})
    tally = tl.tally(parse_rows)
    wrapper_ok = sum(r["v12_is_frozen_wrapper"] for r in parse_rows)
    wrapper_applicable = sum(r["v12_family"] != "none" and not r["v12_fallback"] for r in parse_rows)
    p = np.array(preds)
    summary = {
        "label": "FEASIBILITY ONLY: no truth, no outcome, no t+7 price was read; nothing is scored",
        "window": [bc.FIRST, bc.LAST], "seed": SEED,
        "pool_stages": {"events": {k: len(v) for k, v in stage_events.items()},
                        "markets": {k: len(v) for k, v in stage_markets.items()},
                        "market_days_asof": stage_days["asof"], "market_days_volume": stage_days["volume"]},
        "pool_vs_published_tune_volume_stage": {"mine": got, "published": match, "equal": got == match},
        "crypto": crypto_pool, "pool_by_final_stratum": pool_by_stratum, "pool_by_prehiding_stratum": pool_by_stratum_pre,
        "events": {"pool_volume_stage": len(pool_events), "tune": len(tune_events),
                   "tune_tasks": len(tune_tasks),
                   "pool_not_in_tune": len(rest), "of_which_dropped_for_train": len(rest & dropped_train),
                   "of_which_no_truth_timestamp_or_other": len(rest - dropped_train),
                   "tune_events_not_in_pool": len(tune_events - pool_events)},
        "tune_tasks_by_stratum": dict(Counter(d["stratum"] for d in tune_tasks)),
        "tune_events_by_stratum": {s: len({d["meta"]["event"] for d in tune_tasks if d["stratum"] == s})
                                   for s in tl.STRATA},
        "g3_style_allocation_whole_pool": {k: alloc_all[k] for k in ("q", "N", "E", "stratum_supply")},
        "g3_style_allocation_tune_disjoint": {k: alloc_disjoint[k] for k in ("q", "N", "E", "stratum_supply")},
        "g3_rule_h1_runs_if_N_ge_800_and_E_ge_100": {
            "tune_as_drawn": [len(tune_tasks), len(tune_events), len(tune_tasks) >= 800 and len(tune_events) >= 100],
            "whole_pool": [alloc_all["N"], alloc_all["E"], alloc_all["N"] >= 800 and alloc_all["E"] >= 100],
            "tune_disjoint": [alloc_disjoint["N"], alloc_disjoint["E"],
                              alloc_disjoint["N"] >= 800 and alloc_disjoint["E"] >= 100]},
        "power_polymarket_dispersions": power, "power_sd_x1_5": power_sd15,
        "min_n_for_1p13_mde_below_0p07": {name: {str(e): tl.min_n_events(sd, rho, e) for e in (200, 150, 100, 60, 38)}
                                          for name, (sd, rho) in dispersions.items()},
        "parse": tally, "v12_frozen_wrapper": {"ok": wrapper_ok, "of_tasks_with_a_spec": wrapper_applicable},
        "prediction_spread": {
            "note": "predictions only, no comparison with anything; percentiles 0,10,..,100",
            "v11": [round(float(x), 4) for x in np.percentile(p[:, 0], range(0, 101, 10))],
            "v12": [round(float(x), 4) for x in np.percentile(p[:, 1], range(0, 101, 10))],
            "mean_abs_v11_minus_v12": round(float(np.abs(p[:, 0] - p[:, 1]).mean()), 4)},
        "world_report": world.load_report, "seconds": round(time.time() - t0)}
    text = json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    (OUT / "feasibility.json").write_text(text, encoding="utf-8", newline="\n")
    with open(RUNS / "parse_rows.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in parse_rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    with open(RUNS / "pool_rows.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in pool_rows:
            f.write(json.dumps(r) + "\n")
    bc.log("wrote", OUT / "feasibility.json")
    print(json.dumps({k: summary[k] for k in ("pool_stages", "pool_vs_published_tune_volume_stage", "events",
                                              "crypto", "pool_by_final_stratum", "g3_style_allocation_whole_pool",
                                              "g3_style_allocation_tune_disjoint", "parse", "v12_frozen_wrapper",
                                              "prediction_spread")}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
