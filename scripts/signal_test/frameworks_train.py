"""Score the frozen code frameworks against B and v1.2 on TRAIN. Measurement only: no fitting, no model calls.

Definitions were fixed before scoring in ``eval/signal_test/frameworks_train/PLAN.md``. Run from the worktree
with its ``src`` and root first on ``sys.path``::

    python -m scripts.signal_test.frameworks_train
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import types
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from implied.context.v4 import deadline_for, relation_type
from implied.data.models import to_ts
from implied.data.store import MarketStore
from implied.forecaster.executor import Executor
from implied.forecaster.gates import cluster_bootstrap
from implied.forecaster.policies import HeuristicPolicy
from implied.forecaster.shrinkage import STRATA, anchor_value
from implied.forecaster.tasks import build_context
from implied.forecaster.world import DAY, LeakError, PriceCache
from implied.frameworks import FRAMEWORK_RELATIONS
from implied.priors.conditional_base_rate import kl_vec

from .baselines import K, LABEL_DIR, OUT, ROOT, check_db, filter_context, heuristic, read_labels, sha256
from .baselines import ANSWER_KEY, load_train, nearest, open_world, rules
from .framework_oracle import DB, build_task, load_contracts, load_memberships, read_truth_for_scoring
from .rescore_priors import load_frozen_rows, md_table, read_csv, write_csv

LABEL = "TRAIN, descriptive (frameworks were designed after looking at train/dev traces)"
N_BOOT, SEED = 10_000, 404
FAMILIES = tuple(FRAMEWORK_RELATIONS)  # code order, also the pooled precedence
POOLED = "POOLED"
SETS = ("signal", "full")
CUTS = ("all", "no_listed", "no_crypto", "no_listed_no_crypto", "crypto")
GROUPS = ("overall", *STRATA)
KALSHI_COMMIT = "c15914616475a76178eb59b97dee129b7ebd3be1"  # origin/kalshi-confirm
G3_COMMIT = "661bc42375087b6036525981aea5a7a03ad797e6"  # origin/g3-prereg
CUTOFF_TS = to_ts("2026-12-01")
RESULTS = OUT / "frameworks_train"
DOC = ROOT / "docs" / "build" / "FRAMEWORKS_TRAIN.md"
TABLES = ("per_task", "coverage", "scores", "composite", "composite_events", "calibration", "filtered_candidates")


def show(commit: str, path: str) -> str:
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT).decode("utf-8")


def load_listed_rules(folder: Path):
    """The D-54/D-57 list and its matching code, both as committed on kalshi-confirm. Read for evaluation only."""
    module = types.ModuleType("kalshi_exclusions")
    module.__file__ = str(folder / "a" / "b" / "c" / "exclusions.py")
    sys.modules[module.__name__] = module  # dataclasses look the module up by name
    exec(compile(show(KALSHI_COMMIT, "src/implied/forecaster/exclusions.py"), module.__file__, "exec"), module.__dict__)
    listing = folder / "excluded_from_training.json"
    listing.write_text(show(KALSHI_COMMIT, "eval/signal_confirm/excluded_from_training.json"), encoding="utf-8")
    return module.load_exclusions(listing), sha256(listing)


def is_listed(x, world, task) -> bool:
    """The per-task test of ``exclusions.check_tasks``: targets, hidden markets, ladder siblings and events."""
    ids = [task.target_id, *task.hidden, *task.meta.get("ladder_siblings", ())]
    return (any(x.has_id(i) for i in ids) or x.has_event(task.meta.get("event"))
            or any(x.has_market(world.markets[i]) for i in ids if i in world.markets))


def tag_lists(text: str) -> dict:
    """CRYPTO and CULTURE exactly as written in section 6.1 of the G3 pre-registration."""
    found = {}
    for name in ("CRYPTO", "CULTURE"):
        block = re.search(rf"^{name}\s+=\s+(\{{.*?\}})", text, re.M | re.S)
        found[name] = frozenset(ast.literal_eval(block[1]))
    return found


def has_tag(market, listing: frozenset) -> bool:
    tags = {str(t).lower() for t in (market.raw or {}).get("tags", [])} | {(market.category or "").lower()}
    return bool(tags & listing)


def pool(values: dict, order=FAMILIES) -> tuple[np.ndarray, np.ndarray]:
    """First covering family in ``order``. No outcome is read."""
    first = np.full(len(values[order[0]]), np.nan)
    name = np.full(len(first), "", dtype=object)
    for family in order:
        take = np.isfinite(values[family]) & ~np.isfinite(first)
        first[take] = values[family][take]
        name[take] = family
    return first, name


def composite(framework: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(framework), framework, fallback)


def boot(values, events, mask) -> dict:
    return cluster_bootstrap(values[mask], events[mask], n_boot=N_BOOT, seed=SEED)


def spread(prefix: str, interval: dict) -> dict:
    return {f"{prefix}{key}": "" if interval[key] is None else interval[key] for key in ("mean", "lo", "hi")}


def cut_masks(listed: np.ndarray, crypto: np.ndarray) -> dict:
    return {"all": np.ones(len(listed), bool), "no_listed": ~listed, "no_crypto": ~crypto,
            "no_listed_no_crypto": ~listed & ~crypto, "crypto": crypto}


def calibration_bins(p: np.ndarray, truth: np.ndarray, events: np.ndarray, mask: np.ndarray):
    index = np.minimum((np.nan_to_num(p) * 10).astype(int), 9)
    for bin_no in range(10):
        use = mask & np.isfinite(p) & (index == bin_no)
        yield {"bin": bin_no, "lo": bin_no / 10, "hi": (bin_no + 1) / 10, "tasks": int(use.sum()),
               "events": len(set(events[use])), "mean_forecast": float(p[use].mean()) if use.any() else "",
               "mean_truth": float(truth[use].mean()) if use.any() else ""}


def removed_candidates(task, full, kept, world, contracts, haiku, terra):
    """Relations of the candidates the frozen clue filter dropped. Counts only; nothing is scored."""
    target = contracts[task.target_id]
    deadline = deadline_for(target, task.as_of)
    keep = {c.market_id for c in kept.candidates}
    for candidate in full.candidates:
        if candidate.market_id in keep:
            continue
        contract = contracts[candidate.market_id]
        relation = relation_type(target, deadline, contract, deadline_for(contract, task.as_of))
        key = (task.target_id, candidate.market_id)
        answer = (rules.label(world, *key, task.as_of)[0] in ANSWER_KEY
                  or any(source[key].kind in ANSWER_KEY for source in (haiku, terra) if key in source))
        yield relation, "answer_key" if answer else "not_a_clue"


def scored_heuristic(executor, policy, task, ctx):
    """``baselines.heuristic``, plus the gate scorers' rule: any other failure of the spec except a leak also falls
    back to the nearest candidate (``scripts/shrinkage/build_table.py``). Returns the fallback reason."""
    try:
        p, fell_back = heuristic(executor, policy, task, ctx)
        return p, "ExecError" if fell_back else ""
    except LeakError:
        raise
    except Exception as error:  # noqa: BLE001
        candidate = nearest(ctx)
        return (candidate.price if candidate else 0.5), f"{type(error).__name__}: {error}"


def build_full_set(tasks, world, prices, contracts, members, haiku):
    policy, executor = HeuristicPolicy("v1.2"), Executor(world)
    rows, results, removed = [], [], []
    for task in tasks:
        full = build_context(world, task, k=K)
        clues, _, strengths = filter_context(world, task, full, haiku, {})
        v, v_fallback = scored_heuristic(executor, policy, task, clues)
        v_full, full_fallback = scored_heuristic(executor, policy, task, full)
        date = str(full.as_of)
        if to_ts(date) != task.as_of or task.horizon_days != 7 or task.mode != "masked":
            raise ValueError(f"{task.task_id}: not a midnight 7-day masked task")
        row = {"task_id": task.task_id, "target_id": task.target_id, "as_of": date,
               "event": task.meta.get("event") or task.target_id, "stratum": task.stratum,
               "n_clues": len(strengths), "B": anchor_value(policy.shrink, full), "V": v, "V_full": v_full,
               "V_fallback": v_fallback, "V_full_fallback": full_fallback, "truth": task.truth}
        rows.append(row)
        results.append(build_task(row, list(strengths.items()), prices, contracts, members))
        removed.extend((task.task_id, row["event"], relation, why) for relation, why in
                       removed_candidates(task, full, clues, world, contracts, haiku, {}))
    return rows, results, removed


def replicate_signal(frozen_rows, memberships, tasks, world, haiku, terra):
    """The same code with both label files must reproduce the frozen signal membership, B, V and V_full."""
    policy, executor = HeuristicPolicy("v1.2"), Executor(world)
    originals = {r["task_id"]: r for r in read_csv(OUT / "per_task.csv")}
    by_id = {t.task_id: t for t in tasks}
    for row in frozen_rows:
        task = by_id[row["task_id"]]
        full = build_context(world, task, k=K)
        clues, _, strengths = filter_context(world, task, full, haiku, terra)
        old = originals[task.task_id]
        values = (anchor_value(policy.shrink, full), heuristic(executor, policy, task, clues)[0],
                  heuristic(executor, policy, task, full)[0])
        recorded = [float(old[key]) for key in ("p_base", "p_v12_clues", "p_v12_full")]
        if [mid for mid, _ in memberships[task.task_id]] != list(strengths) or not np.allclose(
                values, recorded, rtol=0, atol=1e-12):
            raise ValueError(f"{task.task_id}: the frozen signal inputs do not replicate")
    return {task_id: float(old["p_v12_full"]) for task_id, old in originals.items()}


def assemble(rows, results, listed, crypto) -> dict:
    data = {key: np.array([r[key] for r in rows], dtype=float) for key in ("B", "V", "V_full", "truth")}
    data.update({key: np.array([r[key] for r in rows], dtype=object)
                 for key in ("task_id", "target_id", "as_of", "event", "stratum")})
    data["families"] = {name: np.array([g[name].probability for _, g in results], dtype=float) for name in FAMILIES}
    data["pooled"], data["family"] = pool(data["families"])
    data["listed"], data["crypto"] = listed, crypto
    data["relations"] = [frozenset(c.relation for c in context.clues) for context, _ in results]
    data["n_cover"] = np.sum([np.isfinite(p) for p in data["families"].values()], axis=0)
    return data


def selections(data):
    stratum = data["stratum"]
    for cut, cut_mask in cut_masks(data["listed"], data["crypto"]).items():
        for group in GROUPS:
            yield cut, group, cut_mask if group == "overall" else cut_mask & (stratum == group)


def coverage_rows(name, data):
    events = data["event"]
    for cut, group, mask in selections(data):
        total, total_events = int(mask.sum()), len(set(events[mask]))
        covers = {**{f: np.isfinite(p) for f, p in data["families"].items()},
                  POOLED: np.isfinite(data["pooled"]), "TWO_OR_MORE": data["n_cover"] > 1,
                  **{f"has_clue_{relation}": np.array([relation in r for r in data["relations"]])
                     for relation in dict.fromkeys(FRAMEWORK_RELATIONS.values())}}
        for family, have in covers.items():
            use = mask & have
            yield {"label": LABEL, "set": name, "cut": cut, "group": group, "framework": family,
                   "tasks": int(use.sum()), "group_tasks": total, "task_share": use.sum() / total if total else "",
                   "events": len(set(events[use])), "group_events": total_events,
                   "event_share": len(set(events[use])) / total_events if total_events else ""}


def direction(p, b, truth, mask):
    moved = mask & (np.abs(p - b) >= 0.02 - 1e-12)
    right = moved & (np.sign(p - b) == np.sign(truth - b)) & (truth != b)
    return int(moved.sum()), int(right.sum()), right.sum() / moved.sum() if moved.any() else ""


def score_rows(name, data):
    events, truth, b = data["event"], data["truth"], data["B"]
    arms = {**data["families"], POOLED: data["pooled"]}
    refs = {ref: kl_vec(truth, data[ref]) for ref in ("B", "V", "V_full")}
    for cut, group, mask in selections(data):
        for family, p in arms.items():
            use = mask & np.isfinite(p)
            loss = kl_vec(truth, p)
            row = {"label": LABEL, "set": name, "cut": cut, "group": group, "framework": family,
                   "tasks": int(use.sum()), "events": len(set(events[use])), **spread("kl_", boot(loss, events, use))}
            for ref, ref_loss in refs.items():
                row[f"kl_{ref}"] = float(ref_loss[use].mean()) if use.any() else ""
                row.update(spread(f"gain_vs_{ref}_", boot(ref_loss - loss, events, use)))
            gain = refs["V_full"] - loss
            loo = [float(gain[use & (events != e)].mean()) for e in set(events[use]) if (use & (events != e)).any()]
            row["gain_vs_V_full_leave_one_event_out_min"] = min(loo) if loo else ""
            for who, forecast in (("framework", p), ("V", data["V"])):
                moved, right, rate = direction(forecast, b, truth, use)
                row.update({f"{who}_moved": moved, f"{who}_right": right, f"{who}_direction": rate})
            yield row


def composite_rows(name, data):
    events, truth = data["event"], data["truth"]
    orders = {"code": data["pooled"], "reversed": pool(data["families"], FAMILIES[::-1])[0]}
    for cut, group, mask in selections(data):
        for ref in ("V", "V_full"):
            for order, framework in orders.items():
                p = composite(framework, data[ref])
                gain = kl_vec(truth, data[ref]) - kl_vec(truth, p)
                covered = mask & np.isfinite(framework)
                per_event = [float(gain[covered & (events == e)].sum()) for e in sorted(set(events[covered]))]
                loo = [(gain[mask].sum() - gain[mask & (events == e)].sum()) / (mask & (events != e)).sum()
                       for e in sorted(set(events[covered])) if (mask & (events != e)).any()]
                yield {"label": LABEL, "set": name, "cut": cut, "group": group, "comparator": ref, "order": order,
                       "tasks": int(mask.sum()), "events": len(set(events[mask])),
                       "covered_tasks": int(covered.sum()), "covered_events": len(per_event),
                       "covered_events_gaining": sum(x > 0 for x in per_event),
                       "covered_events_losing": sum(x < 0 for x in per_event),
                       "kl_composite": float(kl_vec(truth, p)[mask].mean()) if mask.any() else "",
                       "kl_comparator": float(kl_vec(truth, data[ref])[mask].mean()) if mask.any() else "",
                       **spread("gain_", boot(gain, events, mask)),
                       "leave_one_event_out_min": min(loo) if loo else "",
                       "leave_one_event_out_max": max(loo) if loo else ""}


def event_rows(name, data):
    """Where the composite's gain or loss over V comes from, one row per covered event."""
    events, truth = data["event"], data["truth"]
    gain = kl_vec(truth, data["V"]) - kl_vec(truth, composite(data["pooled"], data["V"]))
    covered = np.isfinite(data["pooled"])
    for event in sorted(set(events[covered])):
        use = covered & (events == event)
        yield {"label": LABEL, "set": name, "event": event, "covered_tasks": int(use.sum()),
               "families": "|".join(sorted(set(data["family"][use]))),
               "strata": "|".join(sorted(set(data["stratum"][use]))),
               "listed_tasks": int(data["listed"][use].sum()), "crypto_tasks": int(data["crypto"][use].sum()),
               "gain_vs_V_sum": float(gain[use].sum()), "gain_vs_V_mean": float(gain[use].mean()),
               "share_of_all_task_gain": float(gain[use].sum() / len(gain))}


def calibration_rows(name, data):
    for cut, mask in cut_masks(data["listed"], data["crypto"]).items():
        arms = {**data["families"], POOLED: data["pooled"],
                **{f"{ref} on pooled-covered": np.where(np.isfinite(data["pooled"]), data[ref], np.nan)
                   for ref in ("B", "V")}}
        for arm, p in arms.items():
            for row in calibration_bins(p, data["truth"], data["event"], mask):
                yield {"label": LABEL, "set": name, "cut": cut, "arm": arm, **row}


def filtered_rows(name, removed):
    tasks, events, pairs = defaultdict(set), defaultdict(set), Counter()
    for task_id, event, relation, why in removed:
        tasks[relation, why].add(task_id)
        events[relation, why].add(event)
        pairs[relation, why] += 1
    for relation, why in sorted(pairs):
        yield {"label": LABEL, "set": name, "relation": relation, "dropped_because": why,
               "pairs": pairs[relation, why], "tasks": len(tasks[relation, why]), "events": len(events[relation, why])}


def task_rows(name, data):
    for i, task_id in enumerate(data["task_id"]):
        yield {"label": LABEL, "set": name, "task_id": task_id,
               **{key: data[key][i] for key in ("target_id", "as_of", "event", "stratum")},
               "listed": int(data["listed"][i]), "crypto": int(data["crypto"][i]),
               **{f"p_{ref}": data[ref][i] for ref in ("B", "V", "V_full")},
               **{f"p_{f}": p[i] if np.isfinite(p[i]) else "" for f, p in data["families"].items()},
               "p_POOLED": data["pooled"][i] if np.isfinite(data["pooled"][i]) else "",
               "pooled_family": data["family"][i], "truth_t7": data["truth"][i]}


def _ci(row, prefix):
    if row[f"{prefix}mean"] == "":
        return "—"
    return f"{row[f'{prefix}mean']:+.4f} [{row[f'{prefix}lo']:+.4f}, {row[f'{prefix}hi']:+.4f}]"


def _num(value, spec=".4f"):
    return "—" if value == "" else format(value, spec)


def _table(headers, rows):
    return md_table((*headers, "Label"), ((*row, LABEL) for row in rows))


def reading(tables) -> str:
    """The plain-language summary. Every number is read from the tables."""
    comp = {(r["set"], r["cut"], r["group"], r["comparator"]): r for r in tables["composite"] if r["order"] == "code"}
    score = {(r["set"], r["cut"], r["group"], r["framework"]): r for r in tables["scores"]}
    cal = {(r["set"], r["cut"], r["arm"], r["bin"]): r for r in tables["calibration"]}
    dropped = {(r["set"], r["relation"], r["dropped_because"]): r for r in tables["filtered_candidates"]}

    def gain(name, cut="all", ref="V", group="overall"):
        r = comp[name, cut, group, ref]
        return f"{_ci(r, 'gain_')} on {r['covered_events']} of {r['events']} events"

    pooled, on, combined = (score["full", "all", "overall", f] for f in (POOLED, "F-DEADLINE-ON", "F-COMBINED"))
    everything = comp["full", "all", "overall", "V"]
    whole = comp["full", "all", "overall", "V_full"]
    slices = [r for r in tables["composite"] if r["order"] == "code" and r["comparator"] == "V_full"]
    above = [r for r in slices if r["gain_lo"] != "" and r["gain_lo"] > 1e-12]
    named = "; ".join(f"{r['set']} / {r['cut']} / {r['group']} {_ci(r, 'gain_')} on {r['covered_events']} events"
                      for r in above) or "none"
    low, high = (cal["full", "all", POOLED, i] for i in (0, 9))
    rungs, siblings = (dropped["full", relation, "answer_key"] for relation in ("SAME_DEADLINE_OTHER_LEVEL", "SIBLING"))
    bullets = (
        f"**Against V (v1.2 on the clue-only context, the signal tests' comparator).** Signal set: the composite does "
        f"not have a lower bound above zero, {gain('signal')}. Full set: it does, {gain('full')} "
        f"({everything['covered_events_gaining']} events up, {everything['covered_events_losing']} down; "
        f"{everything['covered_tasks']} of {everything['tasks']:,} tasks). Without listed tasks {gain('full', 'no_listed')}. "
        f"Without crypto the interval includes zero: {gain('full', 'no_crypto')}.",
        f"**Against v1.2 on the full context (V_full, as the gates run it).** The composite does not beat it in any "
        f"overall cut. Full set {gain('full', ref='V_full')}; signal set {gain('signal', ref='V_full')}.",
        f"**Why the two differ.** The clue filter removes answer-key pairs, which take out nearly all same-deadline "
        f"level rungs and every sibling outcome. "
        f"v1.2 loses them too: mean KL on the full set is {everything['kl_comparator']:.4f} for V and "
        f"{whole['kl_comparator']:.4f} for V_full. On the covered tasks it is {pooled['kl_mean']:.4f} for the "
        f"frameworks, {pooled['kl_V']:.4f} for V and {pooled['kl_V_full']:.4f} for V_full. The win over V is a win "
        f"over a v1.2 working without those inputs. V_full sees pairs the signal tests treat as answer key, so that "
        f"comparison does not hold information equal either.",
        f"**Against B on covered tasks.** Full set, pooled: {_ci(pooled, 'gain_vs_B_')} on {pooled['tasks']} tasks "
        f"and {pooled['events']} events. The lower bound is not above zero.",
        f"**Coverage is small.** {pooled['tasks']} of 6,000 full-set tasks and {pooled['events']} of 314 events. "
        f"{combined['tasks']} of those tasks come from the experimental F-COMBINED. F-LADDER and F-PARTITION cover "
        f"nothing: the filter had removed {rungs['pairs']:,} same-deadline other-level pairs and "
        f"{siblings['pairs']:,} sibling pairs as answer key.",
        f"**Families.** F-DEADLINE-ON leads V_full by {_ci(on, 'gain_vs_V_full_')} on {on['tasks']} tasks and "
        f"{on['events']} events; dropping one event can lower the mean to "
        f"{on['gain_vs_V_full_leave_one_event_out_min']:+.4f}. It is one interval among many, read after the fact. "
        f"F-COMBINED against V_full: {_ci(combined, 'gain_vs_V_full_')} on {combined['events']} events.",
        f"**Slices.** Of {len(slices)} composite-against-V_full slices (set, cut, stratum), {len(above)} have a lower "
        f"bound above zero: {named}. No correction for multiplicity was made.",
        f"**Calibration, full set, pooled.** In the 0.0–0.1 bin the mean forecast is {low['mean_forecast']:.3f} "
        f"against a mean t+7 price of {low['mean_truth']:.3f} ({low['tasks']} tasks); in the 0.9–1.0 bin "
        f"{high['mean_forecast']:.3f} against {high['mean_truth']:.3f} ({high['tasks']} tasks, {high['events']} events).",
    )
    status = (
        f"- 2026-12-06 — Code frameworks measured on TRAIN (descriptive, post-hoc): composite vs v1.2 on clue-only "
        f"context {gain('full')} (6,000 tasks); signal 1,237: {gain('signal')}.\n"
        f"  Against v1.2 on the full context it does not win: {gain('full', ref='V_full')}; coverage "
        f"{pooled['tasks']}/6,000 tasks, LADDER and PARTITION 0 (docs/build/FRAMEWORKS_TRAIN.md)."
    )
    return ("## Reading the result\n\n" + "\n".join(f"- {b}" for b in bullets)
            + f"\n\n## Draft STATUS entry (not applied)\n\n```text\n{status}\n```")


def report(tables, meta) -> str:
    cover = {(r["set"], r["cut"], r["group"], r["framework"]): r for r in tables["coverage"]}
    arms = (*FAMILIES, POOLED, "TWO_OR_MORE")

    def cell(key):
        r = cover[key]
        return f"{r['tasks']}/{r['group_tasks']} ({_num(r['task_share'], '.1%')}); {r['events']}/{r['group_events']} ev"

    coverage = _table(("Set", "Cut", "Framework", "Overall", *STRATA), (
        (s, c, f, *(cell((s, c, g, f)) for g in GROUPS)) for s in SETS for c in CUTS for f in arms))
    relations = _table(("Set", "Cut", "Clue relation present", "Tasks", "Events"), (
        (r["set"], r["cut"], r["framework"].removeprefix("has_clue_"), f"{r['tasks']}/{r['group_tasks']}",
         f"{r['events']}/{r['group_events']}")
        for r in tables["coverage"] if r["group"] == "overall" and r["framework"].startswith("has_clue_")
        and r["cut"] in ("all", "no_listed")))
    dropped = _table(("Set", "Relation", "Dropped because", "Pairs", "Tasks", "Events"), (
        (r["set"], r["relation"], r["dropped_because"], r["pairs"], r["tasks"], r["events"])
        for r in tables["filtered_candidates"]))

    def score_table(rows):
        return _table(("Set", "Cut", "Group", "Framework", "Tasks", "Events", "Mean KL framework [95% CI]",
                       "KL B / V / V_full", "Gain vs B [95% CI]", "Gain vs V [95% CI]", "Gain vs V_full [95% CI]",
                       "Direction vs B", "V direction, same tasks"), (
            (r["set"], r["cut"], r["group"], r["framework"], r["tasks"], r["events"],
             "—" if r["kl_mean"] == "" else f"{r['kl_mean']:.4f} [{r['kl_lo']:.4f}, {r['kl_hi']:.4f}]",
             " / ".join(_num(r[f"kl_{ref}"]) for ref in ("B", "V", "V_full")),
             _ci(r, "gain_vs_B_"), _ci(r, "gain_vs_V_"), _ci(r, "gain_vs_V_full_"),
             *(f"{r[f'{w}_right']}/{r[f'{w}_moved']} ({_num(r[f'{w}_direction'], '.1%')})" for w in ("framework", "V")))
            for r in rows))

    families = score_table(r for r in tables["scores"] if r["group"] == "overall" and r["cut"] in ("all", "no_listed"))
    slices = score_table(r for r in tables["scores"] if r["group"] == "overall" and r["framework"] == POOLED
                         and r["cut"] not in ("all", "no_listed"))
    strata = score_table(r for r in tables["scores"] if r["group"] != "overall" and r["framework"] == POOLED
                         and r["tasks"])
    by_family_stratum = score_table(r for r in tables["scores"] if r["group"] != "overall" and r["framework"] != POOLED
                                    and r["cut"] in ("all", "no_listed") and r["tasks"])

    def composite_table(rows):
        return _table(("Set", "Cut", "Group", "Comparator", "Tasks", "Events", "Covered tasks", "Covered events",
                       "Covered events up / down", "KL composite / comparator", "Gain [95% CI]",
                       "Leave-one-event-out gain range"), (
            (r["set"], r["cut"], r["group"], r["comparator"], r["tasks"], r["events"], r["covered_tasks"],
             r["covered_events"], f"{r['covered_events_gaining']} / {r['covered_events_losing']}",
             f"{_num(r['kl_composite'])} / {_num(r['kl_comparator'])}", _ci(r, "gain_"),
             f"{_num(r['leave_one_event_out_min'], '+.4f')} to {_num(r['leave_one_event_out_max'], '+.4f')}")
            for r in rows))

    main_rows = [r for r in tables["composite"] if r["order"] == "code"]
    primary = composite_table(r for r in main_rows if r["comparator"] == "V")
    secondary = composite_table(r for r in main_rows if r["comparator"] == "V_full")
    reverse = {(r["set"], r["cut"], r["group"], r["comparator"]): r for r in tables["composite"]
               if r["order"] == "reversed"}
    order_shift = max((abs(r["gain_mean"] - reverse[r["set"], r["cut"], r["group"], r["comparator"]]["gain_mean"])
                       for r in main_rows if r["gain_mean"] != ""), default=0.0)
    verdicts = []
    for r in main_rows:
        if r["group"] == "overall" and r["cut"] != "crypto":
            beats = "beats" if r["gain_lo"] != "" and r["gain_lo"] > 0 else "does not beat"
            verdicts.append((r["set"], r["cut"], r["comparator"], beats, _ci(r, "gain_"),
                             f"{r['covered_events']} of {r['events']}", f"{r['covered_tasks']} of {r['tasks']}"))
    verdict = _table(("Set", "Cut", "Comparator", "Composite with lower bound > 0?", "Gain [95% CI]",
                      "Events it differs on", "Tasks it differs on"), verdicts)

    def calibration_table(arms_wanted):
        return _table(("Set", "Cut", "Arm", "Bin", "Tasks", "Events", "Mean forecast", "Mean t+7 price"), (
            (r["set"], r["cut"], r["arm"], f"{r['lo']:.1f}–{r['hi']:.1f}", r["tasks"], r["events"],
             _num(r["mean_forecast"], ".3f"), _num(r["mean_truth"], ".3f"))
            for r in tables["calibration"] if r["arm"] in arms_wanted and r["cut"] in ("all", "no_listed")
            and r["tasks"]))

    top = _table(("Set", "Event", "Families", "Covered tasks", "Listed", "Crypto", "Mean gain vs V",
                  "Contribution to all-task gain"), (
        (r["set"], r["event"], r["families"], r["covered_tasks"], r["listed_tasks"], r["crypto_tasks"],
         f"{r['gain_vs_V_mean']:+.4f}", f"{r['share_of_all_task_gain']:+.5f}")
        for s in SETS for r in sorted((r for r in tables["composite_events"] if r["set"] == s),
                                      key=lambda r: -abs(r["gain_vs_V_sum"]))[:8]))

    return f"""{LABEL}

# Code frameworks against B and v1.2 on TRAIN

## Verdict: composite against v1.2

The composite is the framework value where a family covers the task and the comparator elsewhere.

{verdict}

{reading(tables)}

## Method

Definitions were fixed before scoring in [PLAN.md](../../eval/signal_test/frameworks_train/PLAN.md). Framework and
context code is `32ff2a1`, unchanged. No fitting, no tuning, no model calls.

- **signal**: the {meta['signal_tasks']:,} frozen D-32 train tasks ({meta['signal_events']} events), frozen Haiku+Terra
  clue membership, frozen B and V. `32ff2a1` had already scored this set with 2,000 draws and seed 0.
- **full**: all {meta['full_tasks']:,} train-v1 D-32 train tasks ({meta['full_events']} events). Clue membership comes from
  the same filter with Haiku labels alone, so it differs from the signal set's, signal tasks included.
- Full-set v1.2 specs that failed fell back to the nearest candidate, as in the gate scorers: V
  {sum(meta['v_fallbacks_full'].values())} tasks, V_full {sum(meta['v_full_fallbacks_full'].values())} tasks.
- B is the per-stratum train base rate. V is heuristic v1.2 (code identical to `d20cf8a`) on the clue-only context.
  V_full is v1.2 on the unfiltered context, as the gates run it. B and v1.2's shrinkage constants were fitted on
  train, so both comparators are in sample here.
- Gains are reference KL minus arm KL on the t+7 price, in nats. Positive favors the framework.
- 95% percentile intervals resample whole events, {N_BOOT:,} draws, seed {SEED}. An interval from one event has no
  width and says nothing about other events.
- **no_listed** removes tasks on the D-54/D-57 Kalshi exclusion list: {meta['listed_signal']} signal tasks and
  {meta['listed_full']} full-set tasks. List and matching code read from `kalshi-confirm` `{KALSHI_COMMIT[:7]}` for
  evaluation only. This branch has no training guard.
- **crypto** is the G3 pre-registration section 6.1 tag test on the target market (`g3-prereg` `{G3_COMMIT[:7]}`). On the
  full set it flags {meta['crypto_full']:,} tasks.
- The prompt-dev events are part of train. They are scored inside both sets and not broken out.
- Reversing the pooled precedence moves a composite gain by at most {order_shift:.6f}.

## Coverage

{coverage}

### Clue relations that trigger each family

{relations}

### Candidates the frozen clue filter dropped

The frameworks only see clues. Pairs labelled EQUIVALENT or BOUND (by rule or model) are answer-key pairs and are
removed before they get there. Counts only: no framework was scored on dropped candidates.

{dropped}

## Scores on covered tasks, per family and pooled

{families}

### Pooled, crypto cuts

{slices}

### Pooled, by stratum

{strata}

### Per family, by stratum

{by_family_stratum}

## Composite against V (all tasks)

{primary}

## Composite against V_full (all tasks)

{secondary}

## Largest covered events

{top}

## Calibration, pooled framework value against B and V on the same tasks

{calibration_table((POOLED, "B on pooled-covered", "V on pooled-covered"))}

## Calibration per family

{calibration_table(FAMILIES)}

## Reproduction and integrity

Run `python -m scripts.signal_test.frameworks_train` from the worktree with its `src` and root first on `sys.path`.
Pass `--output-root` with a fresh directory inside the worktree to reproduce. All rows, including every cut by
stratum, are in the [CSV outputs](../../eval/signal_test/frameworks_train/).

- Replication: the frozen signal membership, B, V and V_full were rebuilt from the label files and matched on all
  {meta['signal_tasks']:,} tasks. Framework values matched `32ff2a1`'s per-task file on all of them.
- Latest price date read for scoring: {meta['last_truth']}.
- `pm.db` SHA-256 before `{meta['db_before'].upper()}`
- `pm.db` SHA-256 after `{meta['db_after'].upper()}`
- Haiku labels `{meta['haiku_sha']}`
- Terra labels `{meta['terra_sha']}`
- Exclusion list `{meta['listed_sha']}`
"""


def run(output_root: Path):
    output_root = output_root.resolve()
    if not output_root.is_relative_to(ROOT):
        raise ValueError("Write outputs inside the worktree")
    results_dir = output_root / "eval" / "signal_test" / "frameworks_train"
    doc = output_root / "docs" / "build" / DOC.name
    paths = {name: results_dir / f"{name}.csv" for name in TABLES}
    for path in (*paths.values(), doc, results_dir / "meta.json"):
        if path.exists():
            raise FileExistsError(path)

    before = check_db("before frameworks on train")
    try:
        tags = tag_lists(show(G3_COMMIT, "docs/build/G3_PREREG_DRAFT.md"))
        frozen_rows, _, frozen, recorded, _, _ = load_frozen_rows()
        memberships = load_memberships(frozen_rows)
        tasks = load_train()
        targets = {t.target_id for t in tasks}
        signal_manifest = json.loads((LABEL_DIR / "signal_targets.json").read_text(encoding="utf-8"))
        label_paths = [LABEL_DIR / "labels_haiku.jsonl", LABEL_DIR / "labels_terra.jsonl"]
        hashes = json.loads((OUT / "baselines.json").read_text(encoding="utf-8"))["input_sha256"]
        if any(sha256(p) != hashes[p.name] for p in label_paths):
            raise ValueError("A label file differs from the one the frozen baselines used")
        haiku = read_labels(label_paths[0], targets, 47_522)
        terra = read_labels(label_paths[1], set(signal_manifest["target_ids"]), 11_636)
        signal_haiku = {key: value for key, value in haiku.items() if key[0] in signal_manifest["target_ids"]}

        world = open_world()
        try:
            with closing(MarketStore(DB, readonly=True)) as store, tempfile.TemporaryDirectory() as temp:
                x, listed_sha = load_listed_rules(Path(temp))
                prices = PriceCache(store)
                contracts, _, members = load_contracts(store)
                v_full = replicate_signal(frozen_rows, memberships, tasks, world, signal_haiku, terra)
                signal_results = [build_task(r, memberships[r["task_id"]], prices, contracts, members)
                                  for r in frozen_rows]
                full_rows, full_results, removed = build_full_set(tasks, world, prices, contracts, members, haiku)
                by_id = {t.task_id: t for t in tasks}
                signal_removed = []
                for r in frozen_rows:
                    task = by_id[r["task_id"]]
                    full = build_context(world, task, k=K)
                    kept = filter_context(world, task, full, signal_haiku, terra)[0]
                    signal_removed.extend((task.task_id, r["event"], relation, why) for relation, why in
                                          removed_candidates(task, full, kept, world, contracts, signal_haiku, terra))

                # Outcomes are read only after every framework value exists.
                signal_truth = read_truth_for_scoring(prices, frozen_rows, frozen, recorded)
                last = max(t.as_of for t in tasks) + 7 * DAY
                if last >= CUTOFF_TS:
                    raise ValueError("A scoring price would be dated on or after 2026-12-01")
                for row in full_rows:
                    quote = prices.at(row["target_id"], to_ts(row["as_of"]) + 7 * DAY, max_age=2 * DAY)
                    if quote is None or abs(quote - row["truth"]) > 1e-12:
                        raise ValueError(f"{row['task_id']}: task truth disagrees with the t+7 price")

                signal_rows = [{**{k: r[k] for k in ("task_id", "target_id", "as_of", "event", "stratum")},
                                "B": frozen["B"][i], "V": frozen["V"][i], "V_full": v_full[r["task_id"]],
                                "truth": signal_truth[i]} for i, r in enumerate(frozen_rows)]
                built = {}
                for name, rows, results in (("signal", signal_rows, signal_results), ("full", full_rows, full_results)):
                    listed = np.array([is_listed(x, world, by_id[r["task_id"]]) for r in rows])
                    crypto = np.array([has_tag(world.markets[r["target_id"]], tags["CRYPTO"]) for r in rows])
                    built[name] = assemble(rows, results, listed, crypto)
                culture_full = sum(has_tag(world.markets[r["target_id"]], tags["CULTURE"]) for r in full_rows)
        finally:
            world.store.conn.close()

        old = {r["task_id"]: r for r in read_csv(OUT / "frameworks" / "per_task.csv")
               if r["sample"] == "all_deadline_sources"}
        for i, task_id in enumerate(built["signal"]["task_id"]):
            for family in FAMILIES:
                recorded_p = old[task_id][f"p_raw_{family}"]
                p = built["signal"]["families"][family][i]
                if (recorded_p == "") != (not np.isfinite(p)) or (recorded_p and abs(float(recorded_p) - p) > 1e-12):
                    raise ValueError(f"{task_id}: {family} differs from 32ff2a1")
        crypto_full = int(built["full"]["crypto"].sum())
        if (crypto_full, culture_full) != (1094, 438):
            raise ValueError(f"Slice rule gives crypto {crypto_full}, culture {culture_full}; registered 1094, 438")

        tables = {
            "per_task": [r for s in SETS for r in task_rows(s, built[s])],
            "coverage": [r for s in SETS for r in coverage_rows(s, built[s])],
            "scores": [r for s in SETS for r in score_rows(s, built[s])],
            "composite": [r for s in SETS for r in composite_rows(s, built[s])],
            "composite_events": [r for s in SETS for r in event_rows(s, built[s])],
            "calibration": [r for s in SETS for r in calibration_rows(s, built[s])],
            "filtered_candidates": [*filtered_rows("signal", signal_removed), *filtered_rows("full", removed)],
        }
    finally:
        after = check_db("after frameworks on train")
    if before != after:
        raise ValueError("pm.db SHA-256 changed during the run")

    meta = {
        "label": LABEL, "n_boot": N_BOOT, "seed": SEED,
        **{f"{s}_tasks": len(built[s]["task_id"]) for s in SETS},
        **{f"{s}_events": len(set(built[s]["event"])) for s in SETS},
        **{f"listed_{s}": int(built[s]["listed"].sum()) for s in SETS},
        "crypto_signal": int(built["signal"]["crypto"].sum()), "crypto_full": crypto_full,
        "v_fallbacks_full": dict(Counter(r["V_fallback"] for r in full_rows if r["V_fallback"])),
        "v_full_fallbacks_full": dict(Counter(r["V_full_fallback"] for r in full_rows if r["V_full_fallback"])),
        "last_truth": str(np.datetime64(last, "s"))[:10], "db_before": before, "db_after": after,
        "haiku_sha": hashes["labels_haiku.jsonl"], "terra_sha": hashes["labels_terra.jsonl"],
        "listed_sha": listed_sha, "kalshi_commit": KALSHI_COMMIT, "g3_commit": G3_COMMIT,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    doc.parent.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        write_csv(path, tables[name])
    (results_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    with doc.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(report(tables, meta))
    print(json.dumps(meta, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT, help="fresh destination for the generated artifacts")
    run(parser.parse_args().output_root)


if __name__ == "__main__":
    main()
