"""G3 feasibility 2b: quality of the app's relation labeller on train tasks (DESCRIPTIVE, not a gate).

    python scripts/feasibility/labeller_quality.py --db pm.db [--llm ollama|none] [--n 300]

The labeller is the one the app uses (``implied.app``): ``parse_llm`` (qwen3:4b via Ollama, temperature 0,
seed 0, thinking off; rule parse when no LLM) then ``label_candidates`` (LLM event judgement + rule rung
labels). Its input is a ``ParsedQuestion`` (here: the target's title as the question), an ``AppView`` as of the
task's date and a list of candidate ``Hit``s. Here the hits are the task's own context markets (built through
the task's masked ``View``) plus the target itself as a self-probe, first, as app retrieval would rank it.

Labeller-evaluation view: the target is NOT hidden (every pair involves the target, and the self-probe needs
it), but every hidden-event sibling stays hidden and every price read is as of the task's date through
``forecaster.world.View`` (``AppView.prices`` is a ``View``; the backtest reads go through ``AsOfReader``).

App relations -> D-41 classes: exact -> same; complement -> complement; same_event_other_deadline/threshold ->
implies / implied-by from the label's rung vs the parsed question (survival flips, D-8; undirected -> "rung?");
exclusive_sibling -> exclusive; related -> related; unrelated -> unrelated (and candidates beyond the
labeller's 12-event cap are defaulted to unrelated by the app; tagged ``ungrouped``).

Structural truth (fixed before any label was looked at; other pairs are "unknown"):
* same: same id, or the same normalised title with the same event or close dates within 2 days;
* implies / implied-by: same title template forming a date or threshold ladder (forecaster ``ladder`` keys,
  survival "continues through" ladders flipped, D-8): A implies T means A => T, so p_A <= p_T;
* complement: same event, the event has exactly two markets, both negRisk, and they are not a ladder;
* unrelated: different events, both titles have named entities, and they share none.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from typing import Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DESCRIPTIVE, OUT_DIR, RUN_DIR, AsOfReader, check_db, day_grid, load_train_tasks,  # noqa: E402
                    write_json)

from implied.app.data import MarketData  # noqa: E402
from implied.app.label import label_candidates  # noqa: E402
from implied.app.llm import CachedLLM, NoLLM, OllamaLLM  # noqa: E402
from implied.app.parse import _entities, content_tokens, parse_llm, parse_rules  # noqa: E402
from implied.app.retrieve import Hit  # noqa: E402
from implied.data import MarketStore  # noqa: E402
from implied.forecaster.ladder import ladder_axis  # noqa: E402
from implied.forecaster.tasks import build_context  # noqa: E402
from implied.forecaster.world import DAY, View, World  # noqa: E402

SEED = 20261130  # task sample
BOOT_SEED, BOOT_N = 0, 2000
STRATA = ("ladder", "siblings", "isolated", "hidden-event")
TRUTH_CLASSES = ("same", "complement", "implies", "implied-by", "unrelated")
LABEL_CLASSES = ("same", "complement", "implies", "implied-by", "rung?", "exclusive", "related", "unrelated")
MARGIN = 0.02
MIN_CHANGES = 10


# ------------------------------------------------------------------ structural truth
def norm_title(t: str) -> str:
    return " ".join(re.sub(r"[?!.,'\"’]", " ", t.lower()).split())


def entity_tokens(title: str, event_title: str = "") -> set:
    return {tok for e in _entities(title) + _entities(event_title) for tok in content_tokens(e)}


def ladder_relation(ka, kt) -> Optional[str]:
    """implies / implied-by for market A vs target T if their keys form a monotone ladder, else None."""
    if ka.template != kt.template or ka.survival != kt.survival:
        return None
    dim, pos = ladder_axis([ka, kt])
    if dim == "date":
        earlier = ka.date < kt.date
        if kt.survival:  # "continues through D": later D is the stronger claim (D-8)
            return "implied-by" if earlier else "implies"
        return "implies" if earlier else "implied-by"
    if dim == "threshold":
        if ka.direction is None or ka.direction != kt.direction:
            return None
        higher = ka.numbers[pos] > kt.numbers[pos]
        if ka.direction == "decreasing":  # "above X": a higher X implies a lower one
            return "implies" if higher else "implied-by"
        return "implied-by" if higher else "implies"
    return None


def structural_truth(world: World, a: str, t: str, series_size: dict) -> str:
    if a == t:
        return "same"
    ma, mt = world.markets[a], world.markets[t]
    same_event = bool(ma.series) and ma.series == mt.series
    if norm_title(ma.title) == norm_title(mt.title):
        close_ok = ma.close_time and mt.close_time and abs(ma.close_time - mt.close_time) <= 2 * DAY
        return "same" if (same_event or close_ok) else "unknown"
    lad = ladder_relation(world.index.key(a), world.index.key(t))
    if lad:
        return lad
    if same_event:
        if (series_size.get(ma.series) == 2 and (ma.raw or {}).get("negRisk") is True
                and (mt.raw or {}).get("negRisk") is True):
            return "complement"
        return "unknown"
    ea = entity_tokens(ma.title, (ma.raw or {}).get("event_title", ""))
    et = entity_tokens(mt.title, (mt.raw or {}).get("event_title", ""))
    if ea and et and not (ea & et):
        return "unrelated"
    return "unknown"


# ------------------------------------------------------------------ labeller -> classes
def _target_q(q):
    return q.parts[0] if q.kind == "complement" and q.parts else q


def label_class(lab, q, key_survival: bool) -> str:
    r = lab.relation
    if r == "exact":
        return "same"
    if r in ("complement", "related", "unrelated"):
        return r
    if r == "exclusive_sibling":
        return "exclusive"
    if r == "implies_target":
        return "implies"
    if r == "implied_by_target":
        return "implied-by"
    if r in ("same_event_other_deadline", "same_event_other_threshold"):
        if q.kind == "complement":
            return "rung?"  # A => P with T = not P has no class for A vs T
        tq = _target_q(q)
        rung = lab.rung
        if isinstance(rung, date) and tq.deadline is not None and rung != tq.deadline:
            earlier = rung < tq.deadline
            if key_survival:
                return "implied-by" if earlier else "implies"
            return "implies" if earlier else "implied-by"
        if isinstance(rung, (int, float)) and tq.threshold is not None and rung != tq.threshold.value:
            up = tq.threshold.comparator in (">", ">=")
            higher = rung > tq.threshold.value
            return ("implies" if higher else "implied-by") if up else ("implied-by" if higher else "implies")
        return "rung?"
    return "related"


# ------------------------------------------------------------------ price checks (through View)
def pair_price_stats(reader: AsOfReader, first_ts, a: str, t: str) -> dict:
    """Coherence counts and daily-change correlation for (A, T) over UTC midnights <= as_of."""
    lo = max(first_ts(a) or reader.as_of + 1, first_ts(t) or reader.as_of + 1)
    grid = day_grid(lo, reader.as_of)
    pa = np.array([np.nan if (x := reader.price(a, s)) is None else x for s in grid], float)
    pt = np.array([np.nan if (x := reader.price(t, s)) is None else x for s in grid], float)
    both = ~np.isnan(pa) & ~np.isnan(pt)
    out = {"n_dates": int(both.sum()), "a_gt_t": int((pa[both] > pt[both] + MARGIN).sum()),
           "t_gt_a": int((pt[both] > pa[both] + MARGIN).sum()), "corr": None, "n_changes": 0}
    if len(grid) > 1:
        ok = both[1:] & both[:-1]
        da, dt = np.diff(pa)[ok], np.diff(pt)[ok]
        out["n_changes"] = int(ok.sum())
        if ok.sum() >= MIN_CHANGES and da.std() > 0 and dt.std() > 0:
            out["corr"] = float(np.corrcoef(da, dt)[0, 1])
    return out


# ------------------------------------------------------------------ statistics
def cluster_boot(groups: dict, stat, n: int = BOOT_N, seed: int = BOOT_SEED):
    """Percentile 95% CI of ``stat(list_of_items)`` resampling clusters (tasks) with replacement."""
    keys = [k for k, v in groups.items() if v]
    if not keys:
        return None, None, None
    point = stat([x for k in keys for x in groups[k]])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(len(keys), size=len(keys))
        v = stat([x for i in pick for x in groups[keys[i]]])
        if v is not None:
            vals.append(v)
    if not vals:
        return point, None, None
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def confusion(pairs: list[dict], col: str) -> dict:
    known = [p for p in pairs if p["truth"] != "unknown"]
    m = {tc: {lc: 0 for lc in LABEL_CLASSES} for tc in TRUTH_CLASSES}
    for p in known:
        m[p["truth"]][p[col]] += 1
    pr = {}
    for c in TRUTH_CLASSES:
        tp = m[c][c]
        pred = sum(m[tc][c] for tc in TRUTH_CLASSES)
        true = sum(m[c].values())
        pr[c] = {"precision": round(tp / pred, 3) if pred else None, "recall": round(tp / true, 3) if true else None,
                 "n_true": true, "n_pred": pred}
    return {"matrix": m, "per_class": pr, "n_known": len(known),
            "n_unknown": sum(p["truth"] == "unknown" for p in pairs)}


def coherence(pairs: list[dict], col: str, classes=("implies", "implied-by")) -> dict:
    out = {}
    for c in classes + ("both",):
        sel = [p for p in pairs if (p[col] in classes if c == "both" else p[col] == c) and not p["self"]]
        groups = defaultdict(list)
        for p in sel:
            viol = p["a_gt_t"] if p[col] == "implies" else p["t_gt_a"]
            groups[p["task_id"]].append((viol, p["n_dates"]))

        def rate(items):
            n = sum(x[1] for x in items)
            return 100.0 * sum(x[0] for x in items) / n if n else None

        pt, lo, hi = cluster_boot(groups, rate)
        pairs_any = sum(1 for p in sel if (p["a_gt_t"] if p[col] == "implies" else p["t_gt_a"]) > 0)
        out[c] = {"pairs": len(sel), "pairs_with_dates": sum(p["n_dates"] > 0 for p in sel),
                  "dates": int(sum(p["n_dates"] for p in sel)), "pct_dates_violating": pt, "ci95": [lo, hi],
                  "pct_pairs_any_violation": round(100.0 * pairs_any / len(sel), 1) if sel else None}
    return out


def comovement(pairs: list[dict], col: str, classes, exclude_self_same: bool) -> dict:
    out = {}
    for c in classes:
        sel = [p for p in pairs if p[col] == c and p["corr"] is not None
               and not (exclude_self_same and (p["self"] or p["truth"] == "same"))]
        groups = defaultdict(list)
        for p in sel:
            groups[p["task_id"]].append(p["corr"])
        pt, lo, hi = cluster_boot(groups, lambda xs: float(np.mean(xs)) if xs else None)
        out[c] = {"n_pairs": len(sel), "n_tasks": len(groups), "mean_corr": pt, "ci95": [lo, hi],
                  "n_labelled": sum(p[col] == c for p in pairs)}
    return out


def same_on_other_question(pairs: list[dict], col: str, world: World, k: int = 12) -> dict:
    """Pairs labelled ``same`` whose normalised titles differ (the structural truth leaves most of them unknown)."""
    sel = [p for p in pairs if p[col] == "same" and not p["self"] and p["truth"] != "same"]
    ex = [{"target": world.markets[p["target"]].title, "market": world.markets[p["market"]].title,
           "same_event": world.markets[p["market"]].series == world.markets[p["target"]].series, "truth": p["truth"]}
          for p in sel[:k]]
    return {"n": len(sel), "n_labelled_same_non_self": sum(p[col] == "same" and not p["self"] for p in pairs),
            "by_truth": dict(Counter(p["truth"] for p in sel)), "examples": ex}


# ------------------------------------------------------------------ main
def sample_tasks(tasks, n: int, seed: int = SEED):
    rng = np.random.default_rng(seed)
    per = n // len(STRATA)
    out = []
    for s in STRATA:
        idx = [i for i, t in enumerate(tasks) if t.stratum == s]
        out += [tasks[i] for i in sorted(rng.choice(idx, size=min(per, len(idx)), replace=False))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--llm", default="ollama", choices=["ollama", "none"])
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--time-only", type=int, default=0, help="label N tasks with the LLM, print timing, exit")
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "labeller_quality.json"))
    args = ap.parse_args()
    if args.n > 300:
        raise SystemExit("n=300 max")
    sha_before = check_db(args.db, "before")
    t0 = time.time()
    world = World(MarketStore(args.db, readonly=True))
    data = MarketData(args.db)
    series_size = Counter(m.series for m in world.markets.values() if m.series)
    tasks = sample_tasks(load_train_tasks(), args.n)
    print(f"loaded; {len(tasks)} sampled train tasks {dict(Counter(t.stratum for t in tasks))} [{time.time() - t0:.0f}s]",
          flush=True)
    llm = NoLLM()
    if args.llm == "ollama":
        inner = OllamaLLM(args.model, seed=0, temperature=0.0)
        if not inner.available(refresh=True):
            raise SystemExit(f"STOP: Ollama model {args.model} not available")
        llm = CachedLLM(inner, os.path.join(RUN_DIR, "llm_cache"))
    if args.time_only:
        tasks = tasks[::max(1, len(tasks) // args.time_only)][:args.time_only]

    pairs, task_recs, llm_secs = [], [], []
    for i, task in enumerate(tasks):
        ctx = build_context(world, task)  # through the task's masked View
        view = data.view(task.as_of, hidden=task.hidden)  # labeller-evaluation view: target visible
        dropped = [c.market_id for c in ctx.candidates if not view.visible(c.market_id)]
        probe = [Hit(task.target_id, 1.0, 0, "self-probe")] if view.visible(task.target_id) else []
        hits = probe + [
            Hit(c.market_id, c.similarity, j + 1, "sibling" if c.same_event else "context")
            for j, c in enumerate(ctx.candidates) if view.visible(c.market_id)]
        title = world.markets[task.target_id].title
        d = datetime.fromtimestamp(task.as_of, tz=timezone.utc).date()
        res = {}
        for mode in (("llm", "rules") if args.llm == "ollama" else ("rules",)):
            ts = time.time()
            q = parse_llm(title, d, llm) if mode == "llm" else parse_rules(title, d)
            labels, info = label_candidates(q, view, hits, llm if mode == "llm" else None)
            if mode == "llm":
                llm_secs.append(time.time() - ts)
            res[mode] = (q, {lab.market_id: lab for lab in labels}, info)
        if args.time_only:
            continue
        reader = AsOfReader(View(world.cache, task.as_of, frozenset(task.hidden), task.target_id, True))
        grouped = set(res["rules"][2].get("verdicts", {}))  # events inside the labeller's 12-event cap
        for h in hits:
            a = h.market_id
            st = pair_price_stats(reader, world.cache.first_ts, a, task.target_id)
            ev = world.markets[a].series or a
            p = {"task_id": task.task_id, "stratum": task.stratum, "target": task.target_id, "market": a,
                 "self": a == task.target_id, "via": h.via, "truth": structural_truth(world, a, task.target_id, series_size),
                 "ungrouped": ev not in grouped, **st}
            for mode, (q, labs, info) in res.items():
                lab = labs[a]
                surv = data.key(a).survival
                p[f"rel_{mode}"] = lab.relation
                p[f"cls_{mode}"] = label_class(lab, q, surv)
                p[f"src_{mode}"] = lab.source
            pairs.append(p)
        assert reader.max_t is None or reader.max_t <= task.as_of
        task_recs.append({"task_id": task.task_id, "stratum": task.stratum, "n_hits": len(hits), "self_probe": bool(probe),
                          "dropped_not_listed": len(dropped),
                          **{f"q_kind_{m}": r[0].kind for m, r in res.items()},
                          **{f"source_{m}": r[2].get("source") for m, r in res.items()},
                          **{f"llm_error_{m}": r[2].get("llm_error") for m, r in res.items()}})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(tasks)} [{time.time() - t0:.0f}s]", flush=True)

    if args.time_only:
        per = float(np.mean(llm_secs)) if llm_secs else 0.0
        est = per * args.n / 60
        print(json.dumps({"timed_tasks": len(llm_secs), "sec_per_task_llm": round(per, 2),
                          "est_minutes_for_n": round(est, 1), "limit_minutes": args.max_minutes}))
        check_db(args.db, "after")
        return

    os.makedirs(RUN_DIR, exist_ok=True)
    with open(os.path.join(RUN_DIR, "labeller_pairs.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    modes = ("llm", "rules") if args.llm == "ollama" else ("rules",)
    report = {"note": DESCRIPTIVE, "check": "2b labeller quality", "sample_seed": SEED,
              "bootstrap": {"seed": BOOT_SEED, "draws": BOOT_N, "cluster": "task"},
              "labeller": {"llm": llm.name if args.llm == "ollama" else "none", "temperature": 0.0, "llm_seed": 0,
                           "think": False, "parse": "parse_llm (rules fallback)", "label": "label_candidates"},
              "n_tasks": len(task_recs), "by_stratum": dict(Counter(t["stratum"] for t in task_recs)),
              "n_pairs": len(pairs), "truth_counts": dict(Counter(p["truth"] for p in pairs)),
              "dropped_not_listed": int(sum(t["dropped_not_listed"] for t in task_recs)),
              "ungrouped_pairs": sum(p["ungrouped"] for p in pairs),
              "llm_sec_per_task": round(float(np.mean(llm_secs)), 2) if llm_secs else None, "modes": {}}
    for mode in modes:
        col = f"cls_{mode}"
        selfp = [p for p in pairs if p["self"]]
        sameq = [p for p in pairs if not p["self"] and p["truth"] == "same"]
        report["modes"][mode] = {
            "question_kinds": dict(Counter(t[f"q_kind_{mode}"] for t in task_recs)),
            "label_source": dict(Counter(t[f"source_{mode}"] for t in task_recs)),
            "llm_errors": sum(bool(t.get(f"llm_error_{mode}")) for t in task_recs),
            "label_counts": dict(Counter(p[col] for p in pairs)),
            "raw_relation_counts": dict(Counter(p[f"rel_{mode}"] for p in pairs)),
            "confusion": confusion(pairs, col),
            "confusion_excluding_self": confusion([p for p in pairs if not p["self"]], col),
            "self_probe": {"n": len(selfp), "labels": dict(Counter(p[col] for p in selfp)),
                           "pct_complement": round(100.0 * sum(p[col] == "complement" for p in selfp) / len(selfp), 2)
                           if selfp else None,
                           "pct_not_same": round(100.0 * sum(p[col] != "same" for p in selfp) / len(selfp), 2)
                           if selfp else None},
            "same_question_pairs": {"n": len(sameq), "labels": dict(Counter(p[col] for p in sameq))},
            "self_complement_rate": {
                "n": len(selfp) + len(sameq),
                "complement": sum(p[col] == "complement" for p in selfp + sameq),
                "pct": round(100.0 * sum(p[col] == "complement" for p in selfp + sameq) / max(1, len(selfp) + len(sameq)), 2)},
            "same_on_other_question": same_on_other_question(pairs, col, world),
            "coherence_labelled": coherence(pairs, col),
            "comovement": comovement(pairs, col, ("complement", "unrelated", "same", "implies", "implied-by",
                                                  "exclusive", "related"), exclude_self_same=False),
            "comovement_excl_self_same": comovement(pairs, col, ("complement", "unrelated"), exclude_self_same=True),
        }
    report["structural_reference"] = {
        "coherence_truth": coherence(pairs, "truth"),
        "comovement_truth": comovement([p for p in pairs if not p["self"]], "truth",
                                       ("complement", "unrelated", "same", "implies", "implied-by"),
                                       exclude_self_same=False)}
    report["pm_db_sha256_before"] = sha_before
    report["pm_db_sha256_after"] = check_db(args.db, "after")
    report["elapsed_s"] = round(time.time() - t0, 1)
    write_json(args.out, report)
    print(json.dumps({m: {k: report["modes"][m][k] for k in ("self_complement_rate", "label_counts")}
                      for m in modes}, indent=1))


if __name__ == "__main__":
    main()
