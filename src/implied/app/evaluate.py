"""End-to-end evaluation of the app pipeline (BUILD.md §6, D-22, D-23).

Same-time reconstruction: take a market's title as the question, hide that market **and its
near-duplicates**, run the full pipeline as of t (same prompts, retrieval, planner as the app),
and score against the hidden market's price at t.

* Splits (D-22): dev = as-of 2026-09-01 .. 2026-10-31 (tuning only); test = as-of 2026-11-01 ..
  snapshot - 1, restricted to events first listed on/after 2026-11-01 (events spanning the
  boundary are dropped). Reconstruction is same-time (h = 0), so the 7-day embargo does not apply.
  ``--split test`` refuses unless ``IMPLIED_ALLOW_TEST=1`` and appends to ``eval/TEST_LOG.md`` first.
* Near-duplicates: same event + same non-empty rung key (date and numbers) with a similar
  title, or a visible market **in another event** whose title tokens have Jaccard >= ``dup_threshold``
  (0.8). Same-event siblings with other rungs or names are evidence (D-3), never hidden by the
  title rule (it would hide whole ladders and fields: found on dev, see PROGRESS.md).
* Strata: ladder / siblings / isolated (by visible siblings), and hidden-event (with prob 0.2
  the target's whole event is hidden). Types T1-T6 from the rules parse of the title (identical for
  every system); T7 = the system abstained (no basis).
* Systems: ``app`` (the pipeline, with the configured LLM or none), baselines ``nearest`` (price of
  the top BM25 market) and ``heuristic`` (the existing forecaster HeuristicPolicy + Executor, masked,
  h = 0, same hidden set).
* Metrics: KL(y || q) (D-4) and squared error; mean improvement vs each baseline with an
  **event-clustered paired bootstrap** 95% CI; coverage; scored two ways (answered only, and
  abstentions scored as the nearest baseline); per type and stratum; range calibration (share of
  truths inside the reported range); latency.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

from ..data.models import from_ts, to_ts
from ..forecaster.ladder import ladder_axis, parse_key
from ..forecaster.reward import kl
from . import PROMPT_VERSION
from .data import SPORTS, AppView, LeakError, MarketData
from .parse import parse_rules
from .provenance import code_commit
from .retrieve import retrieve

__all__ = ["SPLITS", "EvalTask", "near_duplicates", "build_tasks", "cluster_bootstrap", "run_eval", "TestSplitGuard",
           "guard_test_split", "summarise", "to_markdown", "KIND_TO_TYPE"]

DAY = 86400
SPLITS = {
    "dev": ("2026-09-01", "2026-10-31"),
    "dev2": ("2026-11-01", "2026-11-12"),  # burned in v1.0, used for v1.1 development
    "test": ("2026-11-01", None),  # end = snapshot - 1 day
    "fresh": ("2026-11-13", "2026-11-27"),
}
TEST_EVENT_START = "2026-11-01"
FRESH_DB = "pm-20261129.db"
FRESH_PREREGISTRATION = "## v1.1 fresh-window pre-registration"
FRESH_LOOK = "v1.1 fresh-window execution"
COHORTS = {"new_events": "New events (strict D-22)",
           "continuing_events": "Continuing events, unseen dates (temporal holdout only)"}
ARMS = {"app": "Calculator-only", "app_fallback": "Calculator+fallback"}
KIND_TO_TYPE = {"by_deadline": "T1", "at_date": "T1", "threshold": "T2", "exact": "T3", "unknown": "T3",
                "complement": "T4", "one_of": "T5", "bucket": "T5", "and": "T6", "or": "T6"}
_TOK = re.compile(r"[a-z0-9]+")
_STOP = {"will", "the", "a", "an", "be", "by", "in", "of", "on", "to", "for", "at", "before", "end", "is"}
_ANSWER_IN_TITLE = re.compile(
    r"\b(?:this market|this contract)\b"
    r"|\b(?:market|contract|yes shares?|no shares?)\s+(?:is\s+)?(?:currently\s+)?"
    r"(?:trades? at|trading at|priced at|resolved\s+(?:to\s+)?(?:yes|no))\b"
    r"|\b(?:current|live|market-implied)\s+(?:market\s+)?(?:odds|probability|price)\s*(?:[:=]|(?:is|are)\b)"
    r"|\b(?:resolved|settled)\s*[:=]\s*(?:yes|no)\b"
    r"|\?\s*[\[(]?\s*(?:(?:yes|no|odds|price)\s*[:=]\s*)?\$?\d+(?:\.\d+)?\s*(?:%|¢|cents?\b)"
    r"|[\[(]\s*(?:odds|probability|market price|yes price|no price)\s*[:=]",
    re.I,
)


def title_leaks_answer(title: str) -> bool:
    """Exclude self-referential or annotated contracts while keeping event threshold numbers."""
    return bool(_ANSWER_IN_TITLE.search(title))


class TestSplitGuard(PermissionError):
    __test__ = False  # not a pytest test class
    pass


def guard_test_split(split: str, log_path: Path, commit: str, model: str, reason: str) -> None:
    """Refuse the test split unless IMPLIED_ALLOW_TEST=1; log every look *before* running (D-22)."""
    if split not in ("test", "fresh"):
        return
    if os.environ.get("IMPLIED_ALLOW_TEST", "") != "1":
        raise TestSplitGuard("the test split is run once per frozen version: set IMPLIED_ALLOW_TEST=1 and give "
                             "--reason (every look is logged in eval/TEST_LOG.md)")
    if not reason or len(reason.strip()) < 5:
        raise TestSplitGuard("--reason is required for a test-split run")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if split == "fresh":
        previous = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
        if FRESH_PREREGISTRATION not in previous:
            raise TestSplitGuard("commit and push the v1.1 pre-registration before the fresh run")
        if f"| {FRESH_LOOK} |" in previous:
            raise TestSplitGuard("the v1.1 fresh window already has a logged execution")
        try:
            with (log_path.parent / ".v1.1-fresh-started").open("x", encoding="utf-8") as marker:
                marker.write(f"{commit} {datetime.now(timezone.utc).isoformat()}\n")
        except FileExistsError as exc:
            raise TestSplitGuard("the v1.1 fresh window already has an execution marker") from exc
        reason = FRESH_LOOK
    new = not log_path.exists()
    with open(log_path, "a", encoding="utf-8") as f:
        if new:
            f.write("# TEST_LOG\n\nEvery look at the test split, appended before the run.\n\n"
                    "| date (UTC) | commit | model | prompt version | reason |\n|---|---|---|---|---|\n")
        f.write(f"| {datetime.now(timezone.utc):%Y-%m-%d %H:%M} | {commit} | {model} | {PROMPT_VERSION} | "
                f"{reason.strip()} |\n")


def _toks(title: str) -> set:
    return {t for t in _TOK.findall(title.lower()) if t not in _STOP}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def near_duplicates(view: AppView, mid: str, threshold: float = 0.8, universe: Optional[list] = None,
                    *, catalog: Optional[list] = None) -> set:
    """Markets that would let a system copy the hidden answer: same event and same rung, or near-identical title."""
    m = view.market(mid)
    k = view.key(mid)
    tm = _toks(m.title)
    title_tokens = _TOK.findall(m.title.lower())
    out = set()
    for s in view.siblings(mid):
        if s == mid or not view.visible(s):
            continue
        ks = view.key(s)
        has_key = k.date is not None or bool(k.numbers)
        sibling_title = view.market(s).title
        same_title = title_tokens == _TOK.findall(sibling_title.lower())
        if same_title or (has_key and ks.date == k.date and ks.numbers == k.numbers
                          and jaccard(tm, _toks(sibling_title)) >= 0.5):
            out.add(s)
    if catalog is None:
        catalog = [(s, other.series, _toks(other.title)) for s in (universe if universe is not None else view.open_ids())
                   if (other := view.market(s))]
    for s, event, tokens in catalog:
        if s == mid or s in out or (m.series and event == m.series):
            continue  # same-event siblings are evidence (D-3), hidden only by the same-rung rule above
        if jaccard(tm, tokens) >= threshold:
            out.add(s)
    return out


@dataclass
class EvalTask:
    task_id: str
    market_id: str
    event: str
    as_of: int
    title: str
    truth: float
    stratum: str
    type: str
    hidden: list = field(default_factory=list)
    n_near_dups: int = 0
    cohort: Optional[str] = None


def _stratum(view: AppView, mid: str) -> tuple[str, list]:
    sibs = [s for s in view.siblings(mid) if view.price(s) is not None]
    if not sibs:
        return "isolated", []
    k = view.key(mid)
    same = [view.key(s) for s in sibs if view.key(s).template == k.template]
    if same and ladder_axis([k] + same)[0]:
        return "ladder", sibs
    return "siblings", sibs


def build_tasks(data: MarketData, split: str, n: Optional[int], seed: int = 0, window: Optional[tuple] = None,
                hide_event_frac: float = 0.2, price_band: tuple = (0.03, 0.97), max_per_event: int = 3,
                dup_threshold: float = 0.8, max_attempts: int = 200) -> list[EvalTask]:
    """Sample n market-days, or enumerate every eligible market-day when n is None."""
    rng = np.random.default_rng(seed)
    start, end = window or SPLITS[split]
    t0 = to_ts(start)
    snap = data.last_ts() or t0
    t1 = to_ts(end) if end else (snap - snap % DAY - DAY)
    days = list(range(t0 - t0 % DAY, t1 + 1, DAY))
    if not days:
        raise ValueError(f"empty window {start}..{end}")
    test_start = to_ts(TEST_EVENT_START)
    views: dict[int, tuple] = {}
    catalogs = {}

    def eligible_at(d):
        if d not in views:
            v = data.view(d)
            elig = []
            for mid in v.open_ids():
                m = v.market(mid)
                if (m.category or "").lower() in SPORTS or title_leaks_answer(m.title):
                    continue
                q = v.quote(mid)
                if q.price is None or q.last_trade_at is None or d - q.last_trade_at > DAY:
                    continue
                if not (price_band[0] <= q.price <= price_band[1]):
                    continue
                if split in ("test", "dev2") and v.event_first_listing(mid) < test_start:
                    continue  # D-22: test events are those first listed in the test window
                elig.append(mid)
            views[d] = (v, elig)
        return views[d]

    def make_task(v, mid, d):
        m = v.market(mid)
        ev = m.series or mid
        stratum, sibs = _stratum(v, mid)
        if d not in catalogs:
            catalogs[d] = [(s, other.series, _toks(other.title)) for s in v.open_ids() if (other := v.market(s))]
        dups = near_duplicates(v, mid, dup_threshold, catalog=catalogs[d])
        hidden = {mid} | dups
        if sibs and rng.random() < hide_event_frac:
            stratum = "hidden-event"
            hidden |= set(sibs)
        kind = parse_rules(m.title, v.as_of_dt().date()).kind
        cohort = None
        if split == "fresh":
            cohort = "new_events" if v.event_first_listing(mid) >= to_ts(SPLITS["fresh"][0]) else "continuing_events"
        return EvalTask(f"{split}:{mid}:{from_ts(d)[:10]}", mid, ev, d, m.title, float(v.price(mid)), stratum,
                        KIND_TO_TYPE.get(kind, "T3"), sorted(hidden), len(dups), cohort)

    tasks: list[EvalTask] = []
    if n is None:
        for d in days:
            view, eligible = eligible_at(d)
            tasks.extend(make_task(view, mid, d) for mid in sorted(eligible))
        return tasks

    per_event: dict[str, int] = defaultdict(int)
    seen = set()
    for _ in range(n * max_attempts):
        if len(tasks) == n:
            break
        d = days[int(rng.integers(len(days)))]
        v, elig = eligible_at(d)
        if not elig:
            continue
        mid = elig[int(rng.integers(len(elig)))]
        ev = v.event_of(mid) or mid
        if (mid, d) in seen or per_event[ev] >= max_per_event:
            continue
        seen.add((mid, d))
        per_event[ev] += 1
        tasks.append(make_task(v, mid, d))
    return tasks


# ------------------------------------------------------------------ statistics
def cluster_bootstrap(diff: np.ndarray, clusters: list, n_boot: int = 2000, seed: int = 0,
                      level: float = 0.95) -> dict:
    """Mean of per-task paired differences with a percentile CI from resampling *clusters* (events)."""
    diff = np.asarray(diff, float)
    if len(diff) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "clusters": 0}
    groups: dict = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    idx = list(groups.values())
    sums = np.array([diff[g].sum() for g in idx])
    cnts = np.array([len(g) for g in idx])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(idx), size=(n_boot, len(idx)))
    boot = sums[pick].sum(1) / cnts[pick].sum(1)
    a = (1 - level) / 2
    return {"mean": float(diff.mean()), "lo": float(np.quantile(boot, a)), "hi": float(np.quantile(boot, 1 - a)),
            "n": int(len(diff)), "clusters": int(len(idx))}


def _q(p: Optional[float]) -> Optional[float]:
    return None if p is None else float(min(max(p, 1e-4), 1 - 1e-4))


# ------------------------------------------------------------------ systems
class _Heuristic:
    """The existing forecaster heuristic (ladder -> partition -> copy nearest), masked, h = 0."""

    def __init__(self):
        from ..forecaster.policies import HeuristicPolicy

        self.policy = HeuristicPolicy()

    def predict(self, t: EvalTask, view: AppView, hits) -> tuple[Optional[float], str]:
        from ..forecaster.executor import ExecError, Executor
        from ..forecaster.spec import SpecError
        from ..forecaster.tasks import Candidate, Context, ForecastTask

        ft = ForecastTask(t.task_id, t.market_id, t.as_of, 0.0, "masked", t.stratum,
                          [h for h in t.hidden if h != t.market_id], None, {})
        siblings = view.visible_event_ids(t.event)[:25]
        scores = {h.market_id: h.score for h in hits}
        candidates = []
        for mid in dict.fromkeys([*siblings, *scores]):
            market = view.market(mid)
            candidates.append(Candidate(mid, market.title, view.price(mid), None,
                                        (from_ts(market.close_time) or "")[:10], mid in siblings,
                                        scores.get(mid, 0.0), view.first_price_at(mid)))
        ctx = Context(ft.public(), t.title, "", "", from_ts(t.as_of)[:10], None, candidates, t.as_of)

        def key(mid):
            return parse_key(t.title, open_ts=t.as_of) if mid == t.market_id else view.key(mid)

        executor = Executor(SimpleNamespace(index=SimpleNamespace(key=key)))
        try:
            spec = self.policy.propose(ctx, 1)[0].spec
            return executor.predict(spec, ft, view=view), spec["family"]
        except (ExecError, SpecError, ValueError) as e:  # a failed spec falls back to nearest
            return None, f"error:{type(e).__name__}"


def _app_prediction(pipeline, task: EvalTask, *, fallback: bool) -> dict:
    t0 = time.perf_counter()
    try:
        answer = pipeline.ask(task.title, as_of=task.as_of, hidden=frozenset(task.hidden), allow_fallback=fallback)
        pipeline.answers.pop(answer.id, None)  # Evaluations have no scenario to load later.
        sel = next((c for c in answer.candidates if c.id == answer.selected), None)
        used = [r for r in answer.inputs if r.role == "used"]
        assert not set(task.hidden).intersection(r.market_id for r in used), "hidden market used"
        return {
            "p": answer.p, "answered": answer.p is not None, "case": answer.case,
            "family": sel.family if sel else None, "selected": answer.selected, "how": answer.how,
            "warnings": answer.warnings, "range": list(answer.range) if answer.range else None,
            "spread": list(answer.spread) if answer.spread else None,
            "kind": answer.question.kind, "label_source": answer.timings.get("label_source"),
            "used": [r.market_id for r in used],
            "inputs": [{"market_id": r.market_id, "title": r.title, "price": r.price} for r in used],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    except (AssertionError, LeakError):
        raise
    except Exception as exc:
        return {"p": None, "answered": False, "case": "error", "error": str(exc)[:200],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


def run_eval(data: MarketData, tasks: list[EvalTask], pipeline, heuristic=True, log=print,
             both_arms=False) -> list[dict]:
    """Run every system on every task. Returns one row per task."""
    heur = _Heuristic() if heuristic else None
    rows = []
    for i, t in enumerate(tasks):
        v = data.view(t.as_of, hidden=frozenset(t.hidden))
        row = {**asdict(t), "systems": {}}
        # nearest market by text (BM25 top hit, hidden set masked)
        hits = retrieve(v, t.title, k=30 if heur else 5, expand_events=0)
        nearest = hits[0].market_id if hits else None
        pn = v.price(nearest) if nearest else None
        row["systems"]["nearest"] = {"p": pn if pn is not None else 0.5, "answered": True,
                                     "nearest_id": nearest,
                                     "title": v.market(nearest).title if nearest else None}
        if heur is not None:
            t0 = time.perf_counter()
            ph, fam = heur.predict(t, v, hits)
            row["systems"]["heuristic"] = {"p": ph, "answered": ph is not None, "family": fam,
                                           "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        calc = _app_prediction(pipeline, t, fallback=False)
        row["systems"]["app"] = calc
        if both_arms:
            row["systems"]["app_fallback"] = (
                calc if calc["answered"] or calc["case"] == "error" else _app_prediction(pipeline, t, fallback=True)
            )
        rows.append(row)
        if (i + 1) % 25 == 0:
            log(f"  {i + 1}/{len(tasks)} tasks")
    return rows


def _loss(y: float, p: Optional[float]) -> tuple[Optional[float], Optional[float]]:
    q = _q(p)
    if q is None:
        return None, None
    return float(kl(y, q)), float((y - q) ** 2)


def summarise(rows: list[dict], n_boot: int = 2000, seed: int = 0, *, arm: str = "app") -> dict:
    rows = [{**r, "systems": {**{k: v for k, v in r["systems"].items() if k not in ARMS}, "app": r["systems"][arm]}}
            for r in rows]
    systems = sorted({s for r in rows for s in r["systems"]})
    y = np.array([r["truth"] for r in rows])
    ev = [r["event"] for r in rows]
    near = np.array([_loss(r["truth"], r["systems"]["nearest"]["p"])[0] for r in rows])
    near_se = np.array([_loss(r["truth"], r["systems"]["nearest"]["p"])[1] for r in rows])
    out: dict = {"n": len(rows), "events": len(set(ev)), "systems": {}}

    def range_calibration(indices):
        inside, events = [], []
        for i in indices:
            r = rows[i]
            spread = r["systems"]["app"].get("range")
            if spread:
                inside.append(spread[0] - 1e-9 <= r["truth"] <= spread[1] + 1e-9)
                events.append(ev[i])
        stats = cluster_bootstrap(inside, events, n_boot, seed)
        stats["inside"] = stats.pop("mean")
        return stats

    def filled(name):
        """Loss with abstentions scored as the nearest baseline (so abstaining cannot be gamed)."""
        L, S, ans = [], [], []
        for r, ln, sn in zip(rows, near, near_se):
            s = r["systems"].get(name, {})
            l, se = _loss(r["truth"], s.get("p"))
            ans.append(l is not None)
            L.append(ln if l is None else l)
            S.append(sn if se is None else se)
        return np.array(L), np.array(S), np.array(ans)

    losses = {s: filled(s) for s in systems}
    app_answered = losses["app"][2] if rows else np.array([], dtype=bool)
    for s in systems:
        L, S, ans = losses[s]
        info = {"coverage": float(ans.mean()), "coverage_ci": cluster_bootstrap(ans, ev, n_boot, seed),
                "kl_all": float(L.mean()), "se_all": float(S.mean()),
                "kl_answered": float(L[ans].mean()) if ans.any() else None,
                "se_answered": float(S[ans].mean()) if ans.any() else None,
                "kl_on_app_answers": float(L[app_answered].mean()) if app_answered.any() else None,
                "se_on_app_answers": float(S[app_answered].mean()) if app_answered.any() else None, "vs": {}}
        for b in systems:
            if b == s:
                continue
            Lb, _, ans_b = losses[b]
            both = ans & ans_b
            info["vs"][b] = {
                "all": cluster_bootstrap(Lb - L, ev, n_boot, seed),
                "answered": cluster_bootstrap((Lb - L)[both], [e for e, k in zip(ev, both) if k], n_boot, seed),
            }
        lat = [r["systems"][s].get("latency_ms") for r in rows if r["systems"][s].get("latency_ms") is not None]
        if lat:
            info["latency_ms"] = {"mean": float(np.mean(lat)), "median": float(np.median(lat)),
                                  "p90": float(np.quantile(lat, 0.9)), "max": float(np.max(lat))}
        if s == "app":
            info["range_calibration"] = range_calibration(range(len(rows)))
            fam = defaultdict(int)
            for r in rows:
                fam[r["systems"]["app"].get("family") or r["systems"]["app"].get("case")] += 1
            info["families"] = dict(fam)
            info["fallbacks"] = sum(r["systems"]["app"].get("case") == "fallback" for r in rows)
            info["errors"] = sum(r["systems"]["app"].get("case") == "error" for r in rows)
            info["label_source"] = dict(sorted(
                {k: sum(1 for r in rows if r["systems"]["app"].get("label_source") == k)
                 for k in {r["systems"]["app"].get("label_source") for r in rows}}.items(), key=str))
        out["systems"][s] = info
    # per type and stratum: app vs baselines on all tasks (abstentions = nearest)
    for key in ("type", "stratum"):
        g = defaultdict(list)
        for i, r in enumerate(rows):
            g[r[key]].append(i)
        tab = {}
        for k, idx in sorted(g.items()):
            idx = np.array(idx)
            e = [ev[i] for i in idx]
            La, _, ansa = losses["app"]
            ent = {"n": len(idx), "coverage": float(ansa[idx].mean()), "kl_app": float(La[idx].mean()),
                   "coverage_ci": cluster_bootstrap(ansa[idx], e, n_boot, seed),
                   "range_calibration": range_calibration(idx)}
            for b in systems:
                if b != "app":
                    ent[f"vs_{b}"] = cluster_bootstrap(losses[b][0][idx] - La[idx], e, n_boot, seed)
            tab[k] = ent
        out[f"by_{key}"] = tab
    return out


def _ci(d: dict) -> str:
    if not d or d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] (n={d['n']}, {d['clusters']} events)"


def to_markdown(res: dict) -> str:
    s = res["summary"]
    m = res["meta"]
    if res.get("arms"):
        from .eval_report import arm_sections
        return arm_sections(res)
    split_label = {
        "test": "held-out test", "dev": "dev (tuning data, in-sample)",
        "dev2": "dev2 (1–12 November, previously used for v1.0's held-out test)", "fresh": "fresh test window",
    }[m["split"]]
    lines = [f"# Evaluation: {m['split']} · {m['version']}", "",
             f"*{m['created']} · commit {m['commit']} · prompts {m['prompt_version']} · app LLM {m['llm']} · "
             f"seed {m['seed']} · window {m['window'][0]} .. {m['window'][1]} · store {m['store']}#{m['store_hash']}*",
             "", f"**Status:** implemented and run on **{split_label}**. "
             "Same-time reconstruction (D-23): the target and its near-duplicates are hidden; truth = the hidden "
             "market's price at as-of. Loss = KL(y‖q) (D-4). Positive improvement = the app's loss is lower. "
             "95% CIs use a paired bootstrap clustered by event.", "",
             f"Tasks: {s['n']} across {s['events']} events.", ""]
    lc = m.get("llm_cache")
    if lc and lc.get("hits"):
        lines += [f"*LLM responses: {lc['hits']} from the on-disk cache, {lc['misses']} fresh — app latency below "
                  "is NOT model latency when most responses are cached; see PROGRESS.md for measured latency.*", ""]
    lines += [
              "| system | coverage | KL (abstain = nearest) | KL answered | sq. err | latency median / p90 ms |",
             "|---|---|---|---|---|---|"]
    for name, x in s["systems"].items():
        lat = x.get("latency_ms")
        lt = f"{lat['median']:.0f} / {lat['p90']:.0f}" if lat else "-"
        ka = "n/a" if x["kl_answered"] is None else f"{x['kl_answered']:.4f}"
        lines.append(f"| {name} | {x['coverage']:.0%} | {x['kl_all']:.4f} | {ka} | {x['se_all']:.4f} | {lt} |")
    app = s["systems"].get("app", {})
    lines += ["", "**App improvement (baseline KL − app KL), 95% CI:**", ""]
    for b, d in app.get("vs", {}).items():
        lines.append(f"- vs {b}: all tasks {_ci(d['all'])}; answered only {_ci(d['answered'])}")
    rc = app.get("range_calibration", {})
    cov = app.get("coverage_ci")
    if cov:
        lines.append(f"- answer coverage: {cov['mean']:.1%} [95% CI {cov['lo']:.1%}, {cov['hi']:.1%}]")
    if rc.get("inside") is not None:
        lines.append(f"- range calibration: {rc['inside']:.1%} of hidden prices inside the reported range "
                     f"(n={rc['n']}, 95% CI {rc['lo']:.1%}, {rc['hi']:.1%})")
    lines.append(f"- selected families: {app.get('families')}; label source: {app.get('label_source')}")
    for key in ("type", "stratum"):
        tab = s[f"by_{key}"]
        bs = [k[3:] for k in next(iter(tab.values())).keys() if k.startswith("vs_")] if tab else []
        lines += ["", f"**By {key}** (abstentions scored as nearest):", "",
                  f"| {key} | n | coverage | KL app | " + " | ".join(f"vs {b}" for b in bs) + " |",
                  "|---|---|---|---|" + "---|" * len(bs)]
        for k, e in tab.items():
            lines.append(f"| {k} | {e['n']} | {e['coverage']:.0%} | {e['kl_app']:.4f} | "
                         + " | ".join(_ci(e[f'vs_{b}']).split(' (')[0] for b in bs) + " |")
    lines += ["", "Types are from the rules parse of the market title (identical for every system).", ""]
    return "\n".join(lines)


def evaluate_cli(data: MarketData, split: str, n: Optional[int], seed: int, pipeline, llm_name: str, out_dir: Path,
                 window: Optional[tuple] = None, heuristic: bool = True, log=print, version: Optional[str] = None,
                 llm_cache_stats=None, *, both_arms=False, snapshot_sha256=None) -> dict:
    t0 = time.time()
    tasks = build_tasks(data, split, n, seed=seed, window=window)
    log(f"{len(tasks)} {split} tasks built in {time.time() - t0:.1f}s")
    rows = run_eval(data, tasks, pipeline, heuristic=heuristic, log=log, both_arms=both_arms)
    summ = summarise(rows, seed=seed)
    w = window or SPLITS[split]
    slug = re.sub(r"[^a-z0-9.]+", "-", llm_name.lower()).strip("-") or "none"
    version = version or f"{PROMPT_VERSION}-{slug}"
    res = {"meta": {"split": split, "version": version, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "commit": code_commit(), "prompt_version": PROMPT_VERSION, "llm": llm_name, "seed": seed,
                    "n": len(tasks) if n is None else n, "task_selection": "all eligible market-days" if n is None else "sampled",
                    "window": [w[0], w[1] or "snapshot-1"], "store": data.name, "store_hash": data.hash,
                    "seconds": round(time.time() - t0, 1),
                    "sha256": snapshot_sha256, "reconstruction_padding": pipeline.reconstruction_padding,
                    "llm_cache": llm_cache_stats() if llm_cache_stats else None},
           "summary": summ, "tasks": rows}
    if both_arms:
        res["arms"] = {"app": summ, "app_fallback": summarise(rows, seed=seed, arm="app_fallback")}
    if split == "fresh":
        res["cohorts"] = {
            cohort: {arm: summarise([r for r in rows if r["cohort"] == cohort], seed=seed, arm=arm) for arm in ARMS}
            for cohort in COHORTS
        }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{split}-{version}"  # note: no Path.with_suffix ("v1.0" contains a dot)
    (out_dir / f"{stem}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(to_markdown(res), encoding="utf-8")
    stem = out_dir / stem
    log(f"wrote {stem}.json and .md in {time.time() - t0:.0f}s")
    return res
