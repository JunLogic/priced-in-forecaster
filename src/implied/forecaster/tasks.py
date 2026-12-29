"""Training and evaluation tasks for the parent ("model-building") model.

Three task modes share one interface:

``masked``
    Hide the target market completely. Predict its price at ``as_of + h`` from
    every other market open at ``as_of``. This is "masked language modelling over
    markets". It is dense (every market, every day) and is the skill that
    transfers to unpriced questions. With h = 0 it is a pure nowcast.
``forecast``
    The target's own history up to ``as_of`` is visible. Predict its price at
    ``as_of + h``. Beating "no change" here means finding predictable moves,
    which is the only way price prediction makes money.
``resolve``
    The target's history is visible. Predict the final *outcome* of a resolved
    market. The baseline is the market price itself, so a positive reward means
    beating the crowd. Sparse but it is the only reward that can push past it.

Every task records a *stratum* so results can be read separately:

* ``ladder``: the target has same-event siblings forming a date or threshold ladder;
* ``siblings``: same-event siblings that are not a ladder (candidate fields, buckets);
* ``isolated``: no same-event siblings;
* ``hidden-event``: siblings exist but were hidden (forces cross-event reasoning,
  the curriculum step towards unpriced questions).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np

from ..data.models import from_ts
from .exclusions import check_markets
from .world import DAY, View, World

__all__ = ["ForecastTask", "TaskBuilder", "Candidate", "Context", "build_context", "load_tasks", "save_tasks"]

MODES = ("masked", "forecast", "resolve")


@dataclass
class ForecastTask:
    task_id: str
    target_id: str
    as_of: int
    horizon_days: float
    mode: str
    stratum: str
    hidden: list = field(default_factory=list)  # markets the policy must not see (besides the target in masked mode)
    truth: Optional[float] = None  # price at as_of + h, or outcome for resolve; never shown to policies
    meta: dict = field(default_factory=dict)

    @property
    def target_visible(self) -> bool:
        return self.mode in ("forecast", "resolve")

    @property
    def eval_time(self) -> int:
        return int(self.as_of + self.horizon_days * DAY)

    def view(self, world: World) -> View:
        hidden = set(self.hidden)
        if not self.target_visible:
            hidden.add(self.target_id)
        return world.new_view(self.as_of, frozenset(hidden), self.target_id, self.target_visible)

    def public(self) -> dict:
        """The task without its answer (safe to put in a prompt or a training row). When the target is hidden
        (masked mode), its own as-of price in ``meta["price_at_as_of"]`` is dropped too."""
        d = asdict(self)
        d.pop("truth")
        if not self.target_visible:
            d["meta"] = {k: v for k, v in d["meta"].items() if k != "price_at_as_of"}
        return d

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "ForecastTask":
        return cls(**json.loads(s))


def save_tasks(tasks: Sequence[ForecastTask], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:  # LF on every OS: file hashes are compared
        for t in tasks:
            f.write(t.to_json() + "\n")


def load_tasks(path: str) -> list[ForecastTask]:
    with open(path, encoding="utf-8") as f:
        return [ForecastTask.from_json(line) for line in f if line.strip()]


class TaskBuilder:
    def __init__(self, world: World, seed: int = 0):
        self.w = world
        self.rng = np.random.default_rng(seed)

    def _classify(self, target_id: str, t: int) -> tuple[str, list[str], dict]:
        sibs = [s for s in self.w.index.siblings(target_id, t) if self.w.cache.at(s, t) is not None]
        if not sibs:
            return "isolated", [], {}
        same, dim = self.w.ladder_siblings(target_id, sibs)
        if dim:
            return "ladder", sibs, {"ladder_dim": dim, "ladder_siblings": same}
        return "siblings", sibs, {}

    def build(self, n: int, modes: Sequence[str] = ("masked",), horizon_days: float = 7.0,
              start: Optional[int] = None, end: Optional[int] = None, min_history_days: int = 14,
              margin_days: float = 3.0, price_band: tuple = (0.03, 0.97), hide_event_frac: float = 0.2,
              strata_quota: Optional[dict] = None, max_attempts_factor: int = 60,
              market_filter=None, whole_days: bool = False,
              min_cum_volume: Optional[float] = None, allow_excluded: bool = False) -> list[ForecastTask]:
        """Sample tasks uniformly over (market, date), with optional per-stratum quotas.

        ``strata_quota`` like {"ladder": 0.34, "siblings": 0.33, "isolated": 0.33} balances
        strata so near-duplicate-rich ladders cannot dominate training.
        ``whole_days`` samples UTC midnights inside the eligible interval, including its last day.
        The interval comes from the world (:meth:`World.task_bounds`): a Kalshi world takes its end from the
        stated deadline, never from the last price or ``close_time``. ``min_cum_volume`` keeps tasks whose market
        had traded that much by the task date; only worlds with as-of volume support it.

        Raises :class:`~implied.forecaster.exclusions.ExcludedEventError` if a drawn task is on an event kept for
        evaluation (D-54, D-56). ``allow_excluded=True`` is only for tasks that will never train or fit anything.
        """
        for md in modes:
            if md not in MODES:
                raise ValueError(f"unknown mode {md!r}")
        w = self.w
        ids = [m for m in w.index.markets if market_filter is None or market_filter(m)]
        quota = None
        if strata_quota:
            tot = sum(strata_quota.values())
            quota = {k: int(round(n * v / tot)) for k, v in strata_quota.items()}
        counts: dict[str, int] = {}
        tasks: list[ForecastTask] = []
        seen = set()
        attempts = 0
        while len(tasks) < n and attempts < n * max_attempts_factor:
            attempts += 1
            m = ids[int(self.rng.integers(len(ids)))]
            mode = modes[int(self.rng.integers(len(modes)))]
            h = 0.0 if mode == "resolve" else horizon_days
            bounds = w.task_bounds(m, h, margin_days, min_history_days)
            if bounds is None:
                continue
            lo, hi = bounds
            if start is not None:
                lo = max(lo, start)
            if end is not None:
                hi = min(hi, end - int(h * DAY))
            if whole_days:
                first_day, last_day = (lo + DAY - 1) // DAY, hi // DAY
                if first_day > last_day:
                    continue
                t = int(self.rng.integers(first_day, last_day + 1)) * DAY
            else:
                if hi <= lo:
                    continue
                t = int(lo + self.rng.random() * (hi - lo))
                t -= t % DAY  # whole days keep tasks reproducible and de-duplicable
            if (m.id, t, mode) in seen or not w.task_open(m.id, t):
                continue
            if min_cum_volume is not None and w.cumulative_volume(m.id, t) < min_cum_volume:
                continue
            p_now = w.cache.at(m.id, t)
            if p_now is None or not (price_band[0] <= p_now <= price_band[1]):
                continue
            if mode == "resolve":
                if m.outcome is None:
                    continue
                truth = float(m.outcome)
            else:
                pt = w.cache.at(m.id, int(t + h * DAY), max_age=2 * DAY)
                if pt is None:
                    continue
                truth = pt
            stratum, sibs, meta = self._classify(m.id, t)
            hidden: list[str] = []
            if sibs and mode != "resolve" and self.rng.random() < hide_event_frac:
                stratum, hidden, meta = "hidden-event", list(sibs), {"hidden_stratum": stratum}
            if quota is not None:
                if counts.get(stratum, 0) >= quota.get(stratum, 0):
                    continue
            counts[stratum] = counts.get(stratum, 0) + 1
            seen.add((m.id, t, mode))
            if not allow_excluded:
                check_markets([m, *(w.markets[s] for s in hidden)], "TaskBuilder.build")
            meta.update({"event": m.series, "category": m.category, "price_at_as_of": p_now})
            tasks.append(ForecastTask(f"{mode}:{m.id}:{from_ts(t)[:10]}:h{h:g}", m.id, t, h, mode, stratum,
                                      hidden, truth, meta))
        return tasks


@dataclass
class Candidate:
    market_id: str
    title: str
    price: float
    change_7d: Optional[float]
    close: str
    same_event: bool
    similarity: float
    opened: Optional[int] = None  # first price time (resolves year-less titles); not rendered


@dataclass
class Context:
    """Everything a policy may see for one task. Built only through a :class:`View`."""

    task: dict  # ForecastTask.public()
    target_title: str
    target_rules: str
    target_close: str
    as_of: str
    target_history: Optional[dict]
    candidates: list
    target_opened: Optional[int] = None

    @property
    def allowed_ids(self) -> set:
        ids = {c.market_id for c in self.candidates}
        if self.task["mode"] in ("forecast", "resolve"):
            ids.add(self.task["target_id"])
        return ids

    def render(self, max_rules: int = 400) -> str:
        t = self.task
        what = {
            "masked": f"the TARGET's price on {self.as_of} + {t['horizon_days']:g} days. The target's own price is HIDDEN.",
            "forecast": f"the TARGET's price {t['horizon_days']:g} days after {self.as_of}. Its history is shown.",
            "resolve": "the probability that the TARGET resolves YES. Its current price is shown.",
        }[t["mode"]]
        lines = [f"AS-OF DATE: {self.as_of}", f"PREDICT: {what}",
                 f"TARGET: {self.target_title}", f"TARGET CLOSES: {self.target_close}",
                 f"TARGET RULES: {' '.join(self.target_rules.split())[:max_rules]}"]
        if self.target_history:
            h = self.target_history
            lines.append(f"TARGET PRICE: now {h['now']:.3f}; 7d ago {h['d7']}; 30d ago {h['d30']}")
        lines.append("")
        lines.append("MARKETS YOU MAY USE (id | title | price now | 7-day change | closes | same event as target?):")
        for c in self.candidates:
            ch = f"{c.change_7d:+.3f}" if c.change_7d is not None else "n/a"
            lines.append(f"{c.market_id} | {c.title} | {c.price:.3f} | {ch} | {c.close} | {'SAME-EVENT' if c.same_event else '-'}")
        return "\n".join(lines)


def build_context(world: World, task: ForecastTask, k: int = 30, max_siblings: int = 25) -> Context:
    """Candidates = same-event siblings (unless hidden) first, then TF-IDF neighbours open at as_of."""
    view = task.view(world)
    m = world.markets[task.target_id]
    excluded = set(view.hidden) | {task.target_id}
    sibs = [s for s in world.index.siblings(task.target_id, task.as_of) if s not in excluded][:max_siblings]
    hits = world.index.search(f"{m.title} {m.title} {(m.raw or {}).get('event_title', '')} {m.rules[:300]}",
                              task.as_of, k=k + len(sibs) + 5, exclude=excluded)
    order = sibs + [h for h, _ in hits if h not in sibs]
    sims = dict(hits)
    cands = []
    for mid in order:
        p = view.price(mid)
        if p is None:
            continue
        p7 = view.price(mid, task.as_of - 7 * DAY) if world.cache.first_ts(mid) <= task.as_of - 7 * DAY else None
        cm = world.markets[mid]
        cands.append(Candidate(mid, cm.title, p, None if p7 is None else p - p7, (from_ts(cm.close_time) or "")[:10],
                               mid in sibs, sims.get(mid, 0.0), world.cache.first_ts(mid)))
        if len(cands) >= k + len(sibs):
            break
    hist = None
    if task.target_visible:
        now = view.price(task.target_id)
        d7 = view.price(task.target_id, task.as_of - 7 * DAY)
        d30 = view.price(task.target_id, task.as_of - 30 * DAY)
        hist = {"now": now, "d7": None if d7 is None else round(d7, 3), "d30": None if d30 is None else round(d30, 3)}
    return Context(task.public(), m.title, m.rules, (from_ts(m.close_time) or "")[:10], (from_ts(task.as_of) or "")[:10],
                   hist, cands, world.cache.first_ts(task.target_id))
