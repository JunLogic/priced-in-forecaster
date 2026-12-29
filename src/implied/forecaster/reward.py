"""Scores, baselines and the RL reward.

Loss: KL divergence from the truth y (a price in [0, 1], or a 0/1 outcome) to the
prediction p:

    KL(y || p) = y log(y/p) + (1 - y) log((1 - y)/(1 - p))

It is a proper scoring rule for soft labels, zero at p = y, and it penalises
confident misses in the tails, where a 2c-versus-0.2c error matters. For 0/1
truths it equals the log loss.

Reward = KL(baseline) - KL(model), clipped to [-1, 1], minus a small complexity
penalty. Invalid or crashing specs get -1. GRPO normalises rewards within each
group of samples for the same task, so only the ordering within a task matters
for learning, and per-task difficulty cancels out.

Baselines:
* masked: ``nearest``, the price of the most text-similar market open at as_of;
* forecast: ``nochange``, the target's current price (the martingale forecast);
* resolve: ``market``, the target's current price (the crowd).
"""

from __future__ import annotations

import math
from typing import Optional

from .spec import spec_inputs
from .tasks import Context, ForecastTask
from .world import World

__all__ = ["kl", "brier", "baseline", "reward_from_prediction", "INVALID_REWARD"]

_EPS = 1e-4
INVALID_REWARD = -1.0


def kl(y: float, p: float) -> float:
    p = min(max(p, _EPS), 1 - _EPS)
    y = min(max(y, 0.0), 1.0)
    out = 0.0
    if y > 0:
        out += y * math.log(y / p)
    if y < 1:
        out += (1 - y) * math.log((1 - y) / (1 - p))
    return out


def brier(y: float, p: float) -> float:
    return (p - y) ** 2


def baseline(world: World, task: ForecastTask, ctx: Optional[Context] = None) -> tuple[str, float]:
    view = task.view(world)
    if task.mode in ("forecast", "resolve"):
        return ("nochange" if task.mode == "forecast" else "market"), float(view.price(task.target_id))
    if ctx is not None and ctx.candidates:
        best = max(ctx.candidates, key=lambda c: c.similarity)
        return "nearest", float(best.price)
    m = world.markets[task.target_id]
    hits = world.index.search(m.title, task.as_of, k=1, exclude=set(view.hidden) | {task.target_id})
    if hits:
        return "nearest", float(view.price(hits[0][0]))
    return "prior", 0.5


def reward_from_prediction(task: ForecastTask, p: Optional[float], base_p: float, spec: Optional[dict] = None,
                           complexity_free: int = 6, complexity_cost: float = 0.002) -> float:
    if p is None or task.truth is None:
        return INVALID_REWARD
    r = kl(task.truth, base_p) - kl(task.truth, p)
    if spec is not None:
        n = len(spec_inputs(spec))
        r -= complexity_cost * max(0, n - complexity_free)
    return float(max(-1.0, min(1.0, r)))
