"""GRPO plumbing: tasks -> prompt dataset, and completions -> rewards.

The reward function follows TRL's convention: ``f(prompts, completions, **columns)
-> list[float]``, where extra dataset columns (here ``task``) are passed as
keyword lists. It re-runs the executor on each completion's spec, so the reward
is computed exactly as in best-of-N evaluation.

GRPO in one paragraph: for each prompt, sample G completions, score each, and
use (r_i - mean(r)) / std(r) as the advantage. Completions better than their
siblings are reinforced, worse ones discouraged, and no value network is needed.
A KL penalty to the reference model (``beta``) stops the policy drifting into
degenerate text.
"""

from __future__ import annotations

import json
from typing import Callable, Optional, Sequence

from .exclusions import check_context, check_rows, check_tasks
from .executor import Executor
from .policies import parse_completion
from .prompts import PROMPT_VERSION, SYSTEM, USER
from .reward import INVALID_REWARD, baseline, kl, reward_from_prediction
from .tasks import ForecastTask, build_context
from .world import LeakError, World

__all__ = ["build_rows", "build_sft_rows", "balance_sft_rows", "write_dataset", "make_reward_fn", "completion_text"]


def build_rows(world: World, tasks: Sequence[ForecastTask], k: int = 30,
               allow_excluded: bool = False) -> list[dict]:
    """One row per task: a chat prompt plus the task (truth included, for the reward only). A task or candidate
    from an event kept for evaluation raises (D-54, D-56); ``allow_excluded=True`` is only for scoring prompts."""
    if not allow_excluded:
        check_tasks(tasks, "build_rows", world)
    rows = []
    for t in tasks:
        ctx = build_context(world, t, k=k)
        if not allow_excluded:
            check_context(world, ctx, "build_rows")
        rows.append({
            "prompt": [{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": USER.format(context=ctx.render())}],
            "task": t.to_json(),
            "stratum": t.stratum,
            "mode": t.mode,
            "prompt_version": PROMPT_VERSION,
        })
    return rows


def write_dataset(rows: Sequence[dict], path: str) -> None:
    """Write training rows. A row naming an event kept for evaluation raises before anything is written."""
    check_rows(rows, "write_dataset")
    with open(path, "w", encoding="utf-8", newline="\n") as f:  # LF on every OS: file hashes are compared
        for r in rows:
            f.write(json.dumps(r) + "\n")


def completion_text(c) -> str:
    """TRL passes conversational completions as [{"role": "assistant", "content": ...}]."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[0], dict):
        return "".join(m.get("content", "") for m in c)
    if isinstance(c, dict):
        return c.get("content", "")
    return str(c)


def make_reward_fn(world: World, k: int = 30, format_bonus: float = 0.05,
                   on_score: Optional[Callable] = None) -> Callable:
    """Build the reward function. Valid JSON earns a small bonus even when the forecast is poor,
    which gives a newly initialised policy a gradient towards well-formed specs.

    ``on_score(task, valid, reward, family)`` is called once per completion (monitoring only; it cannot change
    the reward). ``valid`` means the spec parsed, validated and executed."""
    ex = Executor(world)
    cache: dict = {}

    def reward_fn(prompts=None, completions=None, task=None, **_) -> list[float]:
        out = []
        for c, tj in zip(completions, task):
            t = ForecastTask.from_json(tj)
            if t.task_id not in cache:
                check_tasks([t], "reward", world)
                ctx = build_context(world, t, k=k)
                check_context(world, ctx, "reward")
                cache[t.task_id] = (ctx, baseline(world, t, ctx)[1])
            ctx, bp = cache[t.task_id]
            prop = parse_completion(completion_text(c), ctx)
            valid, family = False, None
            if prop.spec is None:
                out.append(INVALID_REWARD)
            else:
                family = prop.spec["family"]
                try:
                    p = ex.predict(prop.spec, t)
                except LeakError:
                    raise
                except Exception:
                    out.append(INVALID_REWARD + format_bonus)
                else:
                    valid = True
                    out.append(reward_from_prediction(t, p, bp, prop.spec) + format_bonus)
            if on_score is not None:
                on_score(t, valid, out[-1], family)
        return out

    reward_fn.__name__ = "forecast_reward"
    return reward_fn


def build_sft_rows(world: World, tasks: Sequence[ForecastTask], policies: Sequence, n: int = 8, k: int = 30,
                   min_gain: float = 0.0, balance: float = 2.0, seed: int = 0) -> list[dict]:
    """Expert-iteration warm start: for each *training* task, sample specs from the given policies,
    keep the best one by reward, and emit it as a supervised (prompt, completion) pair if it beats
    the baseline by ``min_gain``.

    Using the truth to pick the winner is fine here because these are historical training tasks;
    the model learns to write the kind of spec that wins. This is rejection-sampling fine-tuning
    (expert iteration), and it gives GRPO a policy that already writes valid specs.

    The winning completion text is re-parsed with :func:`parse_completion` (the same path a model's
    output takes), so every row is a completion that passes ``validate_spec`` for its context.

    ``balance``: cap every (mode, stratum, winning family) group at ``balance`` x the smallest
    group (see :func:`balance_sft_rows`). Without it, the commonest winner (usually ``ladder``)
    dominates, and a small model collapses to writing it everywhere (observed with Qwen2.5-0.5B:
    100% ladder specs after SFT).
    """
    check_tasks(tasks, "build_sft_rows", world)
    ex = Executor(world)
    rows = []
    for t in tasks:
        ctx = build_context(world, t, k=k)
        check_context(world, ctx, "build_sft_rows")
        bp = baseline(world, t, ctx)[1]
        best, best_r, best_src = None, min_gain, ""
        for pol in policies:
            for prop in pol.propose(ctx, n):
                if prop.spec is None:
                    continue
                try:
                    r = reward_from_prediction(t, ex.predict(prop.spec, t), bp, prop.spec)
                except LeakError:
                    raise
                except Exception:
                    continue
                if r > best_r:
                    best, best_r, best_src = prop.spec, r, getattr(pol, "name", "")
        if best is None:
            continue
        text = json.dumps(best)
        if parse_completion(text, ctx).spec is None:  # the completion must validate as model output
            continue
        rows.append({
            "prompt": [{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": USER.format(context=ctx.render())}],
            "completion": [{"role": "assistant", "content": text}],
            "reward": best_r, "stratum": t.stratum, "mode": t.mode, "family": best["family"],
            "task_id": t.task_id, "source": best_src, "prompt_version": PROMPT_VERSION,
        })
    return balance_sft_rows(rows, balance, seed) if balance else rows


def balance_sft_rows(rows: Sequence[dict], balance: float = 2.0, seed: int = 0) -> list[dict]:
    """Cap every (mode, stratum, family) group at ``balance`` x the smallest group, then shuffle (seeded)."""
    import random

    if not rows:
        return []
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["mode"], r["stratum"], r["family"]), []).append(r)
    cap = max(1, int(balance * min(len(g) for g in groups.values())))
    rng = random.Random(seed)
    out = []
    for key in sorted(groups):
        g = list(groups[key])
        rng.shuffle(g)
        out += g[:cap]
    rng.shuffle(out)
    return out
