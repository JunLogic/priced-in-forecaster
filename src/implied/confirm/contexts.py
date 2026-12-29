"""Clue-only contexts for the cohort tasks, and the V baseline on them (D-64b).

A task's context shows only the pairs Haiku labelled CLUE after the D-60 merge (structural keys and Haiku
EQUIVALENT/BOUND removed; UNRELATED not shown), with each clue's question text, its price at the as-of date and its
strength: the compact v3 inputs of the signal test. Prices are read through the task's :class:`KalshiView`, so a read
after the as-of or of a hidden market raises. Nothing here reads a truth, an outcome or a settlement.

V is heuristic v1.2 (d20cf8a constants, Polymarket fits, unchanged) run on the same clue-only context. It still parses
ladders from titles.
"""

from __future__ import annotations

import re
from dataclasses import replace

from implied.forecaster.executor import ExecError, Executor
from implied.forecaster.policies import HeuristicPolicy
from implied.forecaster.tasks import ForecastTask, build_context

K = 20
CRYPTO = re.compile(r"\b(bitcoin|btc|ethereum|eth|ether|crypto\w*|solana|sol|dogecoin|doge|xrp|ripple|litecoin|"
                    r"stablecoin\w*|tether|usdc|coinbase|binance|altcoin\w*|memecoin\w*|token|nft)\b", re.I)


def is_crypto(title: str, series: str = "") -> bool:
    return bool(CRYPTO.search(f"{title} {series}"))


def clue_ids(merged_context: dict) -> list:
    """The candidates labelled CLUE, in the merged (nearest-first) order, with their strengths."""
    return [(c["id"], c["strength"]) for c in merged_context["candidates"] if c["label"] == "CLUE"]


def heuristic_v12(world, executor: Executor, policy: HeuristicPolicy, task: ForecastTask, ctx):
    """(prediction, used the nearest-clue fallback). As ``scripts/signal_test/baselines.heuristic``."""
    spec = policy.propose(ctx)[0].spec
    try:
        view = task.view(world)
        hidden = set(world.markets) - ctx.allowed_ids
        return executor.predict(spec, task, view=replace(view, hidden=view.hidden | hidden)), False
    except ExecError:
        nearest = max(ctx.candidates, key=lambda c: c.similarity, default=None)
        return (nearest.price if nearest else 0.5), True


def build_rows(world, tasks: list, tasks_body: dict, merged: dict) -> dict:
    """{task_id: row} for every task. ``tasks``: dicts of ``tasks.json``; ``tasks_body['contexts']`` and ``merged``
    ('contexts' of ``labels_merged.json``) give the candidates and the labels."""
    executor, policy = Executor(world), HeuristicPolicy(version="v1.2")
    rows = {}
    for d in tasks:
        task = ForecastTask(**d)
        full = build_context(world, task, k=K)
        shown = {c.market_id: c for c in full.candidates}
        built = tasks_body["contexts"][task.task_id]
        names = {c["id"] for c in built["candidates"]} | {k["id"] for k in built["removed_keys"]}
        if set(shown) != names:
            raise ValueError(f"{task.task_id}: the rebuilt context differs from the frozen candidate list")
        mine = merged[task.task_id]
        if mine["target_id"] != task.target_id or mine["unlabelled"]:
            raise ValueError(f"{task.task_id}: merged labels do not match the task")
        clues = [{"id": cid, "question": world.markets[cid].title, "price": shown[cid].price, "strength": s}
                 for cid, s in clue_ids(mine)]
        keep = {c["id"] for c in clues}
        ctx = replace(full, candidates=[c for c in full.candidates if c.market_id in keep])
        p, fallback = heuristic_v12(world, executor, policy, task, ctx)
        target = world.markets[task.target_id]
        rows[task.task_id] = {
            "task_id": task.task_id, "target_id": task.target_id, "event": task.meta["event"], "stratum": task.stratum,
            "category": task.meta["category"], "structure_class": task.meta.get("structure_class"),
            "as_of": task.as_of, "as_of_date": full.as_of, "question": target.title,
            "crypto": is_crypto(target.title, task.meta["event"]), "clues": clues,
            "v": {"p": float(p), "fallback": bool(fallback)}}
    return rows
