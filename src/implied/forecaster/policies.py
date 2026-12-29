"""Policies propose model specs for a :class:`Context`.

* :class:`HeuristicPolicy`: a hand-written expert. Ladder if there are ladder
  siblings, partition for candidate fields, otherwise copy the nearest market.
  It is the bar an LLM policy has to clear.
* :class:`RandomPolicy`: samples diverse valid specs. It is used to measure how
  much plan *choice* matters (the best-of-N headroom) before any LLM is involved.
* :class:`LLMPolicy`: the parent model. It prompts any
  :class:`implied.nl.llm.LLM` and parses and validates the JSON.

A policy sees only the context: titles, rules, prices at as_of. Never truths,
never hidden markets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

import numpy as np

from ..data.models import to_ts
from ..nl.planner import PlanError, extract_json
from .ladder import ladder_dimension, parse_key
from .prompts import SYSTEM, USER
from .shrinkage import SHRINK_CONFIGS, wrap_spec
from .spec import SpecError, validate_spec
from .tasks import Context

__all__ = ["Proposal", "Policy", "HeuristicPolicy", "RandomPolicy", "LLMPolicy", "parse_completion"]


@dataclass
class Proposal:
    spec: Optional[dict]
    raw: str = ""
    error: str = ""


class Policy(Protocol):
    name: str

    def propose(self, ctx: Context, n: int) -> list[Proposal]: ...  # pragma: no cover


_THINK = re.compile(r"<think>.*?</think>", re.S)


def parse_completion(text: str, ctx: Context) -> Proposal:
    """Strip reasoning blocks, extract the JSON object and validate it against the context."""
    body = _THINK.sub("", text or "")
    try:
        d = extract_json(body)
        spec = validate_spec(d, ctx.allowed_ids, ctx.task["mode"], ctx.task["target_id"])
        return Proposal(spec, text)
    except (PlanError, SpecError, ValueError) as e:
        return Proposal(None, text, str(e)[:300])


def _ladder_rungs(ctx: Context) -> tuple[list[str], Optional[str]]:
    tk = parse_key(ctx.target_title, to_ts(ctx.target_close), ctx.target_opened)
    same = [c for c in ctx.candidates if c.same_event]
    keys = {c.market_id: parse_key(c.title, to_ts(c.close), c.opened) for c in same}
    rungs = [c.market_id for c in same if keys[c.market_id].template == tk.template]
    dim = ladder_dimension([tk] + [keys[r] for r in rungs]) if rungs else None
    return rungs, dim


class HeuristicPolicy:
    """``version="v1.1"`` (the default) is the registered heuristic, unchanged. ``version="v1.2"`` adds the shrink
    rule frozen in ``forecaster.shrinkage.SHRINK_CONFIGS`` (D-45, chosen on train only; masked mode only), written
    in the existing spec language (``shrink`` or ``ensemble`` with a ``prior``)."""

    def __init__(self, version: str = "v1.1"):
        if version not in SHRINK_CONFIGS:
            raise ValueError(f"unknown heuristic version {version!r}; known: {sorted(SHRINK_CONFIGS)}")
        self.version = version
        self.shrink = SHRINK_CONFIGS[version]
        self.name = "heuristic" if self.shrink is None else f"heuristic-{version}"

    def _structural(self, ctx: Context) -> dict:
        rungs, dim = _ladder_rungs(ctx)
        if dim:
            return {"family": "ladder", "inputs": rungs, "dimension": dim}
        same = [c for c in ctx.candidates if c.same_event]
        if same:
            total = sum(c.price for c in same)
            if total <= 1.05:
                return {"family": "partition", "inputs": [c.market_id for c in same], "complete": len(same) < 20,
                        "residual_share": 0.5}
        if ctx.candidates:
            best = max(ctx.candidates, key=lambda c: c.similarity)
            return {"family": "copy", "input": best.market_id}
        return {"family": "prior", "p": 0.2}

    def propose(self, ctx: Context, n: int = 1) -> list[Proposal]:
        s = self._structural(ctx)
        if ctx.task["mode"] != "masked":
            s = {"family": "nochange"} if s["family"] in ("copy", "prior") else {"family": "blend", "anchor": s, "kappa": None}
        spec = validate_spec(s, ctx.allowed_ids, ctx.task["mode"], ctx.task["target_id"])
        if self.shrink is not None and ctx.task["mode"] == "masked":
            spec = wrap_spec(spec, self.shrink, ctx)
        return [Proposal(spec, self.name) for _ in range(n)]


class RandomPolicy:
    """Diverse valid specs; a proposal distribution for best-of-N headroom tests."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def _masked(self, ctx: Context, depth: int = 0) -> dict:
        r = self.rng
        cands = sorted(ctx.candidates, key=lambda c: -c.similarity)
        top = [c.market_id for c in cands[:8]] or [c.market_id for c in ctx.candidates[:8]]
        rungs, dim = _ladder_rungs(ctx)
        same = [c.market_id for c in ctx.candidates if c.same_event]
        options = ["copy", "linear", "prior"] + (["ladder"] * 2 if dim else []) + (["partition"] if same else [])
        if depth == 0:
            options.append("ensemble")
        fam = options[int(r.integers(len(options)))] if top else "prior"
        if fam == "copy":
            spec = {"family": "copy", "input": top[int(r.integers(min(5, len(top))))], "complement": bool(r.random() < 0.1)}
        elif fam == "linear":
            k = int(r.integers(1, min(4, len(top)) + 1))
            ids = list(r.choice(top, size=k, replace=False))
            spec = {"family": "linear", "inputs": ids, "weights": [float(np.clip(r.normal(1 / k, 0.3), -5, 5)) for _ in ids],
                    "intercept": float(r.normal(0, 0.3))}
        elif fam == "ladder":
            k = int(r.integers(1, len(rungs) + 1))
            spec = {"family": "ladder", "inputs": list(r.choice(rungs, size=k, replace=False)), "dimension": dim,
                    "extrapolation": ["constant", "damped", "flat"][int(r.integers(3))]}
        elif fam == "partition":
            spec = {"family": "partition", "inputs": same, "complete": bool(r.random() < 0.5),
                    "residual_share": float(r.uniform(0.2, 0.8))}
        elif fam == "ensemble":
            spec = {"family": "ensemble", "components": [self._masked(ctx, 1), self._masked(ctx, 1)],
                    "weights": [1.0, float(r.uniform(0.3, 3))]}
        else:
            spec = {"family": "prior", "p": float(np.clip(r.beta(1, 3), 0.01, 0.99))}
        if r.random() < 0.3:
            spec["shrink"] = float(r.uniform(0, 0.3))
        return spec

    def _with_history(self, ctx: Context) -> dict:
        r = self.rng
        top = [c.market_id for c in sorted(ctx.candidates, key=lambda c: -c.similarity)[:6]]
        u = r.random()
        if u < 0.25:
            return {"family": "nochange"}
        if u < 0.65:
            return {"family": "blend", "anchor": self._masked(ctx, 1), "kappa": None if r.random() < 0.6 else float(r.uniform(0, 1))}
        k = int(r.integers(0, min(3, len(top)) + 1))
        feats = [["gap"], ["momentum"], ["gap", "momentum"]][int(r.integers(3))]
        return {"family": "ridge", "inputs": list(r.choice(top, size=k, replace=False)) if k else [], "features": feats,
                "self_momentum": True, "alpha": float(10 ** r.uniform(-1, 2))}

    def propose(self, ctx: Context, n: int) -> list[Proposal]:
        out = []
        for _ in range(n):
            s = self._masked(ctx) if ctx.task["mode"] == "masked" else self._with_history(ctx)
            try:
                out.append(Proposal(validate_spec(s, ctx.allowed_ids, ctx.task["mode"], ctx.task["target_id"]), "random"))
            except SpecError as e:
                out.append(Proposal(None, "random", str(e)))
        return out


class LLMPolicy:
    def __init__(self, llm, name: Optional[str] = None):
        self.llm = llm
        self.name = name or f"llm:{getattr(llm, 'name', 'model')}"

    def prompt(self, ctx: Context) -> tuple[str, str]:
        return SYSTEM, USER.format(context=ctx.render())

    def propose(self, ctx: Context, n: int) -> list[Proposal]:
        system, user = self.prompt(ctx)
        out = []
        for _ in range(n):
            try:
                text = self.llm.complete(system, user)
            except Exception as e:  # network / server errors count as invalid samples
                out.append(Proposal(None, "", f"llm error: {e}"[:300]))
                continue
            out.append(parse_completion(text, ctx))
        return out
