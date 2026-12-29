"""Plans: the contract between the natural-language layer and the maths.

A plan is JSON (see the specification, Appendix A). :func:`validate_plan` turns
it into typed objects and rejects anything the engine cannot trust: unknown
market IDs (hallucinated markets), undeclared symbols, formulas that do not
parse, a structural target that is also priced, and so on. :class:`Planner`
wraps an LLM with retrieval, prompting, JSON extraction and one repair round.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..data.models import from_ts
from ..data.store import MarketStore
from ..inference.structural import Dependence, Driver, Interaction, StructuralModel
from ..logic.formula import Formula, FormulaError
from .llm import LLM
from .prompts import PLANNER_SYSTEM, PLANNER_USER, PROMPT_VERSION, REPAIR_USER
from .retrieval import Hit, retrieve_as_of

__all__ = ["AtomSpec", "ConstraintSpec", "Plan", "PlanError", "validate_plan", "extract_json", "Planner"]

_SYMBOL = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class PlanError(ValueError):
    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class AtomSpec:
    symbol: str
    market_id: Optional[str]
    meaning: str = ""
    measure: str = "P"


@dataclass
class ConstraintSpec:
    formula: str
    justification: str = ""


@dataclass
class Plan:
    question: str
    operationalised: dict
    atoms: list
    constraints: list
    target_formula: Optional[str]
    structural: Optional[StructuralModel]
    caveats: list = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    prompt_version: str = PROMPT_VERSION
    model_name: str = ""

    @property
    def refused(self) -> bool:
        return bool(self.operationalised.get("refuse"))

    @property
    def kind(self) -> str:
        return self.operationalised.get("kind", "probability")

    def priced_atoms(self) -> list[AtomSpec]:
        return [a for a in self.atoms if a.market_id]

    def to_dict(self) -> dict:
        d = dict(self.raw)
        d["_prompt_version"] = self.prompt_version
        d["_model"] = self.model_name
        return d


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model response (handles code fences and prose)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)) if start >= 0 else []:
        ch = text[i]
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise PlanError(["response contained no JSON object"])


def _num(x, name: str, errors: list, default: Optional[float] = None) -> float:
    if x is None and default is not None:
        return default
    try:
        return float(x)
    except (TypeError, ValueError):
        errors.append(f"{name} must be a number, got {x!r}")
        return default if default is not None else 0.0


def validate_plan(d: dict, known_market_ids: Optional[set] = None, model_name: str = "") -> Plan:
    errors: list[str] = []
    op = d.get("operationalised") or {}
    if not isinstance(op, dict):
        errors.append("operationalised must be an object")
        op = {}
    kind = op.get("kind", "probability")
    if kind not in ("probability", "expectation"):
        errors.append(f"operationalised.kind must be probability|expectation, got {kind!r}")
    refuse = bool(op.get("refuse"))

    atoms: list[AtomSpec] = []
    seen: set[str] = set()
    for i, a in enumerate(d.get("atoms") or []):
        sym = str(a.get("symbol", ""))
        if not _SYMBOL.match(sym):
            errors.append(f"atoms[{i}].symbol {sym!r} is not a valid identifier")
            continue
        if sym in seen:
            errors.append(f"duplicate symbol {sym!r}")
        seen.add(sym)
        mid = a.get("market_id")
        mid = None if mid in (None, "", "null") else str(mid)
        if mid and known_market_ids is not None and mid not in known_market_ids:
            errors.append(f"atom {sym!r} references unknown market_id {mid!r} (must be copied from candidates)")
        measure = str(a.get("measure", "P")).upper()
        if measure not in ("P", "Q"):
            errors.append(f"atom {sym!r} measure must be P or Q")
        atoms.append(AtomSpec(sym, mid, str(a.get("meaning", "")), measure))

    def check_formula(text: str, where: str) -> None:
        try:
            f = Formula(text)
        except FormulaError as e:
            errors.append(f"{where}: cannot parse {text!r}: {e}")
            return
        missing = set(f.atoms) - seen
        if missing:
            errors.append(f"{where}: undeclared symbols {sorted(missing)} in {text!r}")

    constraints: list[ConstraintSpec] = []
    for i, c in enumerate(d.get("constraints") or []):
        text = c.get("formula") if isinstance(c, dict) else str(c)
        if not text:
            errors.append(f"constraints[{i}] has no formula")
            continue
        check_formula(text, f"constraints[{i}]")
        constraints.append(ConstraintSpec(text, c.get("justification", "") if isinstance(c, dict) else ""))

    target_formula = d.get("target_formula") or None
    sdict = d.get("structural") or None
    structural = None
    if target_formula:
        check_formula(target_formula, "target_formula")
    if sdict:
        tgt = str(sdict.get("target", ""))
        by_sym = {a.symbol: a for a in atoms}
        if kind == "probability":
            if tgt not in by_sym:
                errors.append(f"structural.target {tgt!r} is not a declared atom")
            elif by_sym[tgt].market_id:
                errors.append(f"structural.target {tgt!r} must be latent (market_id null)")
        drivers = []
        for j, dr in enumerate(sdict.get("drivers") or []):
            s = str(dr.get("symbol", ""))
            if s not in by_sym:
                errors.append(f"structural.drivers[{j}].symbol {s!r} not declared")
            sd = _num(dr.get("effect_sd"), f"drivers[{j}].effect_sd", errors, 0.0)
            if sd < 0:
                errors.append(f"drivers[{j}].effect_sd must be >= 0")
            drivers.append(Driver(s, _num(dr.get("effect"), f"drivers[{j}].effect", errors), sd, str(dr.get("rationale", ""))))
        inters = []
        for j, x in enumerate(sdict.get("interactions") or []):
            for k in ("a", "b"):
                if x.get(k) not in by_sym:
                    errors.append(f"interactions[{j}].{k} {x.get(k)!r} not declared")
            inters.append(Interaction(str(x.get("a")), str(x.get("b")), _num(x.get("effect"), "interaction effect", errors, 0.0),
                                      _num(x.get("effect_sd"), "interaction sd", errors, 0.0)))
        deps = []
        for j, x in enumerate(sdict.get("dependence") or []):
            rho = _num(x.get("rho"), f"dependence[{j}].rho", errors, 0.0)
            if not -0.99 <= rho <= 0.99:
                errors.append(f"dependence[{j}].rho must be in [-0.99, 0.99]")
            for k in ("a", "b"):
                if x.get(k) not in by_sym:
                    errors.append(f"dependence[{j}].{k} {x.get(k)!r} not declared")
            deps.append(Dependence(str(x.get("a")), str(x.get("b")), rho))
        structural = StructuralModel(
            target=tgt, baseline=_num(sdict.get("baseline"), "structural.baseline", errors, 0.0),
            baseline_sd=_num(sdict.get("baseline_sd"), "structural.baseline_sd", errors, 0.0),
            drivers=drivers, interactions=inters, dependence=deps, kind=kind,
        )
    if not refuse:
        if bool(target_formula) == bool(sdict):
            errors.append("exactly one of target_formula or structural must be given (unless refusing)")
        if not any(a.market_id for a in atoms):
            errors.append("plan uses no priced markets; refuse instead")
    if errors:
        raise PlanError(errors)
    return Plan(
        question=str(d.get("question", "")), operationalised=op, atoms=atoms, constraints=constraints,
        target_formula=target_formula, structural=structural, caveats=list(d.get("caveats") or []),
        raw=d, model_name=model_name,
    )


def format_candidates(hits: Sequence[Hit], store: MarketStore, as_of: int, rules_chars: int = 220) -> str:
    lines = []
    for h in hits:
        m = h.market
        pp = store.price_at(m.id, as_of)
        mid = pp.mid() if pp else None
        mid_s = f"{mid:.3f}" if mid is not None else "n/a"
        close = (from_ts(m.close_time) or "")[:10]
        rules = " ".join(m.rules.split())[:rules_chars]
        lines.append(f"{m.id} | {m.title} | {mid_s} | {close} | {rules}")
    return "\n".join(lines)


class Planner:
    def __init__(self, llm: LLM, store: MarketStore, k: int = 40, retriever=None, max_repairs: int = 1):
        self.llm, self.store, self.k, self.retriever, self.max_repairs = llm, store, k, retriever, max_repairs
        self.last_prompt: str = ""
        self.last_hits: list[Hit] = []

    def plan(self, question: str, as_of: int, exclude: Sequence[str] = ()) -> Plan:
        hits = retrieve_as_of(self.store, question, as_of, k=self.k, retriever=self.retriever, exclude=exclude)
        self.last_hits = hits
        known = {h.market.id for h in hits}
        user = PLANNER_USER.format(question=question, as_of=(from_ts(as_of) or "")[:10],
                                   candidates=format_candidates(hits, self.store, as_of))
        self.last_prompt = user
        text = self.llm.complete(PLANNER_SYSTEM, user)
        for attempt in range(self.max_repairs + 1):
            try:
                d = extract_json(text)
                d.setdefault("question", question)
                return validate_plan(d, known, getattr(self.llm, "name", ""))
            except (PlanError, json.JSONDecodeError) as e:
                if attempt >= self.max_repairs:
                    raise
                errs = e.errors if isinstance(e, PlanError) else [str(e)]
                text = self.llm.complete(PLANNER_SYSTEM, REPAIR_USER.format(errors="\n".join(f"- {x}" for x in errs),
                                                                           previous=text[:6000]))
        raise PlanError(["unreachable"])  # pragma: no cover
