"""Engine: plan + market store -> auditable report.

``Engine.run_plan`` is deterministic given a plan, a store and an as-of time,
which is what makes results reproducible and backtestable. ``Engine.ask`` adds
retrieval and an LLM (or human) planner in front of it.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from ..data.models import from_ts
from ..data.store import MarketStore
from ..logic.bounds import PricedEvent, check_coherence, exact_decomposition, probability_bounds
from ..logic.maxent import maxent_estimate
from ..logic.worlds import WorldSpace
from ..pricing.calibration import LogitRecalibrator, horizon_bucket
from ..pricing.quotes import Quote, quote_to_interval
from .structural import structural_estimate

__all__ = ["InputRecord", "Report", "Engine"]

YEAR = 365.25 * 86400


@dataclass
class InputRecord:
    symbol: str
    market_id: str
    title: str
    bid: Optional[float]
    ask: Optional[float]
    last: Optional[float]
    lo: float
    mid: float
    hi: float
    measure: str
    notes: list = field(default_factory=list)


@dataclass
class Report:
    question: str
    statement: str
    as_of: str
    kind: str
    mode: str  # identified | bounded | structural | refused
    inputs: list
    constraints: list
    coherence: dict
    bounds: Optional[tuple] = None
    decomposition: Optional[str] = None
    point: Optional[float] = None
    quantiles: Optional[dict] = None
    variance_share: Optional[dict] = None
    sensitivities: Optional[dict] = None
    caveats: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    plan: dict = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_text(self) -> str:
        L = [f"QUESTION   {self.question}"]
        if self.statement and self.statement != self.question:
            L.append(f"RESOLVES   {self.statement}")
        L.append(f"AS OF      {self.as_of}    MODE: {self.mode}")
        if self.mode == "refused":
            L += [f"REFUSED    {w}" for w in self.warnings]
            return "\n".join(L)
        if self.bounds is not None:
            lo, hi = self.bounds
            L.append(f"FORCED BY MARKETS + LOGIC   [{lo:.4f}, {hi:.4f}]")
        if self.decomposition:
            L.append(f"EXACT RECIPE               P = {self.decomposition}")
        if self.point is not None:
            L.append(f"POINT ESTIMATE             {self.point:.4f}")
        if self.quantiles:
            q = self.quantiles
            L.append(f"UNCERTAINTY                median {q['0.5']:.4f}, 90% [{q['0.05']:.4f}, {q['0.95']:.4f}]")
        if self.variance_share:
            v = self.variance_share
            L.append(f"VARIANCE FROM              markets {v['market']:.0%}, model parameters {v['parameters']:.0%}")
        if not self.coherence.get("coherent", True):
            L.append(f"INCOHERENT INPUTS          total violation {self.coherence['violation']:.4f} (minimally repaired)")
        L.append("INPUTS")
        for i in self.inputs:
            s = f"  {i['symbol']:<6} [{i['lo']:.3f}, {i['mid']:.3f}, {i['hi']:.3f}]  {i['title'][:70]}"
            if i["measure"] == "Q":
                s += "  (risk-neutral)"
            L.append(s)
        if self.sensitivities:
            L.append("SENSITIVITY dP/dP_input")
            for k, v in sorted(self.sensitivities.items(), key=lambda kv: -abs(kv[1])):
                L.append(f"  {k:<6} {v:+.3f}")
        if self.constraints:
            L.append("HARD CONSTRAINTS  " + "; ".join(self.constraints))
        for c in self.caveats:
            L.append(f"CAVEAT     {c}")
        for w in self.warnings:
            L.append(f"WARNING    {w}")
        return "\n".join(L)


class Engine:
    def __init__(self, store: MarketStore, recalibrator: Optional[LogitRecalibrator] = None,
                 rate: float = 0.04, q_widen: float = 3.0, n_samples: int = 400, seed: int = 0):
        self.store = store
        self.recal = recalibrator or LogitRecalibrator()
        self.rate, self.q_widen, self.n_samples, self.seed = rate, q_widen, n_samples, seed

    # ---------------------------------------------------------------- inputs
    def _input(self, atom, as_of: int, warnings: list) -> Optional[InputRecord]:
        m = self.store.get_market(atom.market_id, as_of=as_of)
        if m is None:
            warnings.append(f"{atom.symbol}: market {atom.market_id} not open at as-of; treated as latent")
            return None
        pp = self.store.price_at(m.id, as_of)
        if pp is None:
            q = Quote(bid=m.bid, ask=m.ask, last=m.last_price, volume=m.volume)
            age_h = 0.0
            if q.mid() is None:
                warnings.append(f"{atom.symbol}: no price at or before as-of; treated as latent")
                return None
            warnings.append(f"{atom.symbol}: no price history; using snapshot quote")
        else:
            age_h = max(0.0, (as_of - pp.ts) / 3600)
            q = Quote(bid=pp.bid, ask=pp.ask, last=pp.price, volume=m.volume, age_hours=age_h if age_h > 36 else 0.0)
        T = max(0.0, ((m.close_time or as_of) - as_of) / YEAR)
        iv = quote_to_interval(q, r=self.rate, T=T)
        lo, mid, hi = iv.lo, iv.mid, iv.hi
        notes = list(iv.notes)
        if not self.recal.is_identity():
            group = (m.category, horizon_bucket(T * 365.25))
            lo, hi = self.recal.transform_interval(lo, hi, group)
            mid = float(self.recal.transform(mid, group))
            notes.append(f"recalibrated ({group})")
        if atom.measure == "Q":
            lo = lo / self.q_widen if mid < 0.5 else lo
            hi = hi if mid < 0.5 else 1 - (1 - hi) / self.q_widen
            notes.append("risk-neutral input widened towards the real-world side")
        mid = min(max(mid, lo), hi)
        return InputRecord(atom.symbol, m.id, m.title, q.bid, q.ask, q.last, lo, mid, hi, atom.measure, notes)

    # ------------------------------------------------------------------- run
    def run_plan(self, plan, as_of: int, overrides: Optional[dict] = None, log: bool = True) -> Report:
        t0 = time.time()
        warnings: list = []
        statement = plan.operationalised.get("statement", plan.question)
        base = dict(question=plan.question, statement=statement, as_of=from_ts(as_of) or str(as_of),
                    kind=plan.kind, inputs=[], constraints=[c.formula for c in plan.constraints],
                    coherence={}, caveats=list(plan.caveats), plan=plan.to_dict())
        if plan.refused:
            return Report(mode="refused", warnings=[plan.operationalised.get("refusal_reason") or "refused"], **base)
        records = []
        for a in plan.priced_atoms():
            r = self._input(a, as_of, warnings)
            if r:
                records.append(r)
        if overrides:
            for r in records:
                if r.symbol in overrides:
                    v = float(overrides[r.symbol])
                    r.lo = r.mid = r.hi = v
                    r.notes.append("analyst override")
        events = [PricedEvent(r.symbol, r.lo, r.hi, r.mid, r.symbol,
                              weight=1.0 + math.log1p((self.store.get_market(r.market_id).volume or 0) / 1000))
                  for r in records]
        atoms = [a.symbol for a in plan.atoms]
        space = WorldSpace(atoms, [c.formula for c in plan.constraints])
        coh = check_coherence(space, events)
        base["inputs"] = [asdict(r) for r in records]
        base["coherence"] = {"coherent": coh.coherent, "violation": coh.violation, "adjustments": coh.adjustments}
        if plan.target_formula:
            b = probability_bounds(space, events, plan.target_formula)
            dec = exact_decomposition(space, events, plan.target_formula)
            point, _ = maxent_estimate(space, events, plan.target_formula)
            mode = "identified" if (dec is not None or b.identified) else "bounded"
            if mode == "bounded":
                warnings.append("point estimate is maximum-entropy within the bounds; treat the bounds as the answer")
            rep = Report(mode=mode, bounds=(b.lower, b.upper), decomposition=str(dec) if dec else None,
                         point=point if dec is None else dec.value({e.name: e.mid for e in events}),
                         warnings=warnings, **base)
        else:
            res = structural_estimate(space, events, plan.structural, n_samples=self.n_samples, seed=self.seed)
            rep = Report(mode="structural", bounds=(res.bounds.lower, res.bounds.upper) if res.bounds else None,
                         point=res.central, quantiles={str(k): v for k, v in res.quantiles.items()},
                         variance_share=res.variance_share, sensitivities=res.sensitivities,
                         warnings=warnings + res.notes, **base)
        rep.elapsed_s = round(time.time() - t0, 3)
        if log:
            self.store.log_prediction(int(time.time()), as_of, plan.question, plan.to_dict(), rep.to_dict())
        return rep

    def ask(self, question: str, as_of: int, planner, overrides: Optional[dict] = None) -> Report:
        plan = planner.plan(question, as_of)
        return self.run_plan(plan, as_of, overrides=overrides)
