"""The app pipeline: ``ask`` (question -> Answer) and ``recompute`` (Answer + patch -> Answer).

ask: parse (LLM or rules) -> retrieve as of t (BM25 per as-of, siblings) -> label (LLM event
judgement + rule rungs) -> plan (validated candidate specs) -> evaluate -> Answer with
* a range (D-17): input band from bid/ask (or a spread proxy: 2c, 4c if stale) pushed through
  the selected model, widened to cover every valid candidate; Fréchet bounds for and/or;
* sensitivities (D-19): central differences of the selected model in each input price and knob;
* a templated "how" sentence, warnings, and provenance (D-21).

recompute is pure: it needs only the Answer and the patch (no store, no LLM), so a saved
scenario re-runs identically and edits take milliseconds. Structural ops need ``refit``.
"""

from __future__ import annotations

import time
import uuid
from datetime import date, datetime, timezone
from typing import Optional

from ..forecaster.spec import validate_spec
from . import PROMPT_VERSION
from .calibration import RECONSTRUCTION_PADDING
from .data import AppView, MarketData
from .execute import ExecError, evaluate, frechet
from .heuristic import fallback_candidate
from .label import label_candidates
from .parse import parse_llm, parse_rules
from .planner import plan as make_plan
from .provenance import code_commit
from .retrieve import retrieve
from .schemas import (Answer, Assumption, Candidate, EditPatch, InputRow, ParsedQuestion, Provenance,
                      RelationLabel)

__all__ = ["Pipeline", "recompute", "PatchError", "StructuralEdit", "SPREAD_PROXY", "proxy_half_spread"]

SPREAD_PROXY = 0.02  # max half-width when no order book is known (as-of mode); see proxy_half_spread
HEURISTIC_WARNING = "Heuristic estimate, lower confidence"
_REL_ORDER = {"exact": 0, "complement": 1, "same_event_other_deadline": 2, "same_event_other_threshold": 2,
              "exclusive_sibling": 3, "implies_target": 4, "implied_by_target": 4, "related": 5, "unrelated": 6}


class PatchError(ValueError):
    """A patch refers to something the answer does not have, or a value out of range (-> HTTP 422)."""


class StructuralEdit(PatchError):
    """The patch changes the model structure: use refit (explicit confirmation, D-18)."""


def proxy_half_spread(p: float, stale: bool = False) -> float:
    """Half-spread when no book is known: 2c mid-range, tighter near 0/1 (Polymarket ticks), x2 if stale."""
    hw = max(0.005, min(SPREAD_PROXY, 0.25 * min(p, 1 - p)))
    return hw * (2 if stale else 1)


def _dt(ts: Optional[int]) -> Optional[datetime]:
    return None if ts is None else datetime.fromtimestamp(int(ts), tz=timezone.utc)


def _fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "n/a"
    return f"{p * 100:.1f}%" if p < 0.1 or p > 0.9 else f"{p * 100:.0f}%"


def _fmt_rung(v, dim: str) -> str:
    if dim == "date":
        d = datetime.fromtimestamp(float(v), tz=timezone.utc)
        return f"{d.day} {d:%b} {d.year}"  # = strftime("%-d %b %Y"), which raises on Windows
    v = float(v)
    for s, u in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= s:
            return f"{v / s:g}{u}"
    return f"{v:g}"


# ------------------------------------------------------------------ answer assembly
def _prices(ans_inputs: list[InputRow]) -> dict:
    return {r.market_id: r.price for r in ans_inputs if r.price is not None}


def _knobs(assumptions: list[Assumption]) -> dict:
    return {a.name: a.value for a in assumptions}


def _cand_inputs(c: Candidate) -> list[str]:
    s = c.spec
    if c.family == "copy":
        return [s["input"]]
    if c.family == "ladder":
        return list(s["inputs"])
    if c.family == "partition":
        return list(dict.fromkeys(list(c.meta.get("field", s["inputs"]))))
    if c.family == "logic":
        out = []
        for p in c.meta["parts"]:
            out += _cand_inputs(Candidate.model_validate(p))
        return out
    return []


def _how(c: Optional[Candidate], rows: dict, q: ParsedQuestion, knobs: dict) -> str:
    if c is None:
        return "No market prices this question or a structural relative of it, so there is no number. " \
               "The nearest markets are listed; you can enter your own prior."
    neg = c.meta.get("negate")
    pre = "1 minus " if neg else ""

    def name(mid):
        r = rows.get(mid)
        return f"'{r.title}' ({_fmt_p(r.price)}, {r.venue.capitalize()})" if r else mid

    if c.meta.get("heuristic"):
        if c.family == "copy":
            return f"The heuristic uses the closest related quote, {name(c.spec['input'])}."
        ids = [m for m in _cand_inputs(c) if not rows[m].user_excluded]
        return f"The heuristic fits a {c.family} from {len(ids)} related market quotes."
    if c.family == "copy":
        mid = c.spec["input"]
        if c.meta.get("role") == "monotone_bound":
            return f"Zero hazard between the deadlines gives the {c.meta['bound_side']} bound, {name(mid)}."
        if c.spec.get("complement"):
            return f"1 minus the opposite market {name(mid)}."
        tail = ""
        r = rows.get(mid)
        if r is not None and r.rule_match == "mismatch":
            tail = f" Caution: {r.note}."
        return f"{'1 minus' if neg else 'Copied from'} the matching market {name(mid)}.{tail}"
    if c.family == "ladder":
        m = c.meta
        dim = m["dim"]
        rungs = sorted((x for x in c.spec["inputs"] if x in rows and not rows[x].user_excluded), key=lambda x: m["rungs"][x])
        t = m["target"]
        if m.get("min_rungs") == 1:
            mid = rungs[0]
            if m["extrapolated"]:
                tail = knobs.get("extrapolation", 1.0)
                assumption = f"using {tail:.0%} of the fitted hazard beyond the rung"
            else:
                weight = knobs.get("hazard_interp", 1.0)
                assumption = f"with {weight:.0%} weight on constant hazard and {1-weight:.0%} on linear probability"
            return (f"Estimated from {name(mid)} and the as-of date, {assumption}. "
                    f"The rung price is a monotonicity {m['bound_side']} bound.")
        below = [x for x in rungs if m["rungs"][x] <= t]
        above = [x for x in rungs if m["rungs"][x] > t]
        word = "deadline" if dim == "date" else "threshold"
        venue = rows[rungs[0]].venue.capitalize() if rungs[0] in rows else ""

        def rung(x):
            return f"{_fmt_rung(m['rungs'][x], dim)} ({_fmt_p(rows[x].price if x in rows else None)})"

        if below and above:
            core = f"Interpolated between the {rung(below[-1])} and {rung(above[0])} {venue} {word} markets"
        elif below:
            core = f"Extrapolated beyond the last {venue} {word} rung, {rung(below[-1])}"
        else:
            core = f"Extrapolated before the first {venue} {word} rung, {rung(above[0])}"
        if dim == "date":
            assume = "assuming a constant hazard between rungs" if not m.get("survival") else \
                "treating the 'continues through' rungs as survival and assuming a constant hazard between them"
            weight = knobs.get("hazard_interp", 1)
            if above and weight < 1:
                assume = ("assuming probability changes linearly between rungs" if weight == 0 else
                          f"blending constant-hazard ({weight:.0%}) and linear-probability interpolation")
        else:
            assume = "with a monotone fit in log-odds across thresholds"
        text = f"{pre.capitalize()}{core.lower() if pre else core}, {assume}."
        mismatch = next((rows[mid].note for mid in rungs if rows[mid].rule_match == "mismatch"), "")
        return f"{text} Related estimate only. {mismatch}" if mismatch else text
    if c.family == "partition":
        field = [mid for mid in c.meta["field"] if mid in rows and not rows[mid].user_excluded]
        named = [mid for mid in c.meta.get("named", []) if mid in field]
        tot = sum(rows[mid].price for mid in field)
        if c.meta.get("bucket"):
            estimate = ("the residual of the other quoted buckets" if c.meta.get("unlisted") else
                        "the quoted probability of the requested bucket, corrected for overround")
            return f"Uses {pre}{estimate} in a field of {len(field)} mutually exclusive quoted buckets."
        if c.meta.get("unlisted"):
            return (f"The {len(field)} included alternatives sum to {_fmt_p(tot)}. "
                    "The model assigns the remaining probability to the named alternative.")
        if c.meta.get("mode") == "listed_others":
            return f"Sum of the other listed alternatives in a {len(field)}-market field (field total " \
                   f"{_fmt_p(tot)}), corrected for overround."
        return (f"1 minus the named alternatives ({', '.join(name(x) for x in named)}) in a "
                f"{len(field)}-market mutually exclusive field (field total {_fmt_p(tot)}), corrected "
                "for overround.")
    if c.family == "logic":
        op = "and" if c.meta["op"] == "and" else "or"
        parts = []
        for letter, pc in zip("AB", c.meta["parts"]):
            ins = _cand_inputs(Candidate.model_validate(pc))
            if pc["family"] == "copy" and ins:
                parts.append(f"{letter} = {name(ins[0])}")
            else:
                parts.append(f"{letter} = a {pc['family']} over {len(ins)} markets ({_fmt_p(pc.get('p'))})")
        return (f"P(A {op} B) with {'; '.join(parts)}. Only the Fréchet bounds follow from the prices; the point "
                "estimate assumes the dependence set by rho (0 = independent).")
    if c.family == "prior":
        return "Your own prior: not market-implied."
    return c.why


def _finish(ans: Answer) -> Answer:
    """Evaluate every candidate, then range, bounds, sensitivities, how, roles. In place."""
    t0 = time.perf_counter()
    prices = _prices(ans.inputs)
    knobs = _knobs(ans.assumptions)
    excl = frozenset(r.market_id for r in ans.inputs if r.user_excluded)
    for c in ans.candidates:
        try:
            c.p = evaluate(c, prices, knobs, excl)
            c.valid = True
        except (ExecError, ValueError, KeyError):
            c.p, c.valid = None, False
    valid = [c for c in ans.candidates if c.valid]
    sel = next((c for c in valid if c.id == ans.selected), None)
    if sel is None and valid:
        sel = valid[0]
        ans.selected = sel.id
    rows = {r.market_id: r for r in ans.inputs}
    used = set(_cand_inputs(sel)) - excl if sel else set()
    for r in ans.inputs:
        r.role = "excluded" if r.user_excluded else ("used" if r.market_id in used else "considered")
        r.sensitivity = 0.0
    for a in ans.assumptions:
        a.sensitivity = 0.0
    ans.warnings = [w for w in ans.warnings if w != HEURISTIC_WARNING]
    if sel is None:
        ans.p, ans.range, ans.spread, ans.bounds = None, None, None, None
        ans.how = _how(None, rows, ans.question, knobs)
        if ans.case != "no_basis":
            ans.case = "no_basis"
        return ans
    ans.p = sel.p
    if sel.meta.get("heuristic"):
        ans.case = "fallback"
        ans.warnings.append(HEURISTIC_WARNING)
    elif sel.family == "copy" and not sel.meta.get("bound_side"):
        ans.case = "direct"
    else:
        ans.case = "no_basis" if sel.family == "prior" else "structural"

    def f(pr, kn=knobs):
        return evaluate(sel, pr, kn, excl)

    lo_b = hi_b = sel.p
    if sel.family != "prior":
        h = 0.01
        bumped_lo, bumped_hi = dict(prices), dict(prices)
        for mid in used:
            p0 = prices.get(mid)
            if p0 is None:
                continue
            up, dn = dict(prices), dict(prices)
            up[mid], dn[mid] = min(p0 + h, 0.9999), max(p0 - h, 0.0001)
            try:
                d = (f(up) - f(dn)) / (up[mid] - dn[mid])
            except (ExecError, ValueError):
                d = 0.0
            rows[mid].sensitivity = round(d, 4)
            r = rows[mid]
            if r.bid is not None and r.ask is not None and r.ask >= r.bid:
                lo_q, hi_q = r.bid, r.ask
                if r.overridden:
                    hw = max((r.ask - r.bid) / 2, 0.005)
                    lo_q, hi_q = p0 - hw, p0 + hw
            else:
                hw = proxy_half_spread(p0, r.stale)
                lo_q, hi_q = p0 - hw, p0 + hw
            lo_q, hi_q = max(lo_q, 0.0001), min(hi_q, 0.9999)
            bumped_lo[mid], bumped_hi[mid] = (lo_q, hi_q) if d >= 0 else (hi_q, lo_q)
        try:
            lo_b, hi_b = f(bumped_lo), f(bumped_hi)
        except (ExecError, ValueError):
            pass
        for a in ans.assumptions:
            step = max(a.step, 1e-3)
            kup, kdn = dict(knobs), dict(knobs)
            kup[a.name], kdn[a.name] = min(a.value + step, a.max), max(a.value - step, a.min)
            if kup[a.name] == kdn[a.name]:
                continue
            try:
                a.sensitivity = round((f(prices, kup) - f(prices, kdn)) / (kup[a.name] - kdn[a.name]), 4)
            except (ExecError, ValueError):
                pass
    ps = [c.p for c in valid if c.family != "prior"] + [lo_b, hi_b, sel.p]
    padding = ans.reconstruction_padding if sel.family != "prior" else 0.0
    ans.spread = (round(max(min(ps), 0.0), 4), round(min(max(ps), 1.0), 4))
    ans.range = (round(max(min(ps) - padding, 0.0), 4), round(min(max(ps) + padding, 1.0), 4))
    ans.bounds = None
    if side := sel.meta.get("bound_side"):
        p_rung = prices[sel.spec["input"] if sel.family == "copy" else sel.spec["inputs"][0]]
        ans.bounds = (p_rung, 1.0) if side == "lower" else (0.0, p_rung)
    if sel.family == "logic":
        part_ps = [evaluate(Candidate.model_validate(pc), prices, knobs, excl) for pc in sel.meta["parts"]]
        lo, hi = frechet(part_ps, sel.meta["op"])
        ans.bounds = (round(lo, 4), round(hi, 4))
    ans.how = _how(sel, rows, ans.question, knobs)
    ans.timings["finish_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return ans


# ------------------------------------------------------------------ recompute
def recompute(answer: Answer, patch: EditPatch) -> Answer:
    """Apply a non-structural patch and re-evaluate. Raises PatchError / StructuralEdit."""
    if patch.structural:
        raise StructuralEdit("this edit changes the model's inputs: confirm it with Refit")
    ans = answer.model_copy(deep=True)
    rows = {r.market_id: r for r in ans.inputs}
    knobs = {a.name: a for a in ans.assumptions}
    for op in patch.ops:
        if op.op in ("set_price", "reset_price", "exclude", "include") and op.market_id not in rows:
            raise PatchError(f"{op.op}: market {op.market_id!r} is not an input of this answer")
        if op.op == "set_price":
            r = rows[op.market_id]
            if r.original_price is None:
                r.original_price = r.price
            r.price, r.overridden = op.value, True
        elif op.op == "reset_price":
            r = rows[op.market_id]
            if r.original_price is not None:
                r.price = r.original_price
            r.overridden = False
        elif op.op == "exclude":
            rows[op.market_id].user_excluded = True
        elif op.op == "include":
            rows[op.market_id].user_excluded = False
        elif op.op == "set_assumption":
            if op.name == "prior" and ans.case == "no_basis" and "prior" not in knobs:
                if not 0.0 <= op.value <= 1.0:
                    raise PatchError("prior must be in [0, 1]")
                ans.candidates = [c for c in ans.candidates if c.family != "prior"] + [
                    Candidate(id="prior", family="prior", spec=validate_spec({"family": "prior", "p": min(max(op.value, 0.0005), 0.9995)}, set(rows), "masked"),
                              why="user-entered prior (not market-implied)")]
                ans.selected = "prior"
                if "your own prior, not market-implied" not in " ".join(ans.warnings):
                    ans.warnings.append("This number is your own prior, not market-implied.")
                continue
            if op.name == "prior":
                for c in ans.candidates:
                    if c.family == "prior":
                        if not 0.0 <= op.value <= 1.0:
                            raise PatchError("prior must be in [0, 1]")
                        c.spec = validate_spec({"family": "prior", "p": min(max(op.value, 0.0005), 0.9995)}, set(rows), "masked")
                continue
            a = knobs.get(op.name)
            if a is None:
                raise PatchError(f"unknown assumption {op.name!r}; this answer has {sorted(knobs)}")
            if not (a.min <= op.value <= a.max):
                raise PatchError(f"{op.name}={op.value} outside [{a.min}, {a.max}]")
            a.value = op.value
        elif op.op == "select_candidate":
            c = next((c for c in ans.candidates if c.id == op.id), None)
            if c is None:
                raise PatchError(f"no candidate {op.id!r}")
            ans.selected = op.id
    t0 = time.perf_counter()
    _finish(ans)
    if ans.selected and not any(c.id == ans.selected and c.valid for c in ans.candidates):
        raise PatchError("that edit leaves the selected model without enough inputs")
    ans.scenario = True
    ans.id = uuid.uuid4().hex[:12]
    ans.timings = {"recompute_ms": round((time.perf_counter() - t0) * 1000, 2)}
    return ans


# ------------------------------------------------------------------ pipeline
class Pipeline:
    def __init__(self, data: MarketData, llm=None, seed: int = 0, top_k: int = 30, embedder=None,
                 store_label: Optional[str] = None, reconstruction_padding: float = RECONSTRUCTION_PADDING):
        self.data, self.llm, self.seed, self.top_k, self.embedder = data, llm, seed, top_k, embedder
        self.store_label = store_label or data.name
        self.reconstruction_padding = reconstruction_padding
        self.answers: dict[str, Answer] = {}

    @property
    def llm_name(self) -> str:
        if self.llm is None or not self.llm.available():
            return "none (rules)"
        return getattr(self.llm, "name", "llm")

    def ask(self, question: str, as_of: Optional[int] = None, venues: Optional[list[str]] = None,
            hidden: frozenset = frozenset(), mode: Optional[str] = None, force_ids: tuple[str, ...] = (),
            no_llm: bool = False, allow_fallback: bool = True) -> Answer:
        t = {}
        t0 = time.perf_counter()
        view: AppView = self.data.view(as_of, hidden=hidden)
        d = view.as_of_dt().date()
        use_llm = not no_llm and self.llm is not None and self.llm.available()
        q = parse_llm(question, d, self.llm) if use_llm else parse_rules(question, d)
        t["parse_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        t1 = time.perf_counter()
        query = f"{question} {q.event_text} " + " ".join(q.entities)
        if q.parts:
            query += " " + " ".join(p.event_text for p in q.parts)
        hits = retrieve(view, query, k=self.top_k, venues=venues, embedder=self.embedder, force_ids=force_ids)
        t["retrieve_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        t2 = time.perf_counter()
        labels, info = label_candidates(q, view, hits, self.llm if use_llm else None)
        t["label_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        quotes = {h.market_id: view.quote(h.market_id) for h in hits}
        prices = {m: qt.price for m, qt in quotes.items() if qt.price is not None}
        keep = [l for l in labels if l.relation != "unrelated"]
        pl = make_plan(q, view, keep, prices)
        if allow_fallback and pl.case == "no_basis":
            candidate = fallback_candidate(q, view, hits, keep, prices, info["verdicts"])
            if candidate is not None:
                pl.candidates.append(candidate)
        rows = []
        for l in sorted(keep, key=lambda l: (_REL_ORDER.get(l.relation, 9), str(l.rung or ""))):
            m = view.market(l.market_id)
            qt = quotes[l.market_id]
            rows.append(InputRow(market_id=l.market_id, venue=m.venue, title=m.title, url=m.url, rules=m.rules or "", relation=l.relation,
                                 price=qt.price, bid=qt.bid, ask=qt.ask, volume=qt.volume,
                                 last_trade_at=_dt(qt.last_trade_at), stale=qt.stale, original_price=qt.price,
                                 rung=l.rung, rule_match=l.rule_match, note=l.note))
        required = {mid for c in pl.candidates for mid in _cand_inputs(c)}
        rows = sorted(rows, key=lambda r: r.market_id not in required)[:max(60, len(required))]
        warnings = list(q.ambiguities) + pl.warnings
        used_language_model = use_llm and (q.parser == "llm" or info.get("source") == "llm")
        if not used_language_model:
            warnings.append("No-LLM mode: parsed and labelled by rules.")
        elif info.get("llm_error"):
            warnings.append("The LLM's labels were invalid; fell back to rules.")
        fams = set()
        for c in pl.candidates:
            if c.valid:
                fams.add(c.family)
                fams |= {pc["family"] for pc in c.meta.get("parts", [])}
        need = {"extrapolation": "ladder", "hazard_interp": "ladder", "overround": "partition", "rho": "logic"}
        assumptions = [Assumption(name=k, **v) for k, v in pl.knobs.items() if need.get(k) in fams]
        mode = mode or ("live" if self.data.mode == "live" else "as_of")
        prov = Provenance(as_of=view.as_of_dt(), mode=mode, store=self.store_label, store_hash=self.data.hash,
                          llm_model=self.llm_name if used_language_model else "none (rules)", prompt_version=PROMPT_VERSION, commit=code_commit(),
                          seed=self.seed, venues=venues, forced=list(force_ids), hidden=sorted(hidden))
        nearest = []
        if pl.case == "no_basis":
            for h in hits[:5]:
                m = view.market(h.market_id)
                nearest.append({"market_id": m.id, "title": m.title, "price": prices.get(m.id), "url": m.url})
        ans = Answer(id=uuid.uuid4().hex[:12], question=q, case=pl.case, inputs=rows, assumptions=assumptions,
                     candidates=pl.candidates, selected=next((c.id for c in pl.candidates if c.valid), None),
                     warnings=warnings, provenance=prov, nearest=nearest,
                     reconstruction_padding=self.reconstruction_padding)
        _finish(ans)
        used = [r for r in ans.inputs if r.role == "used"]
        if any(r.stale for r in used):
            ans.warnings.append("Stale quote: at least one input has not traded recently.")
        if any(r.rule_match == "mismatch" for r in used):
            ans.warnings.append("Rule mismatch: an input market resolves differently from the question.")
        if any(r.relation == "exact" and r.rule_match == "unclear" for r in used):
            ans.warnings.append("Check the resolution rules of the matched market against your question.")
        if self.data.mode == "live" and any((r.volume or 0) < 5000 for r in used):
            ans.warnings.append("Thin market: an input has under $5k volume.")
        sel = next((c for c in ans.candidates if c.id == ans.selected), None)
        if sel is not None and sel.family == "ladder" and sel.meta.get("extrapolated"):
            ans.warnings.append("Extrapolated beyond the priced rungs: the extrapolation knob matters.")
        t["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        t["label_source"] = info.get("source", "rules")
        ans.timings = t
        self.answers[ans.id] = ans
        return ans

    def recompute(self, answer_id: str, patch: EditPatch) -> Answer:
        if answer_id not in self.answers:
            raise KeyError(answer_id)
        out = recompute(self.answers[answer_id], patch)
        self.answers[out.id] = out
        return out
