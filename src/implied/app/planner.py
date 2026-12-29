"""Deterministic planner: relation labels -> 1-3 candidate child models per question type.

T1/T2 ladder (multiple rungs of one event and title template, or one cumulative deadline
with a flat bound; direction and survival detected from the rungs), T3/T4 copy (± complement), T5 partition (residual of a mutually exclusive field),
T6 logic (and/or of the parts' own best models, Fréchet bounds, dependence knob ``rho``),
T7 no basis. Every spec passes :func:`implied.forecaster.spec.validate_spec` against the ids
the planner was shown; an invalid spec is dropped, never executed (invariant 4).
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, datetime, timezone
from typing import Optional

from ..forecaster.ladder import parse_key
from ..forecaster.spec import MAX_INPUTS, SpecError, validate_spec
from .data import AppView
from .execute import ExecError, evaluate
from .parse import parse_bucket, parse_date_phrase
from .schemas import Candidate, ParsedQuestion, RelationLabel

__all__ = ["plan", "Plan", "deadline_ts"]


def deadline_ts(d: date) -> float:
    return datetime(d.year, d.month, d.day, 23, 59, tzinfo=timezone.utc).timestamp()


class Plan:
    def __init__(self):
        self.candidates: list[Candidate] = []
        self.knobs: dict[str, dict] = {}  # name -> {value, min, max, step, description}
        self.warnings: list[str] = []
        self.case: str = "no_basis"
        self.used: set[str] = set()
        self.bounds: Optional[tuple] = None


_KNOBS = {
    "extrapolation": dict(value=0.5, min=0.0, max=1.0, step=0.05,
                          description="Hazard beyond the last rung, as a share of the last segment's (0 = flat: "
                                      "the last rung is a bound; 1 = constant hazard)"),
    "hazard_interp": dict(value=1.0, min=0.0, max=1.0, step=0.05,
                          description="Between rungs: 1 = constant hazard (log-survival linear in time), "
                                      "0 = probability linear in time"),
    "overround": dict(value=1.0, min=0.0, max=1.0, step=0.05,
                      description="How much of the field's overround (prices summing above 100%) to remove "
                                  "(1 = normalise fully, 0 = use raw prices)"),
    "rho": dict(value=0.0, min=-1.0, max=1.0, step=0.05,
                description="Dependence between the parts: 0 = independent, +1 = as positively related as "
                            "possible (upper Fréchet bound of P(A and B)), -1 = as negatively as possible"),
}


def _validate(spec: dict, allowed: set) -> dict:
    return validate_spec(spec, allowed, "masked", target_id="")


def _ladder_groups(view: AppView, labels: list[RelationLabel], rel: str, part: Optional[int]) -> list[list[str]]:
    """Rungs grouped by (event, title template, direction); biggest group first."""
    g: dict[tuple, list[str]] = defaultdict(list)
    for l in labels:
        if l.relation in (rel, "exact") and l.part == part and l.rung is not None:
            k = view.key(l.market_id)
            g[(view.market(l.market_id).series, k.template, k.direction, k.survival)].append(l.market_id)
    groups = [v for v in g.values() if len(v) >= 2 or any(
        x.relation == rel for x in labels if x.market_id in v)]
    return sorted(groups, key=len, reverse=True)


def _sub_candidates(q: ParsedQuestion, target: ParsedQuestion, view: AppView, labels: list[RelationLabel],
                    prices: dict, part: Optional[int], allowed: set, plan: Plan, tag: str) -> list[Candidate]:
    """Copy / complement / ladder candidates for one (sub)question."""
    out: list[Candidate] = []
    mine = [l for l in labels if l.part == part]
    if target.kind == "bucket":
        return _bucket_partition(target, view, mine, prices, allowed, plan, tag, q.kind == "complement")
    exact = [l for l in mine if l.relation == "exact"]
    comp = [l for l in mine if l.relation == "complement"]
    as_of = view.as_of
    negate = q.kind == "complement" and part is None
    for l in sorted(exact, key=lambda l: (l.rule_match != "match", -(prices.get(l.market_id) is not None)))[:1]:
        spec = _validate({"family": "copy", "input": l.market_id}, allowed)
        title = view.market(l.market_id).title
        out.append(Candidate(id=f"{tag}copy", family="copy", spec=spec, meta={"role": "exact"},
                             why=f"the market that asks this question: '{title}'"))
    for l in comp[:1]:
        spec = _validate({"family": "copy", "input": l.market_id, "complement": True}, allowed)
        title = view.market(l.market_id).title
        out.append(Candidate(id=f"{tag}complement", family="copy", spec=spec, meta={"role": "complement"},
                             why=f"1 - the opposite market: '{title}'"))
    # ladders
    if target.deadline is not None and target.threshold is None:
        dim, rel, tkey = "date", "same_event_other_deadline", deadline_ts(target.deadline)
    elif target.threshold is not None:
        dim, rel, tkey = "threshold", "same_event_other_threshold", float(target.threshold.value)
    else:
        dim = None
    if dim:
        for gi, grp in enumerate(_ladder_groups(view, mine, rel, part)[:2]):
            rungs = [m for m in grp if prices.get(m) is not None]
            exact_ids = {l.market_id for l in exact}
            ladder_ids = [m for m in rungs if m not in exact_ids] if len(rungs) - len(exact_ids & set(rungs)) >= 2 else rungs
            if len(ladder_ids) < 2:
                continue
            keys = {m: view.key(m) for m in ladder_ids}
            rv = {l.market_id: l.rung for l in mine if l.market_id in ladder_ids} if dim == "threshold" else {
                m: keys[m].date for m in ladder_ids
            }
            if any(v is None for v in rv.values()) or len(set(rv.values())) < len(rv):
                continue
            surv = True if any(k.survival for k in keys.values()) else None
            direction = None
            if dim == "threshold":
                direction = "decreasing" if target.threshold.comparator.startswith(">") else "increasing"
            spec = {"family": "ladder", "inputs": sorted(ladder_ids, key=lambda m: rv[m]), "dimension": dim,
                    "direction": direction or "auto", "extrapolation": "damped",
                    "target_key": target.deadline.isoformat() if dim == "date" else tkey}
            try:
                spec = _validate(spec, allowed)
            except SpecError as e:
                plan.warnings.append(f"ladder spec rejected: {e}")
                continue
            vals = sorted(rv.values())
            inside = vals[0] <= tkey <= vals[-1]
            meta = {"dim": dim, "rungs": {m: float(v) for m, v in rv.items()}, "target": float(tkey),
                    "as_of": float(as_of), "survival": surv, "direction": direction, "negate": negate,
                    "extrapolated": not inside, "min_rungs": 2}
            what = "deadline" if dim == "date" else "threshold"
            out.append(Candidate(id=f"{tag}ladder{gi + 1}", family="ladder", spec=spec, meta=meta,
                                 why=f"{len(ladder_ids)}-rung {what} ladder from '{view.market(ladder_ids[0]).series}'"
                                     + ("" if inside else " (target outside the rungs: extrapolated)")))
            plan.knobs["extrapolation"] = _KNOBS["extrapolation"]
            if dim == "date":
                plan.knobs["hazard_interp"] = _KNOBS["hazard_interp"]
    return out


_CUMULATIVE = {"by", "before", "on or before", "through", "until", "by the end of", "by end of"}
_MIN_ANCHOR_SECONDS = 2 * 86400  # Same near-deadline cutoff as fit_date_ladder.


def _deadline_subject(template: str) -> list[str]:
    return re.findall(r"\w+", re.sub(r"^will\s+", "", template.casefold()))


def _one_rung(q: ParsedQuestion, view: AppView, labels: list[RelationLabel], prices: dict,
              allowed: set, pl: Plan) -> list[Candidate]:
    """Fit a hazard from one cumulative deadline and offer its flat bound."""
    if q.kind != "by_deadline" or not q.deadline or q.threshold or q.negated:
        return []
    as_of_date = view.as_of_dt().date()
    _, prep, _ = parse_date_phrase(q.raw, as_of_date)
    target = deadline_ts(q.deadline)
    key = parse_key(q.raw, open_ts=view.as_of)
    if (prep not in _CUMULATIVE or target <= view.as_of or key.date is None
            or key.window or key.bucket or key.numbers):
        return []
    subject = _deadline_subject(key.template)
    eligible = []
    for label in labels:
        mid = label.market_id
        if label.relation != "same_event_other_deadline" or mid not in prices:
            continue
        rung = view.key(mid)
        _, rung_prep, _ = parse_date_phrase(view.market(mid).title, as_of_date)
        if (rung.date and rung.date > view.as_of and rung.date != target
                and rung.survival == key.survival and _deadline_subject(rung.template) == subject
                and rung_prep in _CUMULATIVE):
            eligible.append((mid, rung))
    if len(eligible) != 1:
        return []
    mid, rung = eligible[0]
    if rung.date - view.as_of < _MIN_ANCHOR_SECONDS:
        return []
    extrapolated = target > rung.date
    side = "lower" if extrapolated != rung.survival else "upper"
    spec = _validate({"family": "ladder", "dimension": "date", "inputs": [mid],
                      "direction": "decreasing" if rung.survival else "increasing",
                      "extrapolation": "damped", "target_key": q.deadline.isoformat()}, allowed)
    meta = {"dim": "date", "rungs": {mid: rung.date}, "target": target, "as_of": view.as_of,
            "survival": rung.survival, "min_rungs": 1, "bound_side": side, "extrapolated": extrapolated}
    estimate = Candidate(id="one_rung", family="ladder", spec=spec, meta=meta,
                         why="Fit a hazard from the as-of date and the one visible deadline.")
    flat = Candidate(id="flat_bound", family="copy", spec=_validate({"family": "copy", "input": mid}, allowed),
                     meta={"role": "monotone_bound", "bound_side": side},
                     why=f"With zero hazard between the two deadlines the rung price is the {side} bound.")
    if extrapolated:
        pl.knobs["extrapolation"] = {**_KNOBS["extrapolation"], "value": 1.0}
    else:
        pl.knobs["hazard_interp"] = _KNOBS["hazard_interp"]
    pl.warnings.append(f"One priced deadline. Monotonicity gives a {side} bound. The point requires a hazard assumption.")
    return [estimate, flat]


def _member_residual(labels, prices, allowed, pl):
    field = [l.market_id for l in labels if l.relation == "exclusive_sibling"]
    if not 2 <= len(field) <= MAX_INPUTS or any(mid not in prices for mid in field):
        return []
    spec = _validate({"family": "partition", "inputs": field, "complete": True}, allowed)
    why = "Assign the remaining probability in the mutually exclusive field to the named alternative."
    pl.warnings.append("This estimate assumes the named alternative is the only missing member. "
                       "If others are missing, the residual is an upper bound for this member.")
    return [Candidate(id="unlisted_member", family="partition", spec=spec, why=why,
                      meta={"mode": "residual", "unlisted": True, "field": field, "named": field})]


def _bucket_partition(q, view, labels, prices, allowed, plan, tag, negate):
    target, _ = parse_bucket(q.raw)
    events = defaultdict(dict)
    for label in labels:
        mid = label.market_id
        if label.relation == "exclusive_sibling" and mid in prices:
            market = view.market(mid)
            bucket, _ = parse_bucket(market.title)
            if bucket is not None:
                events[market.series or mid][mid] = bucket
    for buckets in sorted(events.values(), key=lambda field: (target in field.values(), len(field)), reverse=True):
        field = list(buckets)
        own = next((mid for mid, bucket in buckets.items() if target == bucket), None)
        if len(field) > MAX_INPUTS or (own is None and len(field) < 2):
            continue
        can_share_boundary = bool(target.unit) and all(view.market(mid).raw.get("negRisk") for mid in field)
        intervals = sorted([*buckets.values(), *([] if own else [target])], key=lambda b: b.low)
        if any(a.high > b.low or (a.high == b.low and not can_share_boundary)
               for a, b in zip(intervals, intervals[1:])):
            continue
        inputs = [own] if own else field
        spec = _validate({"family": "partition", "inputs": inputs, "complete": True}, allowed)
        meta = {"field": field, "named": [mid for mid in field if mid != own], "negate": negate,
                "mode": "listed_others" if own else "residual", "unlisted": not own, "bucket": True}
        why = "Use the quoted bucket and the field's overround." if own else "Assign the residual to the requested bucket."
        if not own:
            plan.warnings.append("The residual assumes the requested bucket is the only missing outcome. "
                                 "If other buckets are missing, it is an upper bound before any complement.")
        plan.knobs["overround"] = _KNOBS["overround"]
        return [Candidate(id=f"{tag}bucket_partition", family="partition", spec=spec, why=why, meta=meta)]
    return []


def _partition(q: ParsedQuestion, view: AppView, labels: list[RelationLabel], prices: dict, allowed: set,
               plan: Plan) -> list[Candidate]:
    sib = [l for l in labels if l.relation == "exclusive_sibling" and prices.get(l.market_id) is not None]
    if not sib:
        return []
    by_ev: dict[str, list[str]] = defaultdict(list)
    for l in sib:
        by_ev[view.market(l.market_id).series].append(l.market_id)
    ev, field = max(by_ev.items(), key=lambda kv: len(kv[1]))
    groups = re.compile(r"\b(the democrats|the republicans|democratic party|republican party|another candidate|"
                        r"any other|someone else|other\b)", re.I)
    dropped = [m for m in field if groups.search(view.market(m).title)]
    if dropped and len(dropped) < len(field):
        field = [m for m in field if m not in dropped]
        plan.warnings.append(f"left {len(dropped)} group/catch-all market(s) out of the field (not exclusive with "
                             "individual alternatives)")
    named = [l.market_id for l in sib if l.market_id in field and l.note.startswith("named in the question")]
    out = []
    if not named:
        plan.warnings.append("none of the excluded names matched a market in the field")
        return out
    total = sum(prices[m] for m in field)
    meta = {"field": field, "named": named, "mode": "residual", "field_total": total}
    spec = _validate({"family": "partition", "inputs": named, "complete": True}, allowed)
    names = ", ".join(view.market(m).title for m in named)
    out.append(Candidate(id="partition", family="partition", spec=spec, meta=meta,
                         why=f"1 - the named alternatives ({len(named)}) in a {len(field)}-market field"))
    others = [m for m in field if m not in named]
    if others:
        spec2 = _validate({"family": "partition", "inputs": others, "complete": True}, allowed)
        out.append(Candidate(id="listed_others", family="partition", spec=spec2,
                             meta={**meta, "mode": "listed_others"},
                             why=f"sum of the {len(others)} other listed alternatives (a lower bound if the field "
                                 "is incomplete)"))
    plan.knobs["overround"] = _KNOBS["overround"]
    if total < 0.9:
        plan.warnings.append(f"the listed field sums to {total:.0%}: some alternatives are not listed")
    elif total > 1.1:
        plan.warnings.append(f"the field's prices sum to {total:.0%} (overround); see the overround knob")
    return out


def plan(q: ParsedQuestion, view: AppView, labels: list[RelationLabel], prices: dict) -> Plan:
    pl = Plan()
    allowed = {l.market_id for l in labels}
    cands: list[Candidate] = []
    if q.kind in ("and", "or") and len(q.parts) >= 2:
        subs = []
        for i, part in enumerate(q.parts[:2]):
            sc = [c for c in _sub_candidates(q, part, view, labels, prices, i, allowed, pl, f"p{i + 1}_")
                  if _ok(c, prices)]
            if not sc:
                pl.warnings.append(f"part {i + 1} ('{part.event_text}') has no priced basis")
                break
            subs.append(sc[0])
        if len(subs) == 2:
            atoms = {"A": subs[0].spec.get("input") if subs[0].family == "copy" else None,
                     "B": subs[1].spec.get("input") if subs[1].family == "copy" else None}
            formula = "A & B" if q.kind == "and" else "A | B"
            spec = _validate({"family": "logic", "atoms": atoms, "formula": formula}, allowed)
            meta = {"op": q.kind, "parts": [s.model_dump() for s in subs]}
            cands.append(Candidate(id="logic", family="logic", spec=spec, meta=meta,
                                   why=f"P(A {'and' if q.kind == 'and' else 'or'} B) from the parts' own models, "
                                       "between the Fréchet bounds; dependence set by rho"))
            pl.knobs["rho"] = _KNOBS["rho"]
            for s in subs:
                if s.family == "ladder":
                    pl.knobs["extrapolation"] = _KNOBS["extrapolation"]
    elif q.kind == "one_of":
        cands += _partition(q, view, labels, prices, allowed, pl)
    else:
        target = q.parts[0] if q.kind == "complement" and q.parts else q
        cands += _sub_candidates(q, target, view, labels, prices, None, allowed, pl, "")
        if not cands and target.kind != "bucket":
            cands += _member_residual(labels, prices, allowed, pl)
        if not cands and target.kind != "bucket":
            cands += _one_rung(q, view, labels, prices, allowed, pl)
    if any(c.family == "ladder" and not c.meta.get("extrapolated") for c in cands):
        cands = [c for c in cands if not (c.family == "ladder" and c.meta.get("extrapolated"))]
    valid = []
    for c in cands:
        try:
            c.p = evaluate(c, prices)
            c.valid = True
        except (ExecError, ValueError, KeyError) as e:
            c.valid, c.p = False, None
            c.why += f" [invalid: {e}]"
        valid.append(c)
    pl.candidates = valid[:4]
    good = [c for c in pl.candidates if c.valid]
    if not good:
        pl.case = "no_basis"
    elif good[0].family == "copy":
        pl.case = "direct"
    else:
        pl.case = "structural"
    return pl


def _ok(c: Candidate, prices: dict) -> bool:
    try:
        c.p = evaluate(c, prices)
        return True
    except (ExecError, ValueError, KeyError):
        return False
