"""Adapt the existing masked heuristic to a question and its visible shortlist."""

from ..data.models import from_ts
from ..forecaster.ladder import ladder_axis, parse_key
from ..forecaster.policies import HeuristicPolicy
from ..forecaster.spec import SpecError, spec_inputs
from ..forecaster.tasks import Candidate as ContextCandidate, Context, ForecastTask
from ..forecaster.world import DAY
from .schemas import Candidate


def fallback_candidate(question, view, hits, labels, prices, verdicts):
    # Only the app's own evidence is available here. There is no hidden target ID or event.
    relevant = {label.market_id for label in labels if label.market_id in prices and (
        label.relation not in ("related", "unrelated") or (label.relation == "related" and not label.note)
    )}
    if not relevant or question.kind in ("and", "or", "complement", "one_of", "bucket"):
        return None

    candidates = []
    for hit in hits:
        mid = hit.market_id
        if mid not in relevant:
            continue
        market = view.market(mid)
        candidates.append(ContextCandidate(mid, market.title, prices[mid], None,
                                           (from_ts(market.close_time) or "")[:10],
                                           verdicts.get(market.series or mid) in ("same", "field"),
                                           hit.score, view.first_price_at(mid)))

    task = ForecastTask("fallback", "", view.as_of, 0, "masked", "")
    ctx = Context(task.public(), question.raw, "", "", from_ts(view.as_of)[:10], None, candidates, view.as_of)
    try:
        spec = HeuristicPolicy().propose(ctx)[0].spec
    except SpecError:
        return None
    family = spec["family"]
    ids = list(spec_inputs(spec))
    meta = {"heuristic": True}
    if family == "ladder":
        target = parse_key(question.raw, open_ts=view.as_of)
        keys = {mid: view.key(mid) for mid in spec["inputs"]}
        dim, pos = ladder_axis([target, *keys.values()])
        if dim is None:
            return None
        rungs = {mid: key.numbers[pos] if dim == "threshold" else key.date for mid, key in keys.items()}
        if dim == "date" and max(rungs.values()) < view.as_of + 2 * DAY:
            return None
        read_off = target.numbers[pos] if dim == "threshold" else target.date
        meta.update(dim=dim, target=read_off, rungs=rungs, as_of=view.as_of, min_rungs=1,
                    direction=target.direction or next(iter(keys.values())).direction,
                    survival=True if target.survival or any(k.survival for k in keys.values()) else None,
                    extrapolated=not min(rungs.values()) <= read_off <= max(rungs.values()))
    elif family == "partition":
        field = [view.market(mid) for mid in ids]
        if len({m.series for m in field}) != 1 or not all(m.series and m.raw.get("negRisk") for m in field):
            return None
        meta.update(field=spec["inputs"], mode="heuristic_residual", named=spec["inputs"])
    elif family != "copy":
        return None  # A fixed heuristic prior supplies no market evidence.
    return Candidate(id="heuristic", family=family, spec=spec, meta=meta,
                     why="Heuristic estimate, lower confidence")
