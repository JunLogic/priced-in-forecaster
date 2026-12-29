"""Property tests for the child models, ranges, sensitivities and recompute."""

import time

import numpy as np
import pytest
from pydantic import ValidationError

from implied.app.execute import evaluate, frechet, logic_estimate
from implied.app.pipeline import PatchError, StructuralEdit, recompute
from implied.app.schemas import Candidate, EditPatch

DAY = 86400
T = 1_790_000_000


def date_ladder(target_days, survival=None, probs=(0.2, 0.4, 0.6)):
    ids = ["a", "b", "c"]
    rungs = {m: T + d * DAY for m, d in zip(ids, (30, 90, 180))}
    c = Candidate(id="l", family="ladder", spec={"family": "ladder", "inputs": ids},
                  meta={"dim": "date", "rungs": rungs, "target": T + target_days * DAY, "as_of": T,
                        "survival": survival, "min_rungs": 2})
    return c, dict(zip(ids, probs))


def test_date_ladder_monotone_in_deadline():
    ps = [evaluate(date_ladder(d)[0], date_ladder(d)[1]) for d in range(5, 400, 7)]
    assert all(b >= a - 1e-12 for a, b in zip(ps, ps[1:]))
    c, pr = date_ladder(60)
    assert 0.2 < evaluate(c, pr) < 0.4  # interpolated between the 30d and 90d rungs


def test_survival_ladder_falls_with_date():
    probs = (0.9, 0.7, 0.5)  # "continues through": P falls as the date gets later
    ps = [evaluate(*date_ladder(d, survival=True, probs=probs)) for d in range(5, 300, 9)]
    assert all(b <= a + 1e-12 for a, b in zip(ps, ps[1:]))
    assert 0.7 < evaluate(*date_ladder(60, survival=True, probs=probs)) < 0.9
    # auto-detected survival gives the same answer
    assert evaluate(*date_ladder(60, survival=None, probs=probs)) == pytest.approx(
        evaluate(*date_ladder(60, survival=True, probs=probs)))


@pytest.mark.parametrize("direction,probs", [("decreasing", (0.8, 0.5, 0.1)), ("increasing", (0.1, 0.5, 0.8))])
def test_threshold_ladder_monotone(direction, probs):
    ids = ["x", "y", "z"]
    rungs = dict(zip(ids, (100.0, 150.0, 200.0)))

    def p(v):
        c = Candidate(id="t", family="ladder", spec={"family": "ladder", "inputs": ids},
                      meta={"dim": "threshold", "rungs": rungs, "target": v, "direction": direction})
        return evaluate(c, dict(zip(ids, probs)))

    ps = [p(v) for v in np.linspace(60, 260, 41)]
    diffs = np.diff(ps)
    assert (diffs <= 1e-12).all() if direction == "decreasing" else (diffs >= -1e-12).all()


def test_partition_residual_in_unit_interval():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 8))
        field = [f"m{i}" for i in range(n)]
        prices = dict(zip(field, rng.uniform(0, 0.6, n)))
        for mode in ("residual", "listed_others"):
            c = Candidate(id="p", family="partition", spec={"family": "partition", "inputs": field[:2]},
                          meta={"field": field, "named": field[:2], "mode": mode})
            for ov in (0.0, 0.5, 1.0):
                assert 0.0 <= evaluate(c, prices, {"overround": ov}) <= 1.0


def test_logic_estimate_within_frechet_bounds():
    rng = np.random.default_rng(1)
    for _ in range(500):
        a, b, rho = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(-1, 1)
        for op in ("and", "or"):
            lo, hi = frechet([a, b], op)
            assert lo - 1e-12 <= logic_estimate([a, b], op, rho) <= hi + 1e-12
        assert logic_estimate([a, b], "and", 0.0) == pytest.approx(a * b)
        assert logic_estimate([a, b], "and", 1.0) == pytest.approx(min(a, b))
        assert logic_estimate([a, b], "and", -1.0) == pytest.approx(max(0, a + b - 1))


# ------------------------------------------------------------- recompute on a real golden answer
@pytest.fixture(scope="module")
def ladder_answer(tmp_path_factory):
    from implied.app.data import MarketData
    from implied.app.pipeline import Pipeline
    from implied.data.models import to_ts

    from .helpers import fixture_store, golden

    g = golden()
    d = MarketData(fixture_store(tmp_path_factory.mktemp("fx") / "fx.db"))
    pl = Pipeline(d)
    return pl.ask(g["questions"][0]["question"], as_of=to_ts(g["as_of"])), pl


def test_recompute_override_knob_candidate(ladder_answer):
    a, _ = ladder_answer
    used = [r for r in a.inputs if r.role == "used" and abs(r.sensitivity) > 0.1]
    mid = used[0].market_id
    t0 = time.perf_counter()
    b = recompute(a, EditPatch(ops=[{"op": "set_price", "market_id": mid, "value": min(used[0].price + 0.1, 0.99)}]))
    assert (time.perf_counter() - t0) < 0.3  # edit -> recompute <= 300 ms
    assert b.scenario and b.p > a.p
    row = next(r for r in b.inputs if r.market_id == mid)
    assert row.overridden and row.original_price == used[0].price
    c = recompute(b, EditPatch(ops=[{"op": "reset_price", "market_id": mid}]))
    assert c.p == pytest.approx(a.p)
    d = recompute(a, EditPatch(ops=[{"op": "set_assumption", "name": "hazard_interp", "value": 0.0}]))
    assert d.p != pytest.approx(a.p)
    assert a.p is not None and not a.scenario  # the original is untouched


def test_recompute_rejects_bad_patches(ladder_answer):
    a, _ = ladder_answer
    with pytest.raises(PatchError):
        recompute(a, EditPatch(ops=[{"op": "set_price", "market_id": "nope", "value": 0.5}]))
    with pytest.raises(PatchError):
        recompute(a, EditPatch(ops=[{"op": "set_assumption", "name": "extrapolation", "value": 5}]))
    with pytest.raises(PatchError):
        recompute(a, EditPatch(ops=[{"op": "set_assumption", "name": "nonsense", "value": 0.1}]))
    with pytest.raises(StructuralEdit):
        recompute(a, EditPatch(ops=[{"op": "refit_add_market", "market_id": a.inputs[0].market_id}]))
    with pytest.raises(ValidationError):
        EditPatch(ops=[{"op": "set_price", "market_id": "x", "value": 1.5}])  # range-checked in the schema
    with pytest.raises(ValidationError):
        EditPatch(ops=[])


def test_exclude_rung_changes_answer_and_role(ladder_answer):
    a, _ = ladder_answer
    top = max((r for r in a.inputs if r.role == "used"), key=lambda r: abs(r.sensitivity))
    b = recompute(a, EditPatch(ops=[{"op": "exclude", "market_id": top.market_id}]))
    assert next(r for r in b.inputs if r.market_id == top.market_id).role == "excluded"
    assert b.p != pytest.approx(a.p)
    c = recompute(b, EditPatch(ops=[{"op": "include", "market_id": top.market_id}]))
    assert c.p == pytest.approx(a.p)


def test_sensitivities_and_range(ladder_answer):
    a, _ = ladder_answer
    used = [r for r in a.inputs if r.role == "used"]
    assert sum(abs(r.sensitivity) for r in used) > 0.5  # interpolation weights on the bracketing rungs
    assert a.range[0] < a.p < a.range[1]
    assert a.provenance.prompt_version and a.provenance.store_hash and a.provenance.seed == 0


def test_no_basis_prior_is_labelled():
    from implied.app.schemas import Answer, ParsedQuestion, Provenance
    from datetime import datetime, timezone

    a = Answer(id="x", question=ParsedQuestion(raw="q"), case="no_basis",
               provenance=Provenance(as_of=datetime.now(timezone.utc), store="s", store_hash="h", llm_model="none",
                                     prompt_version="v", commit="c", seed=0))
    b = recompute(a, EditPatch(ops=[{"op": "set_assumption", "name": "prior", "value": 0.3}]))
    assert b.p == pytest.approx(0.3) and b.case == "no_basis"
    assert any("not market-implied" in w for w in b.warnings)
