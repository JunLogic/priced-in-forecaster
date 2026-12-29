import pytest

from implied.app.data import MarketData
from implied.app.pipeline import Pipeline
from implied.data.models import Market, PricePoint
from .helpers import T0, DAY, make_store


def field_pipeline(tmp_path, exclusive=True):
    markets = [Market(mid, "polymarket", f"Will {name} win the North District election?",
                      open_time=T0-DAY, close_time=T0+DAY*100, series="north",
                      raw={"negRisk": exclusive, "groupItemTitle": name})
               for mid, name in [("a","Alice Wu"),("b","Ben Green"),("c","Carol Jones")]]
    prices = [PricePoint(mid,T0,p) for mid,p in [("a",0.3),("b",0.47),("c",0.19)]]
    return Pipeline(MarketData(make_store(tmp_path / "field.db", markets, prices)))


def test_unlisted_member_uses_visible_exclusive_field(tmp_path):
    pl = field_pipeline(tmp_path)
    q = "Will Alice Wu win the North District election?"
    a = pl.ask(q,T0,hidden=frozenset({"a"}))
    assert a.selected == "unlisted_member" and abs(a.p-0.34)<1e-8
    assert set(a.candidates[0].spec["inputs"]) == {"b","c"}
    assert any("upper bound" in w for w in a.warnings)
    assert pl.ask(q,T0).case == "direct"
    other = pl.ask(q.replace("North","South"),T0,hidden=frozenset({"a"}))
    assert other.selected != "unlisted_member"


def test_field_without_exclusivity_never_gets_member_residual(tmp_path):
    pl = field_pipeline(tmp_path, exclusive=False)
    a = pl.ask("Will Alice Wu win the North District election?",T0,hidden=frozenset({"a"}))
    assert not any(c.id == "unlisted_member" for c in a.candidates)


@pytest.mark.parametrize("survival", [False, True])
@pytest.mark.parametrize("later", [False, True])
def test_single_deadline_estimate_and_flat_bound(tmp_path, survival, later):
    from implied.app.pipeline import PatchError, recompute
    from implied.app.schemas import EditPatch
    from implied.data.models import to_ts

    t = to_ts("2026-10-01")
    subject = "Will the ceasefire continue through" if survival else "Will the treaty pass by"
    market = Market("rung", "polymarket", f"{subject} December 31, 2026?",
                    open_time=t - DAY, close_time=t + 300 * DAY, series="event")
    path = make_store(tmp_path / "dates.db", [market], [PricePoint(market.id, t, 0.4)])
    pl = Pipeline(MarketData(path))
    when = "March 31, 2027" if later else "November 15, 2026"
    question = f"{subject} {when}?"
    a = pl.ask(question, t)
    assert a.selected == "one_rung" and len(a.candidates) == 2
    lower = later != survival
    assert a.bounds == ((0.4, 1.0) if lower else (0.0, 0.4))
    assert a.bounds[0] <= a.p <= a.bounds[1] and a.p != 0.4
    flat = EditPatch(ops=[{"op": "select_candidate", "id": "flat_bound"}])
    b = recompute(a, flat)
    assert b.case == "structural" and b.p == 0.4 and b.bounds == a.bounds

    # Boundary quotes must stay exact in the flat candidate and constrain the estimate after edits.
    limit = 1.0 if lower else 0.0
    edited = recompute(a, EditPatch(ops=[{"op": "set_price", "market_id": market.id, "value": limit}]))
    assert edited.bounds == (limit, limit)
    assert edited.p == recompute(edited, flat).p == limit
    with pytest.raises(PatchError):
        recompute(a, EditPatch(ops=[{"op": "exclude", "market_id": market.id}]))
    assert pl.ask(question, t, hidden=frozenset({market.id})).p is None
    if not survival:
        # Different subjects and point-in-time targets cannot inherit the quoted deadline bound.
        for text in (f"Will the treaty fail by {when}?", f"Will the treaty pass on {when}?"):
            assert pl.ask(text, t).selected != "one_rung"


def test_deadline_too_close_for_hazard_anchor(tmp_path):
    from implied.data.models import to_ts

    t = to_ts("2026-12-31")
    market = Market("rung", "polymarket", "Will the treaty pass by December 31, 2026?",
                    open_time=t - 5 * DAY, close_time=t + DAY, series="treaty")
    path = make_store(tmp_path / "near.db", [market], [PricePoint(market.id, t, 0.4)])
    a = Pipeline(MarketData(path)).ask("Will the treaty pass by March 31, 2027?", t)
    assert a.p is None
