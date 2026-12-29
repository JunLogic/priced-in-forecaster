import pytest

from implied.data import DEMO_AS_OF
from implied.inference import Engine
from implied.nl import validate_plan


def _plan(plan_json, demo, name):
    return validate_plan(plan_json(name), {m.id for m in demo.markets_open_at(DEMO_AS_OF)})


def test_bounded_plan_report(plan_json, demo):
    rep = Engine(demo).run_plan(_plan(plan_json, demo, "wilson.json"), DEMO_AS_OF)
    assert rep.mode == "bounded"
    lo, hi = rep.bounds
    assert lo == pytest.approx(0.0, abs=1e-9) and 0.04 < hi < 0.09
    assert lo <= rep.point <= hi
    assert len(rep.inputs) == 3 and "FORCED BY MARKETS" in rep.to_text()
    assert demo.conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1


def test_identified_plan(plan_json, demo):
    d = plan_json("wilson.json")
    d["target_formula"] = "W & ~P"
    rep = Engine(demo).run_plan(validate_plan(d), DEMO_AS_OF, log=False)
    assert rep.mode == "identified" and rep.decomposition is not None
    assert rep.point == pytest.approx(0.39 - 0.35, abs=1e-6)


def test_structural_plan_and_override(plan_json, demo):
    eng = Engine(demo, n_samples=120)
    plan = _plan(plan_json, demo, "taiwan.json")
    base = eng.run_plan(plan, DEMO_AS_OF, log=False)
    assert base.mode == "structural" and base.quantiles["0.05"] < base.point < base.quantiles["0.95"]
    over = eng.run_plan(plan, DEMO_AS_OF, overrides={"B": 0.25}, log=False)
    assert over.point < base.point and over.bounds[1] == pytest.approx(0.75)
    assert any("override" in n for i in over.inputs for n in i["notes"])


def test_long_dated_longshots_get_carry_bands(plan_json, demo):
    rep = Engine(demo, n_samples=50).run_plan(_plan(plan_json, demo, "taiwan.json"), DEMO_AS_OF, log=False)
    inv = next(i for i in rep.inputs if i["symbol"] == "I")
    assert inv["lo"] == 0.0 and any("carry" in n for n in inv["notes"])
    rep0 = Engine(demo, n_samples=50, rate=0.0).run_plan(_plan(plan_json, demo, "taiwan.json"), DEMO_AS_OF, log=False)
    inv0 = next(i for i in rep0.inputs if i["symbol"] == "I")
    assert inv0["lo"] > 0.0


def test_refused_plan(demo):
    plan = validate_plan({"question": "q", "atoms": [], "operationalised": {"refuse": True, "refusal_reason": "ill-posed"}})
    rep = Engine(demo).run_plan(plan, DEMO_AS_OF, log=False)
    assert rep.mode == "refused" and "ill-posed" in rep.to_text()
