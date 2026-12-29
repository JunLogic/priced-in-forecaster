import json

import pytest

from implied.data import DEMO_AS_OF
from implied.nl import Planner, PlanError, ScriptedLLM, extract_json, retrieve_as_of, validate_plan


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": {"b": 2}}\n```\nDone') == {"a": {"b": 2}}
    assert extract_json('prefix {"s": "brace } in string", "n": 3} suffix') == {"s": "brace } in string", "n": 3}
    with pytest.raises(PlanError):
        extract_json("no json here")


def test_validate_example_plans(plan_json, demo):
    known = {m.id for m in demo.markets_open_at(DEMO_AS_OF)}
    for name in ("wilson.json", "taiwan.json", "aramco.json"):
        p = validate_plan(plan_json(name), known)
        assert p.priced_atoms()
    assert validate_plan(plan_json("taiwan.json"), known).structural.target == "T"


def test_validation_catches_hallucinated_market_and_bad_formulas(plan_json):
    d = plan_json("wilson.json")
    d["atoms"][0]["market_id"] = "polymarket:does-not-exist"
    d["constraints"].append({"formula": "P -> Q", "justification": ""})
    d["target_formula"] = "R & (W"
    with pytest.raises(PlanError) as e:
        validate_plan(d, known_market_ids={"demo:vic-wilson-premier", "demo:vic-wilson-leader-exit"})
    msg = " ".join(e.value.errors)
    assert "unknown market_id" in msg and "undeclared symbols" in msg and "cannot parse" in msg


def test_validation_requires_exactly_one_mode(plan_json):
    d = plan_json("wilson.json")
    d["structural"] = {"target": "R", "baseline": 0, "drivers": []}
    with pytest.raises(PlanError):
        validate_plan(d)
    d = plan_json("taiwan.json")
    d["atoms"][0]["market_id"] = "demo:taiwan-defence-3pct"  # target must be latent
    with pytest.raises(PlanError):
        validate_plan(d)


def test_refusal_is_valid():
    d = {"question": "Is the universe a simulation?", "atoms": [], "operationalised": {"refuse": True, "refusal_reason": "not resolvable"}}
    p = validate_plan(d)
    assert p.refused


def test_planner_with_repair_round(plan_json, demo):
    good = json.dumps(plan_json("wilson.json"))
    bad = good.replace("demo:vic-wilson-premier", "demo:made-up")
    llm = ScriptedLLM([f"Here is the plan:\n```json\n{bad}\n```", good])
    plan = Planner(llm, demo, k=20).plan("Wilson resigns before the Coalition wins?", DEMO_AS_OF)
    assert len(llm.calls) == 2 and "unknown market_id" in llm.calls[1][1]
    assert plan.target_formula == "R & W"
    assert "demo:vic-wilson-premier" in llm.calls[0][1]  # candidates were shown


def test_retrieval_respects_as_of_and_exclusions(demo):
    hits = retrieve_as_of(demo, "Jess Wilson premier Victoria", DEMO_AS_OF, k=3)
    assert hits[0].market.id in {"demo:vic-wilson-premier", "demo:vic-wilson-leader-exit"}
    hits = retrieve_as_of(demo, "Jess Wilson premier", DEMO_AS_OF, k=50, exclude=["demo:vic-wilson-premier"])
    assert all(h.market.id != "demo:vic-wilson-premier" for h in hits)
    assert retrieve_as_of(demo, "anything", 0, k=5) == []  # nothing open at the epoch
