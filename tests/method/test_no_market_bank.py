"""WS-7e: the hand-written no-market bank: valid specs, deadlines within 60 days, and a no_market record end to end."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from implied.method.harness import assemble, judge, pack as P
from implied.method.harness.cli import _check_spec, pick_question
from implied.method.harness.snapshot import Snapshot

BANK = Path(__file__).resolve().parents[2] / "eval" / "no_market" / "questions_v1.json"
AS_OF = 1797531196  # 2026-12-17T18:13:16Z


def _bank():
    return json.loads(BANK.read_text(encoding="utf-8"))


def test_bank_specs_are_valid_and_resolve_within_60_days():
    b = _bank()
    qs = b["questions"]
    assert len(qs) == 5 and len({q["id"] for q in qs}) == 5
    written = date.fromisoformat(b["written_at"])
    for q in qs:
        assert q["mode"] == "no_market"
        assert _check_spec(q["spec"]) == [], q["id"]
        assert set(q["spec"]) <= set(P.QUESTION_SCHEMA["properties"]), q["id"]
        assert q["spec"]["category"] in P.QUESTION_SCHEMA["properties"]["category"]["enum"]
        assert 1 <= len(q["spec"]["search_terms"]) <= 3 and len(q["spec"].get("edge_cases", [])) <= 5
        days = (date.fromisoformat(q["spec"]["deadline"]) - written).days
        assert 0 < days <= 60, (q["id"], days)


def test_bank_validates_against_the_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    for q in _bank()["questions"]:
        jsonschema.validate(q["spec"], P.QUESTION_SCHEMA)


def test_pick_question():
    b = _bank()
    assert pick_question(b, "nm3-boj-january")["category"] == "economics"
    with pytest.raises(SystemExit):
        pick_question(b, None)
    with pytest.raises(SystemExit):
        pick_question(b, "nope")
    spec = b["questions"][0]["spec"]
    assert pick_question(spec, None) is spec
    with pytest.raises(SystemExit):
        pick_question(spec, "nm1-us-shutdown")


def test_no_market_record_end_to_end_offline():
    snap = Snapshot([], {}, AS_OF, "fixture-empty")
    spec = pick_question(_bank(), "nm4-au-unemployment")
    pk = P.build_pack(snap, question_spec=spec, news="none")
    assert pk["mode"] == "no_market" and pk["market"]["items"] == []
    assert not (pk.get("_target") or {}).get("price")
    j = {"items": [], "summary": "base rate only"}
    assert judge.validate(j, pk, allow_web=False) == []
    res = assemble.finish(pk, j, runner_id="harness:test", model="test")
    rec = res["record"]
    assert rec["mode"] == "no_market"
    assert rec["log"]["market_price_seen"] is None
    assert res["l1"]["checks"]["mode_consistency"]["ok"]
    assert rec["q"] == pytest.approx(pk["p0"], abs=1e-6)
