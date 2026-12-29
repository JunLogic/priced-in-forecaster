"""Item A20: one fact that stands behind several reports counts once."""
import copy
import json

import pytest
from test_harness_v4 import _judgement, _reveal, _web

from implied.method.harness import one_fact as O
from implied.method.harness.reason import finish_parts

URL = "https://www.sbs.com.au/"
CLAIMS = ("Members back the leader before the vote", "A minister repeats that the caucus stands behind him", "The budget passed the senate on Tuesday", "Two members criticise the party room")


def _made():
    pk = _reveal()[0]
    j = _judgement(web_items=[_web(claim=c, source_url=f"{URL}{k}", log_lr=lr, name=f"Report {k}", **({"why": "Critics can end a leadership.", "towards": "No"} if lr < 0 else {}))
                              for k, (c, lr) in enumerate(zip(CLAIMS, (0.2, 0.4, 0.3, -0.2)), 1)])
    finish = lambda p, x: finish_parts(p, x, runner_id="test", model="stub", model_retrieved=[{"url": f"{URL}{k}", "retrieved_at": pk["as_of"]} for k in range(1, 5)])  # noqa: E731
    return pk, j, finish(pk, j), finish


def _answer(first="w2", other="w1", adds="nothing", why="Both report the support of the caucus."):
    return {"groups": [{"fact": "The caucus stands behind him.", "first": first, "others": [{"id": other, "adds": adds, "why": why}]}]}


def _lr(res):
    return {e["id"]: e["log_lr"] if e["enabled"] else 0.0 for e in res["record"]["evidence"] if e["kind"] == "news" and e["id"][0] == "w"}


@pytest.mark.parametrize("first, other", [("w1", "w2"), ("w2", "w1")])
@pytest.mark.parametrize("adds", list(O.ADDS))
def test_the_strongest_item_keeps_its_push_and_the_other_a_share(first, other, adds):
    pk, j, old, finish = _made()
    assert old["valid"] and _lr(old) == pytest.approx({"w1": 0.2, "w2": 0.4, "w3": 0.3, "w4": -0.2})
    before = copy.deepcopy((pk, j))
    res = O.apply(pk, j, old["record"], _answer(first, other, adds), finish)
    assert (pk, j) == before and res["valid"]
    assert _lr(res) == pytest.approx({"w1": 0.2 * O.ADDS[adds], "w2": 0.4, "w3": 0.3, "w4": -0.2})  # whichever the model named first
    assert res["q"] < old["q"] and res["record"]["record_id"] != old["record"]["record_id"]
    e = next(e for e in res["record"]["evidence"] if e["id"] == "w1")
    assert "counted under “Report 2”" in e["why"] and O.LEFT[adds] in e["why"]
    assert ("Both report the support" in e["why"]) is (first == "w2")   # after a change of places the model's sentence is about another pair


def test_an_item_that_did_not_count_does_not_come_back():
    """w3 tells the same story as w1, so the sums had left it out. With w1 gone it may not take its place."""
    pk, j, _, finish = _made()
    j["web_items"][2]["claim"] = CLAIMS[0] + " again"
    old = finish(pk, j)
    assert _lr(old)["w3"] == 0
    res = O.apply(pk, j, old["record"], _answer("w2", "w1"), finish)
    assert _lr(res) == pytest.approx({"w1": 0, "w2": 0.4, "w3": 0, "w4": -0.2}) and res["q"] < old["q"]


@pytest.mark.parametrize("adds", ["a little", "half"])
def test_a_capped_push_counts_its_share_of_the_cap(adds):
    pk, j, _, finish = _made()

    def capped(p, x):
        x = json.loads(json.dumps(x))
        for w in x["web_items"]:
            w["log_lr"] = max(-0.1, min(0.1, w["log_lr"]))
        return finish(p, x)
    old = capped(pk, j)
    assert _lr(O.apply(pk, j, old["record"], _answer(adds=adds), capped))["w1"] == pytest.approx(0.1 * O.ADDS[adds])


def test_sums_that_miss_the_share_change_nothing():
    pk, j, old, finish = _made()
    with pytest.raises(O.OneFactError, match="share that was meant"):
        O.apply(pk, j, old["record"], _answer(adds="half"), lambda p, x: old)


def test_nothing_counted_twice_gives_the_same_number():
    pk, j, old, finish = _made()
    assert O.apply(pk, j, old["record"], {"groups": []}, finish)["q"] == old["q"]


@pytest.mark.parametrize("answer, said", [
    (_answer("w1", "w9"), "not in the list"), (_answer("w1", "w4"), "push the same way"), (_answer("w1", "w1"), "twice"), (_answer(adds="all"), "'adds'"), (_answer(adds=["half"]), "'adds'"), (_answer(why=3), "empty"),
    (_answer(why="It repeats w2."), "names w2"), (_answer(why="That lowers the chance of a Yes."), "moves the forecast"),
    ({"groups": [_answer()["groups"][0], _answer("w1", "w3")["groups"][0]]}, "twice"), ({"groups": [{"fact": "One.", "first": "w1", "others": []}]}, "at least one"),
    ({"groups": [{**_answer()["groups"][0], "fact": "The caucus is 83% behind him."}]}, "83%"), ({}, "not one JSON object"), (None, "not one JSON object")])
def test_a_bad_answer_changes_nothing(answer, said):
    pk, j, old, finish = _made()
    with pytest.raises(O.OneFactError, match=said):
        O.apply(pk, j, old["record"], answer, finish)


def test_the_prompt_shows_no_size_and_no_result():
    pk, j, old, _ = _made()
    rec = json.loads(json.dumps(old["record"]))
    rec["q"] = 0.7391
    for e, size in zip([e for e in rec["evidence"] if e["enabled"] and e["log_lr"]], (0.6113, 0.6127, 0.6131, 0.6143, 0.6151)):
        e["log_lr"] = size if e["log_lr"] > 0 else -size
    p = O.prompt(pk, rec)
    assert not any(x in p for x in ("log_lr", "0.61", "0.7391", "74%", "73.9"))
    assert all(c in p for c in CLAIMS) and '"pushes": "down"' in p


def test_items_of_two_parts_and_the_programs_own_sizes_are_out_of_reach():
    pk, j, old, _ = _made()
    rec = json.loads(json.dumps(old["record"]))
    next(e for e in rec["evidence"] if e["id"] == "w1")["part"] = "another"
    assert any("stand in one part" in x for x in O.errors(_answer(), pk, rec))
    pk["market"]["items"].append({"id": "w1", "kind": "market_implied"})
    assert "w1" not in {e["id"] for e in O.counted(pk, old["record"])}


def test_no_question_when_the_reasons_may_hold_the_price():
    from implied.method.harness.link_market import may_ask
    assert may_ask({}, {}, "x")
    assert not may_ask({}, {"harness": {"answer_hidden": {"ok": False}}}, "x") and not may_ask({}, {"price_seen": {"where": "count"}}, "x")
    assert not may_ask({"denied": {"tickers": ["KXABC-27"]}}, {}, "see KXABC-27")


def test_a_stored_forecast_gets_a_second_one_beside_it(tmp_path):
    from implied.method.harness.assemble import write_outputs
    pk, j, old, _ = _made()
    write_outputs(tmp_path, old["pack"], old, j, {})
    same = {f.name: f.read_bytes() for f in tmp_path.iterdir() if f.is_file()}
    got = O.run(tmp_path, _answer())
    assert got["now"] < got["was"] == old["q"] and got["valid"], got
    assert {f.name: f.read_bytes() for f in tmp_path.iterdir() if f.is_file()} == same
    html = (tmp_path / "one_fact" / "report.html").read_text(encoding="utf-8")
    assert "repeats of one fact count less" in html and "Both report the support of the caucus." in html
    assert "This forecast had seen" not in html
    # odds that the first run had read are named in the second report too
    res = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    (tmp_path / "result.json").write_text(json.dumps({**res, "price_seen": {"where": "shown", "kind": "betting", "quote": "a 47% chance", "votes": 1, "of": 1}}), encoding="utf-8")
    O.run(tmp_path, _answer())
    assert "a 47% chance" in (tmp_path / "one_fact" / "report.html").read_text(encoding="utf-8")
    rec = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    (tmp_path / "record.json").write_text(json.dumps({**rec, "q": rec["q"] + 0.01}), encoding="utf-8")
    with pytest.raises(O.OneFactError, match="reproduce"):
        O.run(tmp_path, _answer())


def test_a_failed_forecast_does_not_become_valid(tmp_path):
    """Code check of 27 December, F8."""
    from implied.method.harness.assemble import write_outputs
    _, j, old, _ = _made()
    write_outputs(tmp_path, old["pack"], {**old, "valid": False, "failed": ["judgement_schema"]}, j, {})
    with pytest.raises(O.OneFactError, match="failed our own checks"):
        O.run(tmp_path, _answer())
    assert not (tmp_path / "one_fact").exists()
