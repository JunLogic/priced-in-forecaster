"""Item A14: a link that starts from a market which ignores the link before it. The two worlds must average to the market's price."""
import copy
import json
import math

import pytest
from test_harness_v4 import _ids, _item, _judgement, _reveal

from implied.method.harness import link_market as L
from implied.method.harness.reason import finish_parts

ANSWER = {"links": [{"part": "B", "why": "A leader who wins is rarely pushed out before the vote.", "towards": "more likely", "size": "much"}]}


def _pack(first_from_market=True):
    def choice(prompt):
        return {"same_question": [], "markets": [{"id": _ids(prompt, "Australian Labor Party")[0], "part": "A", "relation": "asks_part"}] * first_from_market +
                [{"id": _ids(prompt, "Jim Chalmers")[0], "part": "B", "relation": "asks_part"}], "same_kind": []}
    return _reveal(choice=choice)[0]


def _finish(pk, j):
    return finish_parts(pk, j, runner_id="test", model="stub")


def _ps(res):
    return {s["id"]: s["p"] for s in res["record"]["decomposition"]["sub_questions"]}


@pytest.mark.parametrize("before", [0.03, 0.4, 0.761, 0.99, 1.0])
@pytest.mark.parametrize("price", [0.02, 0.495, 0.97])
@pytest.mark.parametrize("towards", ["more likely", "less likely"])
@pytest.mark.parametrize("size", list(L.SIZES))
def test_the_two_worlds_average_to_the_price(price, before, towards, size):
    x, y = L.split(price, before, towards, size)
    assert 0 < x < 1 and 0 < y < 1 and before * x + (1 - before) * y == pytest.approx(price, abs=1e-9)
    assert (x > y) == (towards == "more likely") and abs(math.log(x / (1 - x)) - math.log(y / (1 - y))) == pytest.approx(L.SIZES[size], abs=1e-6)


def test_the_examples_of_the_decision_note():
    """ARJUN_DECISIONS_dec24.md, section 4: with 76.1% and 49.5%, 40/30/20% in the other world give 52/56/59%."""
    for other, want in ((0.4, 0.525), (0.3, 0.556), (0.2, 0.588)):
        gap = math.log(want / (1 - want)) - math.log(other / (1 - other))
        assert L.solve(0.495, 0.761, gap) == pytest.approx(want, abs=1e-3)


def test_no_difference_gives_todays_number_and_a_misfit_is_refused():
    assert L.split(0.495, 0.761, L.NO) == (0.495, 0.495)
    assert L.split(0.3, 0.6, L.ONLY) == (0.5, 0.0)
    for bad in ((0.7, 0.6, L.ONLY, None), (0.5, 0.5, "more likely", "huge"), (0.5, 0.5, "maybe", "much"), (0.0, 0.5, "more likely", "much"), (0.5, 0.0, "more likely", "much")):
        with pytest.raises(L.LinkMarketError):
            L.split(*bad)


def test_only_a_later_link_from_a_market_without_its_condition_is_meant():
    pk = _pack()
    assert [p["id"] for p in L.links(pk)] == ["B"]
    assert not L.links({**pk, "structure": "routes"})
    free = copy.deepcopy(pk)
    free["parts"][1]["given"] = None
    counted = copy.deepcopy(pk)
    counted["parts"][1]["start"]["kind"] = "category"
    assert not L.links(free) and not L.links(counted) and not L.links(_reveal()[0])


def test_the_forecast_uses_the_finished_chance_of_the_earlier_link_and_the_old_one_is_untouched():
    pk = _pack(first_from_market=False)
    news = pk["news"]["items"][0]["id"]
    j = _judgement([_item(news, "A", 0.3, towards="Yes")])
    before_pack, before_j, old = copy.deepcopy(pk), copy.deepcopy(j), _finish(pk, j)
    res = L.apply(pk, j, copy.deepcopy(ANSWER), _finish)
    assert pk == before_pack and j == before_j
    kept, a, price = res["pack"]["link_market"]["B"], _ps(old)["A"], pk["parts"][1]["start"]["p"]
    assert kept["before"] == a != pk["parts"][0]["start"]["p"] and kept["price"] == price
    x = res["pack"]["parts"][1]["start"]["p"]
    assert a * x + (1 - a) * kept["if_not"] == pytest.approx(price, abs=1e-9)
    assert _ps(res)["A"] == a and res["q"] == pytest.approx(a * x) and res["q"] > old["q"]
    assert res["valid"] == old["valid"] and res["l1"]["checks"]["schema"]["ok"] and res["harness"]["code_numbers"]["ok"]
    s = res["pack"]["parts"][1]["start"]["sentence"]
    assert ANSWER["links"][0]["why"] in s and "give the market's price" in s and "does not assume" not in s + (res["pack"]["parts"][1]["start"]["note"] or "")
    assert not L.links(res["pack"])  # it cannot be repaired twice
    none = L.apply(pk, j, {"links": [{**ANSWER["links"][0], "towards": L.NO, "size": ""}]}, _finish)
    assert none["q"] == old["q"]


@pytest.mark.parametrize("change, said", [({"part": "A"}, "exactly these parts"), ({"towards": "up"}, "'towards'"), ({"size": "huge"}, "'size'"), ({"why": ""}, "empty"),
                                          ({"why": "Labor would then be at 70%."}, "why"), ({"why": "<one sentence>"}, "empty")])
def test_a_bad_answer_changes_nothing(change, said):
    pk = _pack()
    bad = {"links": [{**ANSWER["links"][0], **change}]}
    assert any(said in e for e in L.errors(copy.deepcopy(bad), pk))
    with pytest.raises(L.LinkMarketError):
        L.apply(pk, _judgement(), bad, _finish)


def test_the_prompt_holds_no_price_and_no_number_to_copy():
    pk = _pack()
    text = L.prompt(pk, _finish(pk, _judgement())["record"])
    assert "%" not in text.split("Everything is as of")[0] and str(pk["parts"][1]["start"]["p"]) not in text
    for t in pk["denied"]["tickers"]:
        assert t not in text


def test_a_stored_forecast_gets_a_second_one_beside_it(tmp_path):
    from implied.method.harness.assemble import write_outputs
    pk, j = _pack(), _judgement()
    res = _finish(pk, j)
    write_outputs(tmp_path, pk, res, j, {})
    names = ("pack.json", "judgement.json", "record.json", "result.json")
    was = {n: (tmp_path / n).read_bytes() for n in names}
    got = L.run(tmp_path, copy.deepcopy(ANSWER))
    assert got["was"] == res["q"] and got["now"] > got["was"] and got["valid"] == res["valid"]
    assert {n: (tmp_path / n).read_bytes() for n in names} == was
    page = (tmp_path / "link_market" / "report.html").read_text(encoding="utf-8")
    assert "rarely pushed out before the vote" in page
    assert [x["part"] for x in L.scan(tmp_path)] == ["B"]  # the repaired copy is not listed again
    rec = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    rec["q"] += 0.01
    (tmp_path / "record.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(L.LinkMarketError, match="does not reproduce"):
        L.run(tmp_path, copy.deepcopy(ANSWER))


def _prices(*rows):
    """(judgement items, the pack's items by id) for prices on link B: (chance it points to, push)."""
    its = [{"id": f"m{k}", "part": "B", "use": True, "log_lr": lr, "suggests": s, "why": "A price"} for k, (s, lr) in enumerate(rows)]
    return its, {i["id"]: {"kind": "market_context", "detail": {"price": 0.5}, "relation": "context"} for i in its}


@pytest.mark.parametrize("rows", [[(0.6, 0.42)], [(0.6, 0.3), (0.62, 0.2)], [(0.6, 0.4), (0.6, 0.4)], [(0.9, 0.1), (0.6, 0.4), (0.6, 0.4)], [(0.4, -0.3), (0.6, 0.4)], [(0.35, -0.6), (0.3, -0.2)]])
def test_a_higher_start_never_ends_lower_and_no_price_goes_past_what_it_says(rows):
    old, ends = L.logit(0.5), []
    for k in range(-40, 41):
        its, known = _prices(*rows)
        new = old + k / 20
        less, gone = L._shorten(its, known, "B", old, new)
        ends.append(new + sum(i["log_lr"] for i in its))
        if not k:
            assert [i["log_lr"] for i in its] == [lr for _, lr in rows] and not less and not gone
        for i, (_, lr) in zip(its, rows):
            assert abs(i["log_lr"]) <= abs(lr) + 1e-12 and i["log_lr"] * lr >= 0
        if len(rows) == 1 and not gone:
            assert new + its[0]["log_lr"] <= max(L.logit(rows[0][0]), old + rows[0][1]) + 1e-9
    assert all(b >= a - 1e-9 for a, b in zip(ends, ends[1:]))


def test_the_page_shows_the_range_and_an_earlier_answer_is_kept(tmp_path):
    from implied.method.harness.assemble import write_outputs
    pk, j = _pack(), _judgement()
    write_outputs(tmp_path, pk, _finish(pk, j), j, {})
    got = L.run(tmp_path, copy.deepcopy(ANSWER))
    page = (tmp_path / "link_market" / "report.html").read_text(encoding="utf-8")
    assert got["lowest"] < got["was"] < got["now"] < got["highest"]
    assert f"anywhere from {L._round(got['lowest'])} to {L._round(got['highest'])}" in page and "we have not measured it" in page
    assert json.loads((tmp_path / "link_market" / "record.json").read_text(encoding="utf-8"))["record_id"] != pk["record_id"]
    L.run(tmp_path, {"links": [{**ANSWER["links"][0], "towards": L.NO, "size": ""}]})
    assert (tmp_path / "link_market-1" / "report.html").read_text(encoding="utf-8") == page and (tmp_path / "link_market" / "report.html").is_file()


def test_no_difference_leaves_no_odd_line_and_a_reason_gets_its_full_stop():
    pk, j = _pack(), _judgement()
    none = L.apply(pk, j, {"links": [{**ANSWER["links"][0], "towards": L.NO, "size": "", "why": "We see no reason either way"}]}, _finish)
    assert not any("link-market" in f for f in none["flags"]) and "either way. " in none["pack"]["parts"][1]["start"]["sentence"] + " "
    some = L.apply(pk, j, {"links": [{**ANSWER["links"][0], "why": "A winner is rarely pushed out"}]}, _finish)
    assert "rarely pushed out. So we start" in some["pack"]["parts"][1]["start"]["sentence"]


def test_a_reason_that_says_the_opposite_is_refused():
    pk = _pack()
    bad = {"links": [{**ANSWER["links"][0], "why": "Labor wins less often under this leader, so the step is far less likely."}]}
    assert any("only speaks of" in e for e in L.errors(bad, pk))


def test_no_model_is_asked_when_the_reasons_may_hold_the_hidden_price():
    pk = _pack()
    text = L.prompt(pk, _finish(pk, _judgement())["record"])
    assert L.may_ask(pk, {}, text) and L.may_ask(pk, {"harness": {"answer_hidden": {"ok": True}}}, text)
    assert not L.may_ask(pk, {"harness": {"answer_hidden": {"ok": False}}}, text)
    hidden = {**pk, "denied": {**pk["denied"], "tickers": ["KXSECRET-27"]}}
    assert not L.may_ask(hidden, {}, text + " KXSECRET-27")


def test_a_forecast_that_fails_the_checks_ends_with_an_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(L, "run", lambda *a: {"valid": False, "failed": ["market_bounds"]})
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    assert L.main(["apply", str(tmp_path), "--answer", str(tmp_path / "a.json")]) == 3 and "do not use it" in capsys.readouterr().out


def test_every_repaired_link_is_checked_for_its_direction(monkeypatch):
    """With several prices on a link, their shares can turn an answer round, also when more than one link is repaired: refused."""
    pk, j = _pack(), _judgement()
    c = {**copy.deepcopy(pk["parts"][1]), "id": "C"}
    pk["parts"].append(c)
    answer = {"links": [{**ANSWER["links"][0], "size": "much"}, {**ANSWER["links"][0], "part": "C", "size": "much"}]}

    def finish(turned):
        def f(p, _):
            ps = {x["id"]: x["start"]["p"] for x in p["parts"]}
            if turned and p.get("link_market"):
                ps[turned] = pk["parts"][1]["start"]["p"] - 0.01
            return {"record": {"decomposition": {"sub_questions": [{"id": k, "p": v} for k, v in ps.items()]}}, "flags": [], "q": math.prod(ps.values())}
        return f
    assert L.apply(pk, j, copy.deepcopy(answer), finish(None))["q"] > finish(None)(pk, j)["q"]
    for turned in ("B", "C"):
        with pytest.raises(L.LinkMarketError, match=f"step {turned}"):
            L.apply(pk, j, copy.deepcopy(answer), finish(turned))
