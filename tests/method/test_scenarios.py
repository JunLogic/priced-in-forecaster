"""Item A13, step 4: P(X) = P(X|A)P(A) + P(X|B)P(B). The scenarios cannot overlap, they add up to 100%, and the finished forecast is only read. Offline."""
import copy
import json

import pytest

from implied.method.harness import scenarios as S
from implied.method.harness.snapshot import Snapshot

Q = {"text": "Will Anthony Albanese be the next Australian prime minister?", "resolution_criteria": "YES if Anthony Albanese is sworn in.", "deadline": "2028-12-31", "event_ticker": None}
AS_OF = 1798131000


def _row(ticker, event, title, sub, price, exclusive=True, **k):
    return {"ticker": ticker, "event_ticker": event, "series_ticker": event.split("-")[0], "event_title": title, "market_title": title, "title": title, "yes_sub_title": sub, "price": price,
            "bid": price - 0.01, "ask": price + 0.01, "mutually_exclusive": exclusive, "open_interest": 900, "volume_24h": 50, "volume": 900, "category": "Politics", "close_time": 1850000000,
            "rules_primary": f"If {sub} wins, then Yes.", "updated_time": AS_OF, **k}


def _snap(prices=(0.40, 0.45, 0.10), extra=(), events=None):
    house = [_row(f"HOUSE-28-{x}", "HOUSE-28", "Australian House election winner?", x, p) for x, p in zip(("Labor", "Coalition", "One Nation"), prices)]
    pm = [_row(f"PM-28-{x}", "PM-28", "Prime Minister of Australia after the next election?", x, p) for x, p in (("Anthony Albanese", 0.3), ("Angus Taylor", 0.65))]
    noise = [_row(f"N{i}-1", f"N{i}", f"Thing {i} in Norway?", "Yes", 0.5) for i in range(30)]  # word weights need other events
    return Snapshot([*house, *pm, *noise, *extra], events or {}, AS_OF)


def _pack(denied=("PM-28-Anthony Albanese",)):
    return {"question": Q, "plan": {"parts": [{"id": "A", "question": Q["text"], "market_searches": ["Australian House election winner"], "entities": ["Australian"]}]},
            "denied": {"tickers": list(denied)}, "as_of": "2026-12-22T00:00:00Z", "snapshot": {"id": "fixture", "as_of": "2026-12-22T00:00:00Z"}}


REC = {"q": 0.39, "question": Q, "evidence": [{"kind": "news", "enabled": True, "claim": "He says he will stay.", "published_at": "2026-12-07", "log_lr": 0.25},
                                              {"kind": "market", "enabled": True, "claim": "A market stands at 23%", "published_at": "2026-12-07", "log_lr": 0.1},
                                              {"kind": "news", "enabled": False, "claim": "Left out.", "published_at": "2026-12-07", "log_lr": 0}]}
CHOICE = {"event": "e1", "why": "A leader needs his party to win.", "scenarios": [{"name": "Labor wins the election", "outcomes": ["e1.1"]}]}


def _ev(snap=None, pack=None):
    return S.events(snap or _snap(), pack or _pack())[0][0]


def _answer(a=70, b=1):
    return {"scenarios": [{"id": "s1", "why": "He would only have to stay leader until the vote.", "chance_of_yes": a}, {"id": "rest", "why": "Without a win he has no path.", "chance_of_yes": b}]}


def test_the_hidden_market_hides_its_whole_event_and_no_price_is_shown():
    shown, by = S.events(_snap(), _pack())
    assert [e["event"] for e in shown] == ["Australian House election winner?"]
    assert "PM-28" not in json.dumps(shown) and "0.4" not in json.dumps(shown) and set(by) == {"e1"}
    own = _pack(denied=())
    own["question"] = {**Q, "event_ticker": "PM-28"}
    assert all("Prime Minister" not in e["event"] for e in S.events(_snap(), own)[0])
    own["question"] = {**Q, "event_ticker": "HOUSE-28"}  # the question's own event, also when no single market in it looks like the question
    assert not S.events(_snap(), own)[0]


@pytest.mark.parametrize("prices", [(0.40, 0.45, 0.10), (0.5, 0.5, 0.2), (0.4, 0.4, 0.2), (0.333, 0.333, 0.333)])
def test_the_scenarios_always_add_up_to_one(prices):
    _, by = S.events(_snap(prices), _pack())
    for groups in ([["e1.1"]], [["e1.1"], ["e1.2"]], [["e1.1", "e1.3"], ["e1.2"]]):
        rows = S.chances({"event": "e1", "scenarios": [{"name": str(k), "outcomes": g} for k, g in enumerate(groups)]}, by)["rows"]
        assert sum(r["p"] for r in rows) == pytest.approx(1, abs=1e-12) and all(r["p"] >= 0 for r in rows)
        got = S.combine(rows, [{"scenarios": [{"id": r["id"], "why": "x", "chance_of_yes": 30} for r in rows]}])
        assert got["q"] == pytest.approx(0.3)  # the same answer everywhere gives that answer


def test_an_event_whose_prices_do_not_add_up_or_that_can_have_two_winners_is_not_offered():
    assert not S.events(_snap((0.2, 0.2, 0.1)), _pack())[0]
    assert not S.events(_snap((0.6, 0.6, 0.6)), _pack())[0]
    loose = _snap()
    for r in loose.by_event["HOUSE-28"]:
        r["mutually_exclusive"] = False
    assert not S.events(loose, _pack())[0]
    empty = _snap()
    for r in empty.by_event["HOUSE-28"]:
        r["open_interest"] = r["volume_24h"] = 0
    assert not S.events(empty, _pack())[0]


def test_overlap_and_unknown_outcomes_are_refused():
    _, by = S.events(_snap(), _pack())
    twice = {**CHOICE, "scenarios": [{"name": "a", "outcomes": ["e1.1"]}, {"name": "b", "outcomes": ["e1.1", "e1.2"]}]}
    assert any("overlap" in e for e in S.choose_errors(twice, by))
    with pytest.raises(S.ScenarioError):
        S.chances(twice, by)
    assert S.choose_errors({**CHOICE, "scenarios": [{"name": "a", "outcomes": ["e2.1"]}]}, by)
    assert S.choose_errors({**CHOICE, "event": "e9"}, by) and not S.choose_errors(CHOICE, by) and not S.choose_errors({"event": "", "why": "", "scenarios": []}, by)


def test_prices_above_100_are_scaled_down_outcome_by_outcome():
    """Checked by value: with the error pushed into the last row, a sum of 1 proved nothing."""
    _, by = S.events(_snap((0.5, 0.5, 0.2)), _pack())
    ch = S.chances({"event": "e1", "scenarios": [{"name": "a", "outcomes": ["e1.1"]}, {"name": "b", "outcomes": ["e1.2", "e1.3"]}]}, by)
    assert [r["p"] for r in ch["rows"]] == pytest.approx([0.5 / 1.2, 0.7 / 1.2], abs=1e-12) and ch["sum"] == pytest.approx(1.2)
    rows = S.chances(CHOICE, by)["rows"]
    assert [r["p"] for r in rows] == pytest.approx([0.5 / 1.2, 0.7 / 1.2], abs=1e-12) and rows[1]["outcomes"][:2] == ["Coalition", "One Nation"]
    _, low = S.events(_snap((0.4, 0.4, 0.1)), _pack())  # below 100% nothing is scaled up: the rest is what is missing
    assert [r["p"] for r in S.chances({"event": "e1", "scenarios": [{"name": "all", "outcomes": ["e1.1", "e1.2", "e1.3"]}]}, low)["rows"]] == pytest.approx([0.9, 0.1], abs=1e-12)


def _with_unpriced(prices, price=0.05):
    lonely = _row("HOUSE-28-Ind", "HOUSE-28", "Australian House election winner?", "Independents", price)
    lonely.update(bid=0.0, ask=0.6)  # nobody knows its price
    members = {"HOUSE-28": {"markets": [{"ticker": f"HOUSE-28-{x}", "yes_sub_title": x} for x in ("Labor", "Coalition", "One Nation", "Ind", "Nats")]}}
    return _snap(prices, extra=[lonely], events=members)


def test_an_outcome_without_a_usable_price_is_named_and_never_vanishes(tmp_path):
    shown, by = S.events(_with_unpriced((0.4, 0.4, 0.1)), _pack())
    assert shown[0]["also_listed"] == ["Independents", "Nats"] and [o["outcome"] for o in shown[0]["outcomes"]] == ["Labor", "Coalition", "One Nation"]
    rest = S.chances(CHOICE, by, shown[0]["also_listed"])["rows"][-1]
    assert rest["outcomes"] == ["Coalition", "One Nation", "Independents", "Nats", S.NOBODY] and rest["p"] == pytest.approx(0.6)
    shown, by = S.events(_with_unpriced((0.5, 0.42, 0.1)), _pack())  # no room left
    every = {**CHOICE, "scenarios": [{"name": "Labor wins", "outcomes": ["e1.1"]}, {"name": "Others win", "outcomes": ["e1.2", "e1.3"]}]}
    ch = S.chances(every, by, shown[0]["also_listed"])
    assert len(ch["rows"]) == 2 and ch["no_room"] == ["Independents", "Nats", S.NOBODY]
    ch = S.chances(CHOICE, by, shown[0]["also_listed"])  # "anything else" holds only what carries weight: never the same thing there and under "0%"
    assert ch["rows"][-1]["outcomes"] == ["Coalition", "One Nation"] and ch["no_room"] == ["Independents", "Nats", S.NOBODY]
    assert not S.events(_with_unpriced((0.4, 0.4, 0.1), price=0.2), _pack())[0]  # 20% without a real price is too much


def test_the_questions_own_market_is_found_again_in_every_mode():
    """With --use-target-price, or free text without a market, the first run stores nothing as hidden."""
    q = {**Q, "text": "Will Anthony Albanese be Prime Minister of Australia after the next election?"}
    open_ = {**_pack(denied=()), "question": q, "_target": {"ticker": "PM-28-Anthony Albanese"}}
    assert [e["event"] for e in S.events(_snap(), open_)[0]] == ["Australian House election winner?"]
    said = _snap(extra=[_row(f"SAME-{x}", "SAME", "Who will lead Canberra in 2029?", x, p) for x, p in (("A", 0.5), ("B", 0.5))])
    assert "SAME-A" in S.hidden(said, _pack(denied=("SAME-A",)))  # only the model had called it the same question: no wording gives it away here
    assert "PM-28-Anthony Albanese" in S.hidden(_snap(), {**open_, "_target": None, "question": {**q, "market_ticker": "PM-28-Anthony Albanese"}})
    assert "PM-28-Anthony Albanese" in S.hidden(_snap(), open_) and "HOUSE-28-Labor" not in S.hidden(_snap(), open_)


def test_a_closed_event_is_not_offered_and_the_judge_knows_date_and_rule():
    old = _snap()
    for r in old.by_event["HOUSE-28"]:
        r["close_time"] = AS_OF - 86400
    assert not S.events(old, _pack())[0]
    ev, by = _ev(), S.events(_snap(), _pack())[1]
    p = S.judge_prompt(_pack(), REC, ev, S.chances(CHOICE, by)["rows"])
    assert ev["closes"] and f"settled by {ev['closes']}" in p and "If Labor wins, then Yes." in p


def test_limits_of_what_may_be_offered():
    wide = _snap()
    for r in wide.by_event["HOUSE-28"][1:]:
        r.update(bid=r["price"] - 0.05, ask=r["price"] + 0.30, price=r["price"])
    assert not S.events(wide, _pack())[0]  # one outcome with a real price is not enough
    assert not S.usable([_row("A-1", "A", "x", "x", 0.95)])


def test_the_sum_is_the_one_of_the_formula_and_the_middle_answer_counts():
    _, by = S.events(_snap(), _pack())
    rows = S.chances(CHOICE, by)["rows"]
    assert [(r["name"], round(r["p"], 6)) for r in rows] == [("Labor wins the election", 0.4), ("Anything else", 0.6)]
    got = S.combine(rows, [_answer(80, 0), _answer(70, 1), _answer(50, 5)])
    assert got["q"] == pytest.approx(0.4 * 0.7 + 0.6 * 0.01) and got["lowest"] == pytest.approx(0.4 * 0.5) and got["highest"] == pytest.approx(0.4 * 0.8 + 0.6 * 0.05)
    with pytest.raises(S.ScenarioError):
        S.combine([{**rows[0]}], [_answer()])  # 40% is not everything
    for n in (0, 2):  # no middle answer
        with pytest.raises(S.ScenarioError):
            S.combine(rows, [_answer()] * n)
    sure = S.combine(rows, [_answer(100, 100)])
    assert sure["q"] == 1 - S.FLOOR and S.combine(rows, [_answer(0, 0)])["q"] == S.FLOOR


def test_a_choice_that_is_malformed_or_gives_numbers_is_named():
    _, by = S.events(_snap(), _pack())
    one = lambda **k: {**CHOICE, "scenarios": [{**CHOICE["scenarios"][0], **k}]}  # noqa: E731
    for bad in (one(outcomes=[["e1.1"]]), one(name=5), one(name="Anything else"), one(name="Labor wins (46% likely)"), {**CHOICE, "why": ""}, {**CHOICE, "why": "Labor has a 46% chance."},
                {**CHOICE, "why": 3}, {**CHOICE, "event": ["e1"]}, {**CHOICE, "scenarios": []}, {**CHOICE, "scenarios": [{"name": str(k), "outcomes": ["e1.1"]} for k in range(4)]},
                {**CHOICE, "scenarios": [{"name": "Same", "outcomes": ["e1.1"]}, {"name": "same", "outcomes": ["e1.2"]}]}):
        assert S.choose_errors(bad, by), bad
    four = {**CHOICE, "scenarios": [{"name": f"n{'abcd'[k]}", "outcomes": [f"e1.{k + 1}"]} for k in range(3)]}
    assert not S.choose_errors(four, by)
    rows = S.chances(CHOICE, by)["rows"]
    a = _answer()
    a["scenarios"][0]["why"] = 7
    assert S.judge_errors(a, rows)


def test_news_that_quotes_betting_prices_does_not_reach_the_judge():
    rec = copy.deepcopy(REC)
    for c in ("Traders give Labor a 46% chance.", "Futures imply a 46% chance of a Labor win.", "FedWatch shows 46%.", "Labor is a $1.46% favourite.", "Polymarket: Labor 46%."):
        rec["evidence"].append({"kind": "news", "enabled": True, "claim": c, "published_at": "2026-12-08", "log_lr": 0})
    _, by = S.events(_snap(), _pack())
    p = S.judge_prompt(_pack(), rec, _ev(), S.chances(CHOICE, by)["rows"])
    assert "46" not in p and "He says he will stay" in p
    assert "nothing that we can show" in S.judge_prompt(_pack(), {**REC, "evidence": []}, _ev(), S.chances(CHOICE, by)["rows"])


def test_the_judge_sees_neither_our_forecast_nor_a_chance_nor_a_price():
    _, by = S.events(_snap(), _pack())
    p = S.judge_prompt(_pack(), REC, _ev(), S.chances(CHOICE, by)["rows"])
    assert "He says he will stay" in p and "23%" not in p and "Left out" not in p
    for no in ("39", "0.4", "40%", "60%", "0.25"):
        assert no not in p, no


def test_a_bad_answer_is_named():
    _, by = S.events(_snap(), _pack())
    rows = S.chances(CHOICE, by)["rows"]
    assert not S.judge_errors(_answer(), rows)
    assert S.judge_errors({"scenarios": _answer()["scenarios"][:1]}, rows) and S.judge_errors(_answer(170), rows)
    assert any("in percent" in e for e in S.judge_errors(_answer(0.7), rows))
    assert not S.judge_errors(_answer(0, 100), rows)  # a scenario may make the answer certain
    a = _answer()
    a["scenarios"][0]["why"] = "He has a 70% chance."
    assert S.judge_errors(a, rows)


class Stub:
    model, think = "stub", False

    def __init__(self):
        self.n = 0

    def ask_json(self, prompt, schema, think=False, num_predict=None):
        self.n += 1
        return {"reply": json.dumps(CHOICE if "event" in schema["properties"] else _answer(60 + 5 * self.n)), "stats": []}


OK = {"harness": {"answer_hidden": {"ok": True}}}


def _finished(tmp_path, result=OK):
    f = tmp_path / "f"
    f.mkdir()
    for n, x in (("record.json", REC), ("pack.json", _pack()), ("result.json", result)):
        (f / n).write_text(json.dumps(x), encoding="utf-8")
    return f


def _cli(monkeypatch, snap, be=None):
    from implied.method.harness import cli, snapshot
    monkeypatch.setattr(snapshot, "load", lambda *_: snap)
    monkeypatch.setattr(cli, "judge_backend", lambda m: ("ollama", be))
    return lambda *a: S.main([*map(str, a), "--snapshot", "x"])


def test_from_a_finished_forecast_to_a_page_beside_it(tmp_path, monkeypatch, capsys):
    f, be = _finished(tmp_path), Stub()
    before = {p.name: p.read_bytes() for p in f.iterdir()}
    main = _cli(monkeypatch, _snap(), be)
    assert main("ask", f, "--model", "ollama:stub") == 0 and be.n == 4
    got, out = json.loads((f / "scenarios" / "scenarios.json").read_text(encoding="utf-8")), f / "scenarios"
    assert got["q"] == pytest.approx(0.4 * 0.75 + 0.6 * 0.01) and got["direct"] == 0.39 and got["votes"] == 3 and got["asked"]
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "40% × 75%" in html and "31%" in html and "not been tested" in html and "<script" not in html and "shown neither these prices" in html
    assert "The two dates differ" in html and "too late for our question" not in html.split("Scenario by scenario")[0]
    assert {p.name: p.read_bytes() for p in f.iterdir() if p.is_file()} == before
    # the stored answer, applied again: the same number, an earlier page is kept, and nobody claims to know what the giver had seen
    assert main("apply", f, "--answer", out / "answer.json") == 0 and (f / "scenarios-1" / "report.html").is_file()
    again = json.loads((f / "scenarios" / "scenarios.json").read_text(encoding="utf-8"))
    assert again["q"] == got["q"] and "given by hand" in (f / "scenarios" / "report.html").read_text(encoding="utf-8") and "shown neither" not in (f / "scenarios" / "report.html").read_text(encoding="utf-8")


def test_an_answer_is_refused_for_other_markets_another_question_or_another_day(tmp_path, monkeypatch, capsys):
    """The ids are positions: with Labor unpriced, "Labor wins" once stood on the Coalition's price."""
    f, snap = _finished(tmp_path), _snap()
    _, by = S.events(snap, _pack())
    ans = {"for": S.belongs_to(REC, "fixture", by, "e1"), "choice": CHOICE, "answers": [_answer()]}
    p = tmp_path / "answer.json"
    p.write_text(json.dumps(ans), encoding="utf-8")
    assert _cli(monkeypatch, snap)("apply", f, "--answer", p) == 0
    page = (f / "scenarios" / "report.html").read_bytes()
    gone = _snap((0.40, 0.75, 0.15))
    gone.by_event["HOUSE-28"][0].update(bid=0.0, ask=0.9, price=0.01)
    assert _cli(monkeypatch, gone)("apply", f, "--answer", p) == 2 and "different: markets" in capsys.readouterr().out
    for k, v in (("question", "Will Angus Taylor win?"), ("snapshot", "other"), ("deadline", "2027-12-31")):
        p.write_text(json.dumps({**ans, "for": {**ans["for"], k: v}}), encoding="utf-8")
        assert _cli(monkeypatch, snap)("apply", f, "--answer", p) == 2 and f"different: {k}" in capsys.readouterr().out
    p.write_text(json.dumps({k: v for k, v in ans.items() if k != "for"}), encoding="utf-8")
    assert _cli(monkeypatch, snap)("apply", f, "--answer", p) == 2
    for broken in ("no json", json.dumps({**ans, "for": ["x"]}), json.dumps({**ans, "for": "x"}), json.dumps([1])):
        p.write_text(broken, encoding="utf-8")
        assert _cli(monkeypatch, snap)("apply", f, "--answer", p) == 2, broken
    assert _cli(monkeypatch, snap)("apply", f, "--answer", tmp_path / "none.json") == 2
    later = _snap()
    later.snapshot_id = "tomorrow"
    assert _cli(monkeypatch, later)("offer", f) == 2 and "--other-snapshot" in capsys.readouterr().out and _cli(monkeypatch, later)("offer", f, "--other-snapshot") == 0
    assert (f / "scenarios" / "report.html").read_bytes() == page and not list(f.glob("scenarios-*"))  # a failed try touches nothing


def test_a_faulty_answer_is_left_out_and_the_page_says_so(tmp_path):
    f = _finished(tmp_path)
    shown, by = S.events(_snap(), _pack())
    ans = {"for": S.belongs_to(REC, "fixture", by, "e1"), "choice": CHOICE, "answers": [_answer(70, 1), _answer(990, 1)]}
    got = S.run(f, tmp_path, shown, by, ans, "m", "fixture", "2026-12-22T00:00:00Z")
    assert got["q"] == pytest.approx(0.4 * 0.7 + 0.6 * 0.01) and got["thrown_away"] == 1 and "1 more answer was thrown away" in (tmp_path / "report.html").read_text(encoding="utf-8")
    with pytest.raises(S.ScenarioError):  # a model has to give three
        S.run(f, tmp_path, shown, by, ans, "m", "fixture", "2026-12-22T00:00:00Z", asked=True)


@pytest.mark.parametrize("result", [{}, {"harness": {"answer_hidden": {"ok": False}}}])
def test_no_model_is_asked_unless_the_first_run_is_known_to_have_seen_no_odds(tmp_path, monkeypatch, capsys, result):
    f, be = _finished(tmp_path, result), Stub()
    assert _cli(monkeypatch, _snap(), be)("ask", f, "--model", "ollama:stub") == 2 and be.n == 0 and not (f / "scenarios").exists()


def test_a_usage_limit_leaves_the_earlier_page(tmp_path, monkeypatch, capsys):
    from implied.method.harness.run4 import _Stop
    f, be = _finished(tmp_path), Stub()
    assert _cli(monkeypatch, _snap(), be)("ask", f, "--model", "ollama:stub") == 0
    be.ask_json = lambda *a, **k: (_ for _ in ()).throw(_Stop("model_limit", "x"))
    page = (f / "scenarios" / "report.html").read_bytes()
    assert _cli(monkeypatch, _snap(), be)("ask", f, "--model", "ollama:stub") == 2 and (f / "scenarios" / "report.html").read_bytes() == page


def _page(**k):
    _, by = S.events(_snap(), _pack())
    rows = S.chances(CHOICE, by)["rows"]
    return S.page(k.pop("rec", REC), {**S.combine(k.pop("rows", rows), [k.pop("answer", _answer())]), "event": "Who wins?", "why": "It matters.", "price_sum": 0.95, "url": "https://kalshi.com/x", "model": "m",
                                      "asked": True, "as_of": "2026-12-22", "closes": "2028-12-31", **k})


def test_text_from_a_market_or_a_model_is_escaped():
    rec, bad = copy.deepcopy(REC), "<img src=x>"
    rec["question"] = {**Q, "text": f"Will {bad} happen?"}
    _, by = S.events(_snap(), _pack())
    rows = S.chances({**CHOICE, "scenarios": [{"name": bad, "outcomes": ["e1.1"]}]}, by)["rows"]
    rows[0]["outcomes"] = [bad]
    a = _answer()
    a["scenarios"][0]["why"] = bad
    html = _page(rec=rec, rows=rows, answer=a, event=bad, why=bad, model=bad, no_room=[bad])
    assert "<img" not in html and html.count("&lt;img") >= 8


def test_every_number_on_the_page_is_rounded_the_same_way():
    _, by = S.events(_snap((0.5, 0.42, 0.08)), _pack())
    html = _page(rows=S.chances(CHOICE, by)["rows"], answer=_answer(85, 0), price_sum=1.065)
    assert "43%" in html and "of the 43 points" in html and "of the 42" not in html and "add up to 107%" in html
    assert "As printed" not in html  # 50% x 85% = 42.5, printed 43
    odd = _page(rows=S.chances(CHOICE, S.events(_snap((0.4648, 0.42, 0.08)), _pack())[1])["rows"], answer=_answer(87, 2))
    assert "As printed they give 41%; with the exact numbers it is 42%" in odd


def test_the_page_names_what_has_no_room_and_a_market_that_ends_later():
    html = _page(no_room=["Independents"], price_sum=1.02, closes="2029-09-30")
    assert "count it as 0%: Independents" in html and "too late for our question" in html and "cover everything" not in html
    assert "two dates differ" not in _page() and "What happens in between" in _page(closes="2028-06-30")
    assert "prices of different days" in _page(first_as_of="2026-12-20T00:00:00Z") and "different days" not in _page(first_as_of="2026-12-22T09:00:00Z")
    low = _page(lowest=0.111, highest=0.777)
    assert "lowest answer for every scenario it would be 11%, with the highest 78%" in low


def test_unpriced_outcomes_reach_the_judge_and_the_page_and_the_models_real_name_is_kept(tmp_path, monkeypatch, capsys):
    f, be = _finished(tmp_path), Stub()
    be.model, prompts, real = "stub-7", [], be.ask_json
    be.ask_json = lambda prompt, *a, **k: prompts.append(prompt) or real(prompt, *a, **k)
    assert _cli(monkeypatch, _with_unpriced((0.4, 0.4, 0.1)), be)("ask", f, "--model", "ollama:stub") == 0
    assert "Independents" in prompts[1] and "Nats" in prompts[1]
    got = json.loads((f / "scenarios" / "scenarios.json").read_text(encoding="utf-8"))
    assert "Nats" in got["rows"][-1]["outcomes"] and "Independents" in (f / "scenarios" / "report.html").read_text(encoding="utf-8") and got["model"] == "ollama:stub"


def test_a_prompt_that_names_a_hidden_market_is_not_sent(tmp_path, monkeypatch, capsys):
    from implied.method.harness import scenarios
    monkeypatch.setattr(scenarios, "may_ask", lambda *_: False)
    f, be = _finished(tmp_path), Stub()
    assert _cli(monkeypatch, _snap(), be)("ask", f, "--model", "ollama:stub") == 2 and be.n == 0
