"""harness-v0.4.14: the faults of the code check of 27 December 2026 (docs/reviews/CODE_CHECK_dec27.md). Each test fails on v0.4.13, except two sentences that were read rightly before and must stay so."""
import copy
import json

import pytest
from test_harness_v4 import ALB, AS_OF, CHAIN, SPEC, Stub, _au_snapshot, _item, _judgement, _past, _run, choose_reply, news_search
from test_harness_v45 import Sees
from test_link_market import ANSWER, _finish, _pack

from implied.method.harness import cli, counts as C, link_market as L, odds_seen as O, reason as R, run4, scoreboard, skill_data as K
from implied.method.harness.snapshot import Snapshot
from implied.method.signals.same_kind import SameKind

HOTDOG = {"text": "Will Costco change the price of hot dog combo before 2028?", "resolution_criteria": ""}
OFFICE = {"text": "Will Manhattan’s overall office vacancy rate for Q4 2026 be below 18.0%?", "resolution_criteria": ""}
TAIWAN = {"text": "Between 25 December 2026 and 30 April 2027, will China officially announce a named large-scale military exercise around Taiwan?", "resolution_criteria": ""}
LABOR = {"text": "Will Albanese and Labor win more than 50% of the seats at the next election?", "resolution_criteria": ""}
ALBO = {"text": "Will Anthony Albanese lead Labor to a win at the next election?", "resolution_criteria": ""}
PERMITS = {"text": "Will the number of housing units authorized by building permits in Connecticut be above 3500?", "resolution_criteria": ""}


@pytest.mark.parametrize("q, text", [
    (HOTDOG, "Trader Joe's 19-cent bananas have not been immune from market pressures, which implies the price has moved."),
    (HOTDOG, "Costco Has Charged $1.50 for Its Hot Dog Since the 1980s; Now It’s Paying Shareholders $13.3 Billion"),
    (HOTDOG, "Costco Just Brought Back A Fan-Favorite Food Court Dessert, not a hot dog, And It’s Only $2.99"),
    (OFFICE, '{"title":"Manhattan Office Odds & Predictions","url":"public.com"},{"title":"23.3% Manhattan Vacancy Rate, Office Outlook","url":"x.com"}'),
    (OFFICE, "Will Manhattan's Q4 2026 office vacancy rate be below 18%? Signal and Kalshi Odds")])
def test_a_price_or_a_rate_is_no_betting_odds(q, text):
    assert O.odds_in(text, q) == ([], [])


@pytest.mark.parametrize("q, text, value", [
    (TAIWAN, '{"title":"Will China launch a large-scale military exercise around Taiwan by June 30, 2027? TPG Forecast: 40%","url":"x.com"}', 0.4),
    (TAIWAN, "A forecaster put the chance of a large, announced exercise around Taiwan by June 30, 2027 at 40%.", 0.4),
    (TAIWAN, "Analysts disagree, and a forecaster put the odds of a major drill by 30 June 2027 at 40%.", 0.4),
    (PERMITS, 'The Kalshi market was at 57% for "Above 3,500 units" as of October 10, 2026.', 0.57),
    (OFFICE, "Kalshi traders put the chance that Q4 2026 Manhattan vacancy falls below 18.0% at about 54%.", 0.54),
    (LABOR, "Labor is favourite again at $1.25, Sportsbet says, with Dutton far behind.", 0.8),
    (LABOR, "The $1.25 favourite and Taylor met on Sunday; Labor and Albanese lead with punters.", 0.8),
    (LABOR, "Albanese is paying around $1.25 to win the election for Labor.", 0.8),
    (ALBO, "What is the probability that Albanese wins the election? Our model says 82%.", 0.82),
    (LABOR, "Labor is expected to do well. Polymarket traders give Labor over 50% to win.", 0.5),
    (ALBO, "Albanese is favourite again at $1.25 to win the election for Labor.", 0.8),
    (LABOR, "A Labor win of the seats is trading at over 50% on Polymarket.", 0.5),
    (LABOR, "Kalshi sees Labor at more than **50%** of a win.", 0.5),
    (HOTDOG, "Sportsbet has a Costco hot dog price change at $1.25.", 0.8),
    (HOTDOG, "Kalshi traders put a change of the Costco hot dog price at 12%.", 0.12)])
def test_a_chance_on_the_question_is_seen(q, text, value):
    assert [h["value"] for h in O.odds_in(text, q)[0]] == [value]


def test_a_list_of_chances_below_its_heading_is_seen():
    text = "Prediction market odds for the next election:\n- Taylor: 15%\n- Bandt: 3%\n- Albanese: 82%\n"
    assert 0.82 in [h["value"] for h in O.odds_in(text, ALBO)[0]]


def test_the_quote_of_a_link_is_its_title():
    text = '{"title":"Weather","url":"a.com"},{"title":"Hot dog price: Kalshi odds of a Costco change 12%","url":"b.com"},{"title":"More","url":"c.com"}'
    assert O.odds_in(text, HOTDOG)[0][0]["quote"] == "Hot dog price: Kalshi odds of a Costco change 12%"


def test_the_checks_agree_with_the_warning_at_the_top(tmp_path):
    js = [_judgement([_item("m1", "B", lr)], web_items=[]) for lr in (-0.4, -0.4, -0.1, -0.2)]
    res, _ = _run(tmp_path, Sees(js, ["judge", "judge-again"]), "claude", votes=3)
    saved = json.loads((tmp_path / "o" / "result.json").read_text(encoding="utf-8"))
    assert res["valid"] and saved["price_seen"]["where"] == "other" and saved["harness"]["answer_hidden"]["ok"] is False
    assert "none found" not in (tmp_path / "o" / "report.html").read_text(encoding="utf-8")


def test_the_page_says_that_one_of_three_answers_failed(tmp_path):
    good, bad = _judgement([_item("m1", "B")], web_items=[]), _judgement([_item("m1", "B")], web_items=[], because="")
    res, _ = _run(tmp_path, Stub([bad, bad, good, good]), "claude", votes=3)
    page = (tmp_path / "o" / "report.html").read_text(encoding="utf-8")
    assert res["valid"] and "evidence three times" in page and "One of the three answers was missing or failed our checks and does not count. The others all gave" in page


@pytest.mark.parametrize("second, warned", [(None, True), ("good", False)])
def test_an_unreadable_choice_is_asked_again_and_then_named(tmp_path, second, warned):
    class Cut(Stub):
        def run(self, prompt, out_dir, **kw):
            r = super().run(prompt, out_dir, **kw)
            return {**r, "reply": '{"markets": [{"id": "m1", "pa' if out_dir.name == "choose" or not second else json.dumps(choose_reply(prompt))} if "choose" in out_dir.name else r

        def reply(self, prompt):
            if "It did not pass the checks:\n- it was not one complete JSON object" in prompt:
                return {}
            return super().reply(prompt)
    res, n = _run(tmp_path, Cut([_judgement([] if warned else [_item("m1", "B")], web_items=[])]), "claude")
    assert res["valid"] and n[:3] == ["plan", "choose", "repair-choose"]
    assert ("could not read which markets" in (tmp_path / "o" / "report.html").read_text(encoding="utf-8")) is warned


def test_a_failed_forecast_does_not_become_valid_by_link_market(tmp_path):
    from implied.method.harness.assemble import write_outputs
    pk, j = _pack(), _judgement()
    res = _finish(pk, j)
    write_outputs(tmp_path, pk, {**res, "valid": False, "failed": ["judgement_schema"]}, j, {})
    with pytest.raises(L.LinkMarketError, match="failed our own checks"):
        L.run(tmp_path, copy.deepcopy(ANSWER))
    assert not (tmp_path / "link_market").exists()
    seen = {"where": "shown", "kind": "betting", "quote": "at 23%", "votes": 1, "of": 1}
    write_outputs(tmp_path, pk, {**res, "price_seen": seen}, j, {})
    L.run(tmp_path, copy.deepcopy(ANSWER))
    assert "came across betting odds" in (tmp_path / "link_market" / "report.html").read_text(encoding="utf-8")


def test_a_case_that_is_only_a_date():
    same = [("Q1 2026", "Q1 2026"), ("Q1 FY2025", "Q1 FY2025"), ("March 2026", "March 2026"), ("2019", "2019"), ("Costco Q4 2025", "Costco Q4 2025"), ("Costco fourth quarter 2025", "Costco Q4 2025")]
    other = [("Q1 2026", "Q2 2026"), ("Q1 FY2025", "Q3 FY2026"), ("Q1 FY2025", "Q1 FY2026"), ("March 2026", "April 2026"), ("2019", "2020")]
    assert all(C.same_case(a, b) for a, b in same) and not any(C.same_case(a, b) for a, b in other)


@pytest.mark.parametrize("covered, broken, says", [("2026-11-30T00:00:00Z", False, "prices up to 17 December 2026 and news up to 30 November 2026"), (None, True, "but without any news")])
def test_the_top_line_does_not_promise_newer_news(tmp_path, monkeypatch, covered, broken, says):
    def down(term, as_of=None):
        raise RuntimeError("database disk image is malformed")
    monkeypatch.setattr("implied.method.harness.pack.NEWS_INDEX", "index.sqlite")  # GitHub has none
    if covered:
        monkeypatch.setattr("implied.method.harness.pack.NEWS_COVERED_UNTIL", covered)
    run4.run_parts(_au_snapshot(), tmp_path / "o", question_spec=SPEC, backend=Stub([_judgement([_item("m1", "B")])]), model="ollama:stub", same_kind=SameKind(_past()), search=down if broken else news_search)
    assert says in (tmp_path / "o" / "report.html").read_text(encoding="utf-8")


def test_a_finished_session_without_a_comparison_market_cannot_change(tmp_path, monkeypatch, capsys):
    s = _au_snapshot()
    s = Snapshot([r for r in s.rows if r["event_ticker"] != ALB], {k: v for k, v in s.events.items() if k != ALB}, AS_OF, "fixture")
    s.path = "fixture"
    monkeypatch.setattr(K, "DEFAULT_ROOT", tmp_path / "skill")
    monkeypatch.setattr(cli, "get_snapshot", lambda a: s)
    monkeypatch.setattr(run4.S, "load", lambda p: s)
    monkeypatch.setattr(run4, "_same_kind", lambda: SameKind(_past()))
    real, out = R.news_for, tmp_path / "o"
    monkeypatch.setattr(R, "news_for", lambda *a, **k: real(*a, **{**k, "search": news_search}))

    def stage(name, file=None, obj=None, *more):
        if file:
            (out / file).write_text(json.dumps(obj), encoding="utf-8")
        return cli.main_forecast(["--stage", name, "--out", str(out), *more])
    stage("plan", None, None, "Will Albanese still be prime minister after the election?")
    stage("choose", "plan.json", {"question": {k: v for k, v in SPEC.items() if k != "search_terms"}, **CHAIN})
    stage("prepare", "choice.json", choose_reply((out / "choose_prompt.txt").read_text(encoding="utf-8")))
    stage("prepare", "count.json", {"counts": [], "none_found": "x"})
    assert stage("finish", "judgement.json", _judgement([_item("n1", "B")], web_items=[])) == 0
    was = (out / "report.html").read_bytes()
    assert stage("finish", "judgement.json", _judgement([_item("n1", "B", -0.4)], web_items=[])) == 2 and (out / "report.html").read_bytes() == was


def test_a_torn_log_line_does_not_swallow_the_next_forecast(tmp_path):
    _run(tmp_path, Stub([_judgement([_item("m1", "B")], web_items=[])]), "claude")
    log = tmp_path / "log.jsonl"
    log.write_bytes(b'{"id": "a"}\n{"question": "Will Orb\xc3')
    scoreboard.append(tmp_path / "o", path=log)
    assert len(scoreboard.read_log(log)) == 2


def test_a_price_download_that_is_cut_short_is_refused():
    from implied.method.bank import kalshi_live

    class Fetch:
        def get(self, path, params=None):
            return b'{"series": []}' if path == "series" else b'{"events": [], "cursor": "x"}' if not params["cursor"] else b'{"error": "busy"}'
    with pytest.raises(RuntimeError, match="not complete"):
        kalshi_live.pull(Fetch(), now=1, say=lambda s: None)


def test_a_brief_says_how_often_the_model_was_asked():
    from implied.method.brief import _spread
    assert _spread({"view": {"range": {"votes": [0.2], "asked": 3}}}) == "Asked 3 times: 20%; the rest failed our checks or is missing."
    assert _spread({"view": {"range": {"votes": [], "asked": 0}}}) == "The model was asked once."
