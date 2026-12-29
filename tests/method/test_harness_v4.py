"""harness-v0.4 (Prompt 90): breakdown before prices, hidden answers, the choice hash, starting points, sentences, sums. Offline, stub models."""

from __future__ import annotations

import copy
import json
import re

import pytest

from implied.forecaster.world import LeakError
from implied.method.harness import assemble, bench, cli, counts as C, plan as PL, quality, reason as R, run4, sentences as N, skill_data as K
from implied.method.harness.find import same_question
from implied.method.harness.snapshot import Snapshot
from implied.method.schema import ForecastRecord, PartsRecord, record_from_dict
from implied.method.signals.same_kind import SameKind

from test_harness import AS_OF, _ladder_snapshot, _row

ALB, HOUSE = "KXAUSTPM-28SEP23", "KXAUSTRALIAHOUSE-28"
FAR = 1884866400  # 2029-09-23, the listed last date
SPEC = {"text": "Will Anthony Albanese be Prime Minister of Australia immediately after the first government is sworn in following the next "
                "Australian federal election?",
        "resolution_criteria": "YES if Anthony Albanese holds the office of Prime Minister of Australia when the first government is sworn in after "
                               "the next federal election.",
        "deadline": "2028-12-31", "category": "elections", "edge_cases": [], "search_terms": ["Albanese"]}


def _au_snapshot(alb=0.27):
    rows, events = [], {}

    def event(ev, series, title, outcomes, q, rule):
        members = []
        for code, name, price in outcomes:
            r = _row(f"{ev}-{code}", ev, None, price, title=q.format(name), series=series)
            r.update(strike_type="custom", floor_strike=None, yes_sub_title=name, mutually_exclusive=True, event_title=title, category="elections",
                     close_time=FAR, expiration_time=FAR, rules_primary=rule.format(name), updated_time=AS_OF - 20 * 86400)
            rows.append(r)
            members.append({"ticker": r["ticker"], "status": "active", "market_type": "binary", "strike_type": "custom", "floor_strike": None,
                            "cap_strike": None, "yes_sub_title": name, "title": r["title"]})
        events[ev] = {"event_ticker": ev, "series_ticker": series, "title": title, "sub_title": "", "mutually_exclusive": True,
                      "category": "elections", "tags": [], "settlement_sources": [], "markets": members}
    event(ALB, "KXAUSTPM", "Prime Minister of Australia after the next election?", [("AALB", "Anthony Albanese", alb), ("ATAY", "Angus Taylor", 0.31), ("JCHA", "Jim Chalmers", 0.05)],
          "Will {} become Prime Minister of Australia following the next Australian federal election for the House of Representatives?",
          "If {} becomes Prime Minister of Australia as a result of government formation following the next Australian federal election for the House of "
          "Representatives before Sep 23, 2029 (ET), then the market resolves to Yes.")
    event(HOUSE, "KXAUSTRALIAHOUSE", "Who will win the next Australian House election?", [("ALP", "Australian Labor Party", 0.50), ("LNC", "Liberal/National Coalition", 0.40)],
          "Who will win the next Australian House election?", "If the winner of the next Australian House election is {}, then the market resolves to Yes.")
    event("KXFRANCE-27", "KXFRANCE", "French presidential election winner", [("A", "Jordan Bardella", 0.4), ("B", "Edouard Philippe", 0.3)],
          "Will {} win the next French presidential election?", "If {} wins the next French presidential election, then the market resolves to Yes.")
    lands = "Sweden Norway Denmark Finland Poland Hungary Romania Bulgaria Greece Italy Spain Portugal Ireland Canada Mexico Brazil Chile Peru".split()
    things = ["a hurricane reach Florida", "bitcoin fall below a round number", "a new pope visit Africa", "the album top the charts", "the ship leave port",
              "a merger close", "the bridge open", "a comet be visible", "the strike end", "a patent be granted"]
    for i, c in enumerate(lands):  # other markets, so that word rarity means something
        event(f"KXWIN{i}-27", f"KXWIN{i}", f"Next {c} parliamentary election winner", [("L", f"{c} Labour", 0.4), ("R", f"{c} Unity", 0.4)],
              f"Will {{}} become the largest party following the next federal election for the House of Representatives in {c}?", "If {} wins, then the market resolves to Yes.")
    for i, t in enumerate(things * 4):
        event(f"KXTHING{i}-27", f"KXTHING{i}", f"Thing {i}", [("A", "It happens", 0.2)], f"Will {t} in season {i}?", "If {}, then the market resolves to Yes.")
    lad = _ladder_snapshot()
    return Snapshot(rows + lad.rows, {**events, **lad.events}, AS_OF, "fixture")


def _past():
    names = ["Rishi Sunak", "Justin Trudeau", "Fumio Kishida", "Mark Rutte", "Scott Morrison", "Boris Johnson", "Liz Truss", "Mario Draghi", "Olaf Scholz",
             "Michel Barnier", "Jacinda Ardern", "Leo Varadkar"]
    return [{"venue": "kalshi", "event": f"KXLEAVE{i}-26", "series": f"KXLEAVE{i}", "title": f"Will {n} leave office as prime minister before July?",
             "event_title": f"{n} out?", "outcome_name": "Yes", "category": "politics", "type": "other", "horizon": 200, "day": 400 + i, "yes": int(i < 3)}
            for i, n in enumerate(names)]


def _part(name, question, given="", entities=("Anthony Albanese",), **kw):
    return {"name": name, "question": question, "given": given, "category": "elections", "entities": list(entities),
            "market_searches": ["next Australian House election winner"], "same_kind_searches": ["prime minister leaves office"], **kw}


CHAIN = {"structure": "chain", "note": "Labor has to win and he has to lead it.", "news_searches": ["Albanese"],
         "parts": [_part("Labor wins the election", "Will Labor win the next Australian House election?", entities=["Australian Labor Party"]),
                   _part("Albanese still leads Labor", "Will Anthony Albanese lead Labor at the election?", "Labor wins")]}
CHANGES = [{"event": "A vote on the party leadership", "when": "any time", "direction": "down", "why": "He could lose it."},
           {"event": "Better polls for Labor", "when": "2027", "direction": "up", "why": "Labor would be ahead."}]


def news_search(term, as_of=None):
    return [{"title": "Albanese says he will contest the next election", "url": "https://www.abc.net.au/a", "snippet": "first seen 2026-12-06T00:00:00Z"},
            {"title": "Albanese says he will contest the next election", "url": "https://www.msn.com/b", "snippet": "first seen 2026-12-07T00:00:00Z"},
            {"title": "Leadership rumours grow around Albanese", "url": "https://www.msn.com/c", "snippet": "first seen 2026-12-08T00:00:00Z"}]


def _ids(prompt, pat):
    return [m.group(1) for m in re.finditer(r"^  (\w+): (?:%s)" % pat, prompt, re.M)]


def _item(i, part, lr=-0.2, **kw):
    return {"id": i, "part": part, "use": True, "accept_default": False, "log_lr": lr, "name": "A rival is ready", "learned": "Someone else could lead.",
            "why": "That would end his time in office.", "suggests": None, "already_in_price": False, "same_fact_as": "", **kw}


def _judgement(items=(), **kw):
    return {"items": list(items), "because": "Two things have to happen, and neither is certain.", "would_change": copy.deepcopy(CHANGES),
            "unknowns": ["When the election will be held."], **kw}


LINK = {"shared": "who leads the Labor Party", "link": "If this ends in Yes, somebody else or his party decides whether he stays.", "if_yes": "less likely"}


def choose_reply(prompt, chain=True):
    rivals = [{"id": i, "part": "B" if chain else "A", **LINK, "relation": "bears_on"} for i in _ids(prompt, "Jim Chalmers")]
    ms = [{"id": i, "part": "A", **LINK, "if_yes": "more likely", "relation": "asks_part" if chain else "bears_on"} for i in _ids(prompt, "Australian Labor Party")] + rivals
    same = [i for i in _ids(prompt, "Anthony Albanese") if i.startswith("h")]  # code hid it for its wording; the check confirms that it asks the question
    return {"same_question": same, "markets": ms, "same_kind": [{"part": "B" if chain else "A", "kind": "a leader leaving office", "same_way": [],
                                                               "reverse": re.findall(r"^  ([ab]r\d+):", prompt, re.M)}]}


def _reveal(snap=None, plan=CHAIN, spec=SPEC, choice=choose_reply, same_kind=True, **kw):
    from implied.method.harness.pack import question_for_text
    snap, q = snap or _au_snapshot(), question_for_text(spec)
    pl, errs = PL.clean_plan(copy.deepcopy(plan), q, "elections")
    assert not errs
    sk = SameKind(_past()) if same_kind else None
    cand, hidden = R.open_candidates(snap, q, pl, None, same_kind=sk)
    prompt = PL.choose_prompt(q, pl, cand)
    raw = choice(prompt) if callable(choice) else choice
    return R.reveal(snap, q, pl, cand, hidden, raw, news="gkg", same_kind=sk, category="elections", search=news_search, **kw), prompt


# ------------------------------------------------------------------ the hidden answer
def test_the_market_that_asks_the_question_is_hidden_and_labors_win_stays():
    from implied.method.harness.pack import question_for_text
    snap = _au_snapshot()
    h = same_question(snap, question_for_text(SPEC), None)
    assert f"{ALB}-AALB" in h["tickers"] and f"{HOUSE}-ALP" not in h["tickers"] and f"{ALB}-ATAY" not in h["tickers"]
    pk, prompt = _reveal(snap)
    assert "Anthony Albanese become" not in prompt.split("ALREADY SET ASIDE")[0] and "Australian Labor Party" in prompt and "Angus Taylor" in prompt
    assert f"{ALB}-AALB" not in pk["choice"]["offered_markets"].values()  # listed by title only, not on offer
    assert pk["_target"]["ticker"] == f"{ALB}-AALB" and pk["_target"]["price"] == 0.27
    view = json.dumps(R.view_of(pk))
    assert "AALB" not in view and "27%" not in view and "0.27" not in view
    assert pk["parts"][0]["start"]["ticker"] == f"{HOUSE}-ALP"


@pytest.mark.parametrize("text", ["Will Albanese still be prime minister after the next Australian election?",
                                  "Will Anthony Albanese remain PM of Australia following the next federal election?",
                                  "Will Anthony Albanese be the next Prime Minister of Australia?"])
def test_other_wordings_of_the_question_are_hidden_too(text):
    from implied.method.harness.pack import question_for_text
    h = same_question(_au_snapshot(), question_for_text({**SPEC, "text": text}), None)
    assert h["best"] == f"{ALB}-AALB" and h["tickers"] == [f"{ALB}-AALB"]


def test_the_model_can_add_a_hidden_market_and_never_free_one():
    def choice(prompt):
        c = choose_reply(prompt)
        c["same_question"] = _ids(prompt, "Angus Taylor")
        c["markets"].append({"id": c["same_question"][0], "part": "A", "relation": "bears_on"})
        return c
    pk, _ = _reveal(choice=choice)
    assert {f"{ALB}-ATAY", f"{ALB}-AALB"} <= set(pk["denied"]["tickers"])
    assert f"{ALB}-ATAY" not in {s for x in pk["market"]["items"] for s in x["sources"]}


def test_a_denied_market_in_the_view_raises():
    pk, _ = _reveal()
    pk["denied"]["tickers"].append(pk["market"]["items"][0]["sources"][0])
    with pytest.raises(LeakError):
        R.view_of(pk)


def test_in_a_question_without_parts_a_market_that_asks_the_part_is_the_answer():
    single = {**CHAIN, "structure": "single", "parts": [CHAIN["parts"][1]]}

    def choice(prompt):
        return {"same_question": [], "markets": [{"id": _ids(prompt, "Australian Labor Party")[0], "part": "A", "relation": "asks_part"}], "same_kind": []}
    pk, _ = _reveal(plan=single, choice=choice)
    assert f"{HOUSE}-ALP" in pk["denied"]["tickers"] and not pk["market"]["items"]


# ------------------------------------------------------------------ the order of events
def test_the_choice_is_made_without_prices_or_outcomes_and_hashed_first():
    pk, prompt = _reveal()
    assert not re.search(r"0\.\d\d|\d%|open interest|outcome[\"']|resolved (yes|no)", prompt, re.I)
    ch = pk["choice"]
    assert re.fullmatch(r"[0-9a-f]{64}", ch["sha256"]) and ch["chosen_at"] <= ch["prices_read_at"]
    other, _ = _reveal(choice={"same_question": [], "markets": [], "same_kind": []})
    assert other["choice"]["sha256"] != ch["sha256"]
    moved, _ = _reveal(_au_snapshot(alb=0.6))
    assert moved["choice"]["sha256"] == ch["sha256"]  # it depends on the choice, not on prices


def test_bad_ids_are_dropped_and_a_market_without_the_condition_is_a_weak_start():
    def choice(prompt):
        c = _ids(prompt, "Jim Chalmers")[0]
        return {"same_question": ["c999"], "markets": [{"id": "zz", "part": "A", "relation": "needed"}, {"id": c, "part": "B", "relation": "asks_part"}],
                "same_kind": [{"part": "Q", "kind": "", "same_way": ["ar1"], "reverse": []}]}
    pk, _ = _reveal(choice=choice)
    s = pk["parts"][1]["start"]
    assert s["kind"] == "market" and s["weak"] and "does not assume our condition" in s["note"] and not pk["market"]["items"]
    assert any("zz" in d for d in pk["choice"]["dropped"])


# ------------------------------------------------------------------ starting points
def test_starts_market_then_past_cases_then_category():
    pk, _ = _reveal()
    a, b = (p["start"] for p in pk["parts"])
    assert (a["kind"], a["p"], a["weak"]) == ("market", 0.50, False) and a["lo"] < 0.5 < a["hi"]
    assert (b["kind"], b["n_events"], b["event_votes"]) == ("same_kind", 12, 9.0) and b["p"] == pytest.approx(10 / 14)
    assert b["weak"] and "months" in b["note"]  # 200 days there, two years here
    pk, _ = _reveal(same_kind=False)
    s = pk["parts"][1]["start"]
    assert s["kind"] == "category" and s["weak"] and s["lo"] <= s["p"] <= s["hi"]


@pytest.mark.parametrize("shape", ["chain", "routes"])
def test_breaking_a_question_up_does_not_change_a_broad_rate(shape):
    """Two links that each start at the rate of whole questions would give its square."""
    parts = [CHAIN["parts"][0], {**CHAIN["parts"][1], "given": "Labor wins" if shape == "chain" else "", "category": "elections"}]
    pk, _ = _reveal(plan={**CHAIN, "structure": shape, "parts": parts}, choice={"same_question": [], "markets": [], "same_kind": []}, same_kind=False)
    res = _finish(pk, _judgement())
    rate = pk["base_rate_outputs"][1]["p0_event_weighted"]
    assert res["valid"], res["l1"]["checks"]
    assert res["q"] == pytest.approx(rate) and all(p["start"]["weak"] and p["start"]["shared_by"] == 2 for p in pk["parts"])
    res["record"]["decomposition"]["sub_questions"][0]["start"]["shared_by"] = None
    from implied.method.l1 import check_records
    assert not check_records([res["record"]])["records"][0]["checks"]["parts"]["ok"]


def test_a_wide_or_one_sided_market_is_no_starting_point():
    r = _row("X-1", "X", None, 0.5, spread=0.3)
    assert R._market_start(r, AS_OF) is None and R._market_start({**r, "bid": None, "ask": 0.5}, AS_OF) is None
    assert R._market_start({**r, "bid": 0.44, "ask": 0.56, "price": 0.5}, AS_OF)["weak"]


# ------------------------------------------------------------------ the sums
def _finish(pk, j, urls=()):
    return R.finish_parts(pk, j, runner_id="t", model="stub", model_retrieved=[{"url": u, "retrieved_at": "2026-12-17T18:13:16Z"} for u in urls])


def test_a_chain_is_the_product_and_never_above_a_link():
    pk, _ = _reveal()
    j = _judgement([_item("m1", "B")])
    assert R.validate_parts(j, pk, web=False) == []
    res = _finish(pk, j)
    assert res["valid"], (res["failed"], res["l1"]["checks"], res["harness"])
    ps = [s["p"] for s in res["record"]["decomposition"]["sub_questions"]]
    assert res["q"] == pytest.approx(ps[0] * ps[1]) and res["q"] <= min(ps)
    rec = record_from_dict(res["record"])
    assert isinstance(rec, PartsRecord) and rec.story.because.startswith("Two things")
    assert any(c["tool"] == "market-choice" and c["input"]["sha256"] == pk["choice"]["sha256"] for c in res["record"]["log"]["tool_calls"])


def test_a_needed_market_caps_its_part_and_a_stated_reason_lifts_the_cap():
    def choice(prompt):
        return {"same_question": [], "same_kind": [], "markets": [{"id": _ids(prompt, "Australian Labor Party")[0], "part": "A", "relation": "needed"}]}
    pk, _ = _reveal(choice=choice, plan={**CHAIN, "structure": "single", "parts": [CHAIN["parts"][1]]})
    assert "limits" in R.view_of(pk) and pk["market"]["bounds"][0]["hi"] == pytest.approx(0.52)
    pk["parts"][0]["start"].update(p=pk["base_rate"]["p0_event_weighted"])
    up = [_item("m1", "A", 0.9), _item("n1", "A", 0.9), _item("n2", "A", 0.9)]
    res = _finish(pk, _judgement(up))
    assert res["q"] > 0.52 and "market_bounds" in res["failed"]
    up[0]["why"] = "The rule of that market is narrower, so our answer may be outside the bound."
    assert "market_bounds" not in _finish(pk, _judgement(up))["failed"]


def test_routes_that_add_up_to_more_than_one_are_refused():
    plan = {**CHAIN, "structure": "routes", "parts": [{**CHAIN["parts"][0]}, {**CHAIN["parts"][1], "given": ""}]}
    pk, _ = _reveal(plan=plan, choice={"same_question": [], "markets": [], "same_kind": []}, same_kind=False)
    assert pk["structure"] == "routes"
    res = _finish(pk, _judgement([_item("n1", "A", 2.5), _item("n2", "B", 2.5)]))
    assert not res["valid"] and res["failed"] == ["parts_sum"] and res["record"] is None


# ------------------------------------------------------------------ news
def test_originals_come_first_repeats_go_and_weak_sources_count_half():
    pk, _ = _reveal()
    assert [x["source_url"] for x in pk["news"]["items"]] == ["https://www.abc.net.au/a", "https://www.msn.com/c"]
    res = _finish(pk, _judgement([_item("n1", "B", 0.3), _item("n2", "B", -0.4)]))
    ev = {e["id"]: e for e in res["record"]["evidence"]}
    assert ev["n1"]["log_lr"] == 0.3 and ev["n2"]["log_lr"] == -0.2 and ev["n2"]["log_lr_model"] == -0.4 and "half" in ev["n2"]["note"]
    assert quality.is_aggregator("https://au.finance.yahoo.com/x") and not quality.is_aggregator("https://www.reuters.com/x")


def test_one_fact_counts_once_and_news_in_the_price_does_not_count():
    pk, _ = _reveal()
    pk["news"]["items"][0]["published_at"] = "2026-11-20T00:00:00Z"
    pk["parts"][0]["price_alive_at"] = AS_OF - 86400  # people traded in the House market in the last day
    res = _finish(pk, _judgement([_item("n1", "A", 0.3), _item("n2", "B", -0.4, same_fact_as="n1")]))
    ev = {e["id"]: e for e in res["record"]["evidence"]}
    assert not ev["n1"]["enabled"] and "price" in ev["n1"]["note"] and not ev["n2"]["enabled"] and "same fact" in ev["n2"]["note"]
    assert res["valid"]


def _web(**kw):
    return {"claim": "Albanese will stand again, 71% of members back him", "source_url": "https://www.sbs.com.au/x", "published_at": "2026-12-10", "part": "B",
            "log_lr": 0.3, "name": "He wants to stay", "learned": "He says he will stand again.", "why": "Leaders who want to stay often do.",
            "headline_matches_text": True, "already_in_price": False, "same_fact_as": "", **kw}


@pytest.mark.parametrize("change, urls, on, lr", [({}, ["https://www.sbs.com.au/x"], True, 0.3), ({}, [], None, 0.3),
                                                  ({"published_at": ""}, ["https://www.sbs.com.au/x"], None, 0.3),
                                                  ({"source_url": "https://www.sbs.com.au/news/a-long-story-about-the-leader"},
                                                   ["https://www.sbs.com.au/news/a-long-story-about-the-leader?nk=123"], True, 0.3),
                                                  ({"headline_matches_text": False}, ["https://www.sbs.com.au/x"], True, 0.15),
                                                  ({"own_reporting": False}, ["https://www.sbs.com.au/x"], True, 0.15),
                                                  ({"published_at": "2026-12-19"}, ["https://www.sbs.com.au/x"], None, 0.3)])
def test_web_items_are_checked_by_code(change, urls, on, lr):
    pk, _ = _reveal()
    res = _finish(pk, _judgement(web_items=[_web(**change)]), urls)
    e = next((e for e in res["record"]["evidence"] if e["id"] == "w1"), None)
    if on is None:  # an unknown, undated or too recent page is not in the record at all
        assert e is None and res["valid"] and any(f.startswith("w1 left out") for f in res["flags"])
        return
    assert e["enabled"] is on and e["log_lr"] == pytest.approx(lr) and res["valid"], (res["failed"], e)


PAGE = "https://www.aph.gov.au/pm"
LEADERS = [("Menzies 1949", True), ("Holt 1966", False), ("Gorton 1969", False), ("Whitlam 1972", True), ("Fraser 1975", True), ("Hawke 1983", True), ("Hawke 1990", False),
           ("Keating 1993", True), ("Howard 1996", True), ("Rudd 2007", False), ("Gillard 2010", False)]
TEXT = "Prime ministers of Australia, their terms and how each came to an end. " * 8 + " ".join(c for c, _ in LEADERS)


def _count(**kw):
    return {"part": "B", "rule": "Terms of Australian prime ministers", "sentence": "Of these 11 terms since 1949, 6 ended with the same prime minister leading the party.",
            "cases": [{"case": c, "yes": y, "how_it_ended": ""} for c, y in LEADERS], "k": 1, "n": 2, "source_url": PAGE, "published_at": "", **kw}


def _counted(c, page=lambda u: TEXT, urls=(PAGE,), pk=None):
    pk = pk or _reveal()[0]
    return pk, C.apply(pk, {"counts": [c], "none_found": ""}, [{"url": u} for u in urls], page)


def test_a_checked_count_replaces_a_weak_start_and_code_adds_it_up():
    pk, bad = _counted(_count())
    s = pk["parts"][1]["start"]
    assert not bad and s["kind"] == "history" and (s["k"], s["n"]) == (6, 11) and s["p"] == pytest.approx(7 / 13) and not s["weak"] and len(s["cases"]) == 11
    assert pk["parts"][1]["replaced_start"]["kind"] == "same_kind" and pk["parts"][0]["start"]["kind"] == "market"
    res = _finish(pk, _judgement(web_items=[]))
    assert res["valid"], (res["failed"], res["l1"]["checks"])
    assert C.apply(pk, {"counts": [_count(k=9)]}, [{"url": PAGE}]) == [] and pk["parts"][1]["start"]["k"] == 6  # taken once
    assert "market" == pk["parts"][0]["start"]["kind"] and _counted(_count(part="A"))[1]  # a firm start is not replaced


@pytest.mark.parametrize("change, page, urls, word", [
    ({}, "x" * 500, (PAGE,), "not on the page"), ({}, TEXT, (), "not a page that this run found"), ({"cases": [{"case": "Menzies 1949", "yes": True}]}, TEXT, (PAGE,), "only 1 cases"),
    ({"cases": [], "k": 6, "n": 11}, TEXT, (PAGE,), "does not state 6"), ({"published_at": "2027-05-01"}, TEXT, (PAGE,), "after the snapshot"),
    ({"sentence": "Of these 11 terms since 1949, 7 ended with the same prime minister leading the party."}, TEXT, (PAGE,), "both numbers, 6 and 11"),
    ({"sentence": "Major 2022 Labor election promises tracked by RMIT ABC Fact Check that were not judged broken by the time the 2025 election was called (at least 5 "
      "of 11 were not delivered): 6 of 11."}, TEXT, (PAGE,), "no colon")])
def test_a_count_that_cannot_be_checked_goes_back(change, page, urls, word):
    pk, bad = _counted(_count(**change), lambda u: page, urls)
    assert pk["parts"][1]["start"]["kind"] == "same_kind" and any(word in e for e in bad), bad


def test_a_count_from_several_pages_names_them_all():
    from implied.method.harness import counts as C
    from implied.method.harness.report import _cases
    pk, more = _reveal(same_kind=False)[0], "https://en.wikipedia.org/wiki/Later_terms"
    c = _count()
    half = len(c["cases"]) // 2
    texts = {PAGE: " ".join(x["case"] for x in c["cases"][:half]) + " x" * 300, more: " ".join(x["case"] for x in c["cases"][half:]) + " x" * 300}
    seen = [{"url": u, "via": "WebFetch", "status": "ok"} for u in (PAGE, more, "https://example.org/nothing")]
    page = lambda u: texts.get(u, "nothing here " * 50)  # noqa: E731
    assert C.apply(copy.deepcopy(pk), {"counts": [c], "none_found": ""}, seen[:1], page)  # half of the cases are not on the one page
    assert not C.apply(pk, {"counts": [c], "none_found": ""}, seen, page)
    st = next(p["start"] for p in pk["parts"] if p["id"] == c["part"])
    assert st["pages"] == [more] and "Later terms" in _cases(st) and "Other pages" in _cases(st)


def test_the_text_of_a_rule_is_never_cut_in_the_middle():
    from implied.method.harness.counts import _cut
    assert _cut("One. Two.") == "One. Two." and _cut("A sentence of words. " * 60).endswith("words.") and len(_cut("A sentence of words. " * 60)) <= 700


def test_the_years_of_one_thing_are_not_many_cases():
    """The first Darwin run of 23 Dec counted the eleven years in which one lease was not ended, and called it a firm start."""
    years = [{"case": f"October {y} to October {y + 1}", "yes": False, "how_it_ended": ""} for y in range(2015, 2026)]
    pk, bad = _counted(_count(cases=years, sentence="In the 11 full years from 2015 to 2026, the government ended the lease in none of them."), lambda u: TEXT + " ".join(map(str, range(2015, 2027))))
    assert pk["parts"][1]["start"]["kind"] == "same_kind" and "periods of one thing" in bad[0]
    assert C._name("Hawke 1983") == C._name("Hawke 1984 term") == "hawke"


def test_a_stated_count_and_a_page_that_does_not_open():
    c = _count(cases=[], k=52, n=66, sentence="By the 2025 election, 52 of the 66 promises that were tracked had not been broken.")
    pk, bad = _counted(c, lambda u: "The tracker followed 66 promises and found that 14 were broken. " * 9)
    assert not bad and pk["parts"][1]["start"]["k"] == 52 and not pk["parts"][1]["start"]["weak"]
    pk, bad = _counted(c, lambda u: None)
    assert not bad and pk["parts"][1]["start"]["weak"] and "nobody has checked" in pk["parts"][1]["start"]["note"]


@pytest.mark.parametrize("s, n", [("Of the 29 terms since 1949, 20 ended with the same prime minister still leading the party.", 0),
                                  ("Australian prime ministers who led their party into the next election since 1949, 20 of 29.", 0),
                                  ("Terms of prime ministers in Australia since the war, 20 of 29.", 1), ("20 of 29 stayed.", 1)])
def test_the_sentence_of_a_count(s, n):
    assert len(N.sentence_shape(s)) == n


def test_past_questions_that_ran_much_shorter_are_a_rough_guide_and_widen_the_range():
    pk, _ = _reveal()
    s = pk["parts"][1]["start"]  # 200 days there, two years here
    assert s["weak"] and s["widen"] == R.SPAN_WIDEN and "only about 7 months and this one has 2 years to go, so this is a rough guide" in s["sentence"]
    from implied.method.harness.explain import build_view
    res = _finish(pk, _judgement([_item("m1", "B")]))
    wide = build_view(res["record"], res, res["pack"])["range"]
    for x in (res["record"]["decomposition"]["sub_questions"][1]["start"],):
        x["widen"] = None
    plain = build_view(res["record"], res, res["pack"])["range"]
    assert wide["lo"] < plain["lo"] and wide["hi"] > plain["hi"]


# ------------------------------------------------------------------ which way a price may push
def _labor_as_a_push(relation="bears_on"):
    """The stored run of 23 Dec: Labor's price was a push on a link that started at 34%, not its start."""
    def choice(prompt):
        return {"same_question": [], "same_kind": [], "markets": [{"id": _ids(prompt, "Australian Labor Party")[0], "part": "B", "relation": relation}]}
    pk, _ = _reveal(choice=choice, same_kind=False)
    pk["parts"][1]["start"].update(p=0.338)
    return pk


@pytest.mark.parametrize("relation, lr, suggests, n", [("bears_on", -0.7, None, 1), ("bears_on", -0.7, 0.495, 1), ("bears_on", -0.1, 0.495, 1), ("bears_on", 0.6, 0.495, 0),
                                                       ("bears_on", 1.2, 0.495, 1), ("needed", -0.3, None, 1), ("needed", -0.3, 0.2, 1), ("bears_on", -0.3, None, 0),
                                                       ("bears_on", 0.0, None, 0)])
def test_a_price_pushes_only_towards_what_it_suggests(relation, lr, suggests, n):
    pk = _labor_as_a_push(relation)
    stored = _item("m1", "B", lr, suggests=suggests, name="Market sees Labor win as coin-flip", learned="A prediction market puts Labor's chance of winning the next election at 50%.",
                   why="That is far weaker than the historical record for sitting prime ministers" + (", so it pulls the forecast down substantially." if lr <= 0 else "."))
    errs = R.validate_parts(_judgement([stored]), pk, web=False)
    assert len(errs) == n, errs


def test_beside_a_market_start_another_price_needs_a_number():
    pk, _ = _reveal()
    x = {**pk["market"]["items"][0], "id": "m9", "part": "A"}  # Chalmers, on the part that starts from Labor's price
    pk["market"]["items"].append(x)
    assert any("already knows about the rivals" in e for e in R.validate_parts(_judgement([_item("m9", "A", 0.15)]), pk, web=False))
    assert R.validate_parts(_judgement([_item("m9", "A", 0.15, suggests=0.6)]), pk, web=False) == []


def test_a_thin_price_does_not_overrule_the_deep_market_a_part_starts_from():
    """A rival's market with 169 contracts once moved a start with 5,509 contracts by 11 points."""
    pk, _ = _reveal()
    rival = next(x for x in pk["market"]["items"] if x["part"] == "B")
    start = {"id": "A", "start": {"p": 0.495}, "price_weight": R._depth_weight({"spread": 0.01, "open_interest": 5509, "volume_24h": 0})}
    thin = {**rival, "detail": {**rival["detail"], "spread": 0.02, "open_interest": 169, "volume_24h": 0, "price": 0.25}, "asked": False}
    deep = {**thin, "detail": {**thin["detail"], "spread": 0.01, "open_interest": 900000}}
    it = _item("m1", "A", 0.45, suggests=0.62)
    assert 0.35 < R._share(it, thin, start) < 0.45 and 0.55 < R._share(it, deep, start) < 0.6
    assert R._share({**it, "log_lr": 0.05}, thin, start) == 1.0  # a small push is left alone
    assert R._share(it, thin, {**start, "price_weight": None}) == 1.0  # a start that is a count of cases is not a price
    a = next(p for p in pk["parts"] if p["id"] == "A")
    assert a["start"]["kind"] == "market" and a["price_weight"] > 0 and next(p for p in pk["parts"] if p["id"] == "B")["price_weight"] is None
    pk["market"]["items"].append({**thin, "id": "m99", "part": "A", "sources": ["KXOTHER-1"]})
    res = _finish(pk, _judgement([_item("m99", "A", a_lr := 0.4, suggests=0.7)]))
    e = next(e for e in res["record"]["evidence"] if e["id"] == "m99")
    assert res["valid"] and 0 < e["log_lr"] < a_lr and e["log_lr_model"] == a_lr and "share the say" in e["note"]


def test_headlines_that_name_nobody_from_the_question_are_dropped():
    q = {"text": "Will the Australian Government formally move to end Landbridge's lease of Darwin Port by 31 December 2027?"}
    plan = {"parts": [{"entities": ["Anthony Albanese", "Landbridge Group", "Australian Government", "Toll Group"]}], "news_searches": ["Darwin Port Landbridge lease December 2026"]}
    heads = ["Port City Java cites expiring lease, changing customer habits in downtown Wilmington closure", "Govt at impasse on key legislations, new provinces",
             "Albanese traps more home buyers", "Landbridge sues over lease of Darwin Port"]
    assert [x["claim"] for x in R._about([{"claim": h} for h in heads], q, plan)] == [heads[3], heads[2]]


@pytest.mark.parametrize("event,why,n", [("Reuters reports that Li will stay on or will retire", "It would tell us more.", 1), ("A court rules on whether the lease is valid", "It decides the case.", 1),
                                         ("A report that he stays", "That would help, while a report that he goes would push the forecast down instead.", 1),
                                         ("The government introduces a bill or issues a notice", "This would itself be a formal move.", 0)])
def test_an_event_that_would_change_the_forecast_has_one_direction(event, why, n):
    pk, _ = _reveal()
    j = _judgement(would_change=[{**CHANGES[0], "event": event, "why": why}, CHANGES[1]])
    assert len(R.validate_parts(copy.deepcopy(j), pk, False)) == n and not R.validate_parts(copy.deepcopy(j), pk, False, strict=False)


def test_prices_that_say_the_same_share_their_push():
    pk, _ = _reveal()
    x = pk["market"]["items"][0]
    pk["market"]["items"].append({**x, "id": "m9"})
    pk["parts"][1]["start"].update(p=0.3)
    two = [_item("m1", "B", 0.8, suggests=0.5), _item("m9", "B", 0.8, suggests=0.5)]
    assert any("share the push" in e for e in R.validate_parts(_judgement(two), pk, web=False))
    two[1]["same_fact_as"] = "m1"
    assert R.validate_parts(_judgement(two), pk, web=False) == []


def test_the_nearest_market_of_a_part_is_its_start_whatever_the_list_says():
    def choice(prompt):
        i = _ids(prompt, "Australian Labor Party")[0]
        return {"same_question": [], "same_kind": [], "closest": [{"part": "B", "id": i, "how": "nearly"}], "markets": [{"id": i, "part": "B", "relation": "bears_on"}]}
    pk, prompt = _reveal(choice=choice)
    assert pk["parts"][1]["start"]["kind"] == "market" and not pk["market"]["items"] and any("not a push" in d for d in pk["choice"]["dropped"])
    assert '"closest"' in prompt


# ------------------------------------------------------------------ when a price was alive
def test_a_price_holds_news_only_up_to_the_last_sign_of_trading(tmp_path):
    snap = _au_snapshot()
    t = f"{HOUSE}-ALP"
    assert snap.alive_at(t)[1] == "traded" if float(snap.by_ticker[t].get("volume_24h") or 0) else snap.alive_at(t) is None
    import gzip
    for name, at, bid in (("20261215T000000Z", 100, 0.4), ("20261216T000000Z", 200, 0.48), ("20261217T000000Z", 300, 0.48)):
        d = tmp_path / "snapshots" / name
        d.mkdir(parents=True)
        (d / "rows.json.gz").write_bytes(gzip.compress(json.dumps([{**snap.by_ticker[t], "bid": bid, "ask": 0.52, "volume": 5, "volume_24h": 0, "updated_time": 1}]).encode()))
        (d / "events.json.gz").write_bytes(gzip.compress(b"{}"))
        (d / "snapshot.json").write_text(json.dumps({"as_of": at, "snapshot_id": name}), encoding="utf-8")
    from implied.method.harness.snapshot import load
    assert load(tmp_path / "snapshots" / "20261217T000000Z").alive_at(t) == (100, "quoted") and load(tmp_path / "snapshots" / "20261215T000000Z").alive_at(t) is None


@pytest.mark.parametrize("s, n", [("The betting price we start from last moved before this poll, and falling support makes holding government harder.", 1),
                                  ("The market has not yet reacted to this report.", 1), ("The market traded before the news came out.", 1), ("These odds predate the ruling.", 1),
                                  ("Labor's vote has moved since May.", 0), ("If traders expected Labor to change leader, this price would be higher.", 0),
                                  ("A thinly traded market puts his chance of becoming prime minister after the election low.", 0), ("The poll slump is probably in the price already.", 0)])
def test_the_model_does_not_say_when_a_price_moved(s, n):
    assert len(N.timing_errors("x", s)) == n


@pytest.mark.parametrize("s,n", [("I found no report of a countermeasure since", 1), ("The date has not turned up in what I've read", 1), ("We found no report since", 0),
                                 ('He said "I will lead Labor" on Sunday', 0), ("World War I. ended long ago", 0)])
def test_the_page_never_says_i(s, n):
    from implied.method.harness.sentences import voice_errors
    assert len(voice_errors("unknowns", s)) == n


def test_a_market_without_money_does_not_count():
    pk, _ = _reveal()
    pk["market"]["items"][0]["detail"]["money"] = False
    e = _finish(pk, _judgement([_item("m1", "B")]))["record"]["evidence"][0]
    assert not e["enabled"] and "nobody has money" in e["note"]


# ------------------------------------------------------------------ the sentences
def test_a_sentence_with_a_contradicting_probability_is_refused():
    pk, _ = _reveal()
    bad = _judgement([_item("m1", "B", why="So he has about an 85% chance to stay.")])
    errs = R.validate_parts(bad, pk, web=False)
    assert any("85%" in e for e in errs)
    claim = next(x for x in pk["market"]["items"] if x["id"] == "m1")["claim"]
    assert "5%" in claim and R.validate_parts(_judgement([_item("m1", "B", learned="The market gives Chalmers 5%.")]), pk, web=False) == []
    assert R.validate_parts(_judgement(because="We think it is 60% likely."), pk, web=False)
    assert R.validate_parts(_judgement(unknowns=["Whether the 90% chance holds."]), pk, web=False)
    ok = _judgement(web_items=[_web(learned="Of the members, 71% back him.")])
    assert R.validate_parts(ok, pk, web=True) == []


@pytest.mark.parametrize("text, n", [("There is a 40% chance.", 1), ("He won in 2022 and 2025.", 0), ("The odds are one in three.", 1), ("It takes 2 parts.", 0)])
def test_chances_in(text, n):
    assert len(N.chances_in(text)) == n


# ------------------------------------------------------------------ whole runs with a stub
class Stub:
    model = "stub:1"
    count = {"counts": [], "none_found": "nothing fits"}
    because = None

    def __init__(self, judgements, plan=CHAIN):
        self.judgements, self.plan, self.prompts, self.steps = list(judgements), plan, [], []

    def reply(self, prompt):
        self.prompts.append(prompt)
        if len(self.prompts) == 1:
            return self.plan
        if len(self.prompts) == 2:
            return choose_reply(prompt)
        if "how often did something like this happen before" in prompt:
            return self.count
        if prompt.startswith("A forecast is finished"):
            return self.because or {"answer_leans": re.search(r"has to explain why (Yes|No)", prompt)[1], "because": "Two things have to happen, and neither is certain."}
        return self.judgements.pop(0)

    def ask_json(self, prompt, schema, think=False, num_predict=None):
        return {"reply": json.dumps(self.reply(prompt)), "stats": []}

    def run(self, prompt, out_dir, *, news, mode, as_of, event=None, schema=None, **kw):
        self.steps.append(news)
        got = [{"url": u, "retrieved_at": "2026-12-17T18:13:16Z", "how": "search"} for u in ("https://www.sbs.com.au/x", PAGE)] if news != "none" else []
        return {"status": "ok", "reply": json.dumps(self.reply(prompt)), "model": "claude-sonnet", "tool_log": [], "retrieval_log": got,
                "transcript": None, "wall_s": 0.0}


def _run(tmp_path, stub, model, **kw):
    n = []
    res = run4.run_parts(_au_snapshot(), tmp_path / "o", question_spec=SPEC, backend=stub, model=model, same_kind=SameKind(_past()), search=news_search,
                         counter=n.append, **kw)
    return res, n


def test_headless_local_model_takes_three_calls_and_one_for_the_main_reason(tmp_path):
    st = Stub([_judgement([_item("m1", "B")])])
    res, n = _run(tmp_path, st, "ollama:stub")
    assert res["valid"], res["failed"]
    assert n == ["plan", "choose", "judge", "because"] and not res["meta"]["repaired"]
    assert "Search the web" not in st.prompts[2] and "27%" not in " ".join(st.prompts)
    from implied.method.harness import scoreboard
    assert scoreboard.append(tmp_path / "o", path=tmp_path / "log.jsonl")["market_price"] is None  # another last date: shown, but no benchmark
    html = (tmp_path / "o" / "report.html").read_text(encoding="utf-8")
    assert "Its last possible date is 23 September 2029, ours is 31 December 2028." in html
    assert "Albanese still leads Labor" in html and "27%" in html  # the hidden price, at the very end


def test_headless_claude_searches_in_the_judge_step_only_and_repairs_once(tmp_path):
    bad = _judgement([_item("m1", "B", why="That is a 95% chance.")], web_items=[_web()])
    good = _judgement([_item("m1", "B")], web_items=[_web()])
    st = Stub([bad, good])
    res, n = _run(tmp_path, st, "claude")
    assert res["valid"], res["failed"]
    assert st.steps == ["none", "none", "web+pages", "web+pages", "none"] and n == ["plan", "choose", "count", "judge", "repair"] and "95%" in st.prompts[4]
    st = Stub([bad, bad])
    res, n = _run(tmp_path / "2", st, "claude")
    assert not res["valid"] and "judgement_schema" in res["failed"] and len(n) == 5  # still refused, and no third try


def test_the_count_comes_before_the_judge_and_is_corrected_once(tmp_path):
    st = Stub([_judgement([_item("m1", "B")], web_items=[])])
    st.count = {"counts": [_count(sentence="Terms: 6 of 11")], "none_found": ""}
    res, n = _run(tmp_path, st, "claude", open_page=lambda u: TEXT)
    assert n == ["plan", "choose", "count", "count-repair", "judge"] and res["valid"] and "price" in st.prompts[2] and "50%" not in st.prompts[2]
    assert res["meta"]["count_problems_final"] and "same_kind" == json.loads((tmp_path / "o" / "record.json").read_text(encoding="utf-8"))["decomposition"]["sub_questions"][1]["start"]["kind"]
    st = Stub([_judgement([_item("m1", "B")], web_items=[])])
    st.count = {"counts": [_count()], "none_found": ""}
    res, n = _run(tmp_path / "2", st, "claude", open_page=lambda u: TEXT)
    assert n == ["plan", "choose", "count", "judge"] and res["valid"] and "6 ended with the same prime minister" in st.prompts[3]
    page = (tmp_path / "2" / "o" / "report.html").read_text(encoding="utf-8")
    assert "The 11 cases we counted" in page and "Gorton 1969" in page


def test_a_run_that_the_limit_stopped_keeps_its_finished_steps(tmp_path):
    class Limited(Stub):
        stop = "count"

        def run(self, prompt, out_dir, **kw):
            if out_dir.name == self.stop:
                return {"status": "limit", "reply": "limit"}
            (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            return super().run(prompt, out_dir, **kw)
    st = Limited([_judgement([_item("m1", "B")], web_items=[])])
    res, n = _run(tmp_path, st, "claude")
    assert res["failed"] == ["model_limit"] and n == ["plan", "choose", "count"]
    st.stop = None
    res, n = _run(tmp_path, st, "claude")
    assert res["valid"] and n == ["count", "judge"] and [bool(c.get("reused")) for c in res["meta"]["calls"]] == [True, True, False, False]
    st = Limited([_judgement([_item("m1", "B")], web_items=[])])  # a run that ended is never half reused
    st.stop = None
    res, n = _run(tmp_path, st, "claude")
    assert n == ["plan", "choose", "count", "judge"]


def test_strong_evidence_that_code_would_drop_goes_back_once(tmp_path):
    """The naming of the first submarine was cited from a page of the snapshot's own day, so it was dropped, and "because" still rested on it."""
    late, fine = _web(published_at="2026-12-17", log_lr=0.6), _web(published_at="2026-12-16", log_lr=0.6)
    a, b = _judgement([_item("m1", "B")], web_items=[late]), _judgement([_item("m1", "B")], web_items=[fine])
    st = Stub([a, b])
    res, n = _run(tmp_path, st, "claude")
    assert n[-2:] == ["judge", "repair"] and "is left out does not count" in st.prompts[-1]
    assert any(e["id"] == "w1" and e["log_lr"] == 0.6 for e in json.loads((tmp_path / "o" / "record.json").read_text(encoding="utf-8"))["evidence"])
    st = Stub([_judgement([_item("m1", "B")], web_items=[{**late, "log_lr": 0.1}])])  # a small item is not worth a call
    assert _run(tmp_path, st, "claude")[1][-1] == "judge"


def test_three_votes_the_middle_one_is_shown_and_the_page_says_so(tmp_path):
    js = [_judgement([_item("m1", "B", lr)], web_items=[], because=b) for lr, b in ((-0.4, "It is low."), (-0.1, "It is high."), (-0.2, "It is in the middle."))]
    res, n = _run(tmp_path, Stub(js), "claude", votes=3)
    qs = [v["q"] for v in res["meta"]["votes"]]
    assert n == ["plan", "choose", "count", "count2", "judge", "judge2", "judge3"] and res["valid"] and qs[0] < res["q"] < qs[1] and res["q"] == qs[2]
    rec = json.loads((tmp_path / "o" / "record.json").read_text(encoding="utf-8"))
    assert rec["story"]["because"] == "It is in the middle." and rec["q"] == res["q"]
    page = (tmp_path / "o" / "report.html").read_text(encoding="utf-8")
    assert "weigh the evidence three times, each time from the same starting points" in page and "We show the middle one" in page


def test_the_words_that_first_readers_stumbled_over():
    from implied.method.harness import report as P
    n = lambda *x: [{"n": i} for i in x]  # noqa: E731
    t = "We counted past cases twice, each time with a rule of its own. A. B. Together that is 5 of 32 different cases. With only 32 cases we start a little closer to the middle, at 18%."
    got = P._start_words({"sentence": t, "counts": n(25, 32)})
    assert "25 of the cases are in both counts. Counting every case once, that gives 5 of 32." in got and "closer to 50%, at 18%" in got
    assert "No case is in both counts. Together, that gives 9 of 10." in P._start_words({"sentence": "Together that is 9 of 10 different cases.", "counts": n(5, 5)})
    a, b = "Counts half: this page retells another outlet's report.", "Counts half: the headline does not match the text."
    assert P._weight_note(a) == "We give this only half of its weight, because this page repeats what others reported first."
    assert P._weight_note(f"{a} {b}") == "We give this only a quarter of its weight, because this page repeats what others reported first and because the headline does not match the text."
    assert P._weight_note("Not counted again.") == "Not counted again."
    x = lambda name, why, auto=False: {"name": name, "why": why, "source_url": None, "auto": auto}  # noqa: E731
    page = P._left_out({"not_used": [x("Libya", "It has nothing to do with Darwin Port.", True), x("A real one", "It repeats a fact."), x("Another outcome of a market already used", "")]})
    assert "Libya" not in page and "One headline from our automatic news search" in page and "A real one" in page and "One other price from a market" in page and "(3)" in page


def test_answers_that_lie_far_apart_are_called_unstable():
    from implied.method.harness.report import _votes
    assert _votes({"range": {}}) == "" and "not stable" in _votes({"range": {"votes": [0.48, 0.09, 0.2]}}) and "<b>9%, 20%, 48%</b>" in _votes({"range": {"votes": [0.48, 0.09, 0.2]}})
    assert "not stable" not in _votes({"range": {"votes": [0.2, 0.1, 0.24]}}) and "each time" in _votes({"range": {"votes": [0.2, 0.2, 0.2]}})


def test_an_invalid_vote_does_not_count_and_a_stop_keeps_the_votes_that_are_in(tmp_path):
    class Stops(Stub):
        def run(self, prompt, out_dir, **kw):
            return {"status": "limit", "reply": "limit"} if out_dir.name == "judge3" else super().run(prompt, out_dir, **kw)
    bad = _judgement([_item("m1", "B")], web_items=[], because="")
    res, n = _run(tmp_path, Stops([bad, bad, _judgement([_item("m1", "B")], web_items=[])]), "claude", votes=3)
    assert res["valid"] and [v["valid"] for v in res["meta"]["votes"]] == [False, True] and res["meta"]["votes_stopped"] == "limit"
    assert "weigh the evidence three times. Two of the three answers were missing or failed our checks and do not count. So this forecast rests on a single answer." in (tmp_path / "o" / "report.html").read_text(encoding="utf-8")


def _hist(cases, **kw):
    k, n = sum(y for _, y in cases), len(cases)
    return {"kind": "history", "p": (kw.get("k", k) + 1) / (kw.get("n", n) + 2), "lo": 0.01, "hi": 0.5, "weak": False, "said": f"{k} of {n} ended so.", "sentence": "", "source_label": "W", "source_url": "https://w.org/a",
            "published_at": None, "n": n, "k": k, "note": None, "rule": "A rule.", "pages": None, "cases": [{"case": c, "yes": y, "how": ""} for c, y in cases], **kw}


def test_two_counts_are_pooled_and_one_case_counts_once():
    """0 of 21 in one run and 3 of 28 in the next gave Li Qiang 9% and 48%: the start may not hang on which class came up."""
    from implied.method.harness import counts as C
    from implied.method.schema import PartStart
    assert C.same_case("Menzies 1949", "Robert Menzies 1949") and not C.same_case("Li Peng 1997", "Li Peng 2002") and not C.same_case("Li Peng 2002", "Li Ruihuan 2002")
    late = [(f"{n} 2002", False) for n in ("Li Peng", "Zhu Rongji", "Li Ruihuan", "Wei Jianxing", "Li Lanqing")] + [(f"{n} 2012", False) for n in ("Wen Jiabao", "Jia Qinglin", "He Guoqiang")]
    early = [("Li Peng 1997", True), ("Zhu Rongji 1997", True), ("Qiao Shi 1997", False)]
    a, b = _hist(late), _hist([*early, *late], source_url="https://w.org/b")
    for x, y in ((a, b), (b, a)):  # the order does not matter
        s = C.pool(x, y)
        assert (s["k"], s["n"]) == (2, 11) and s["p"] == pytest.approx(3 / 13) and len(s["counts"]) == 2 and "2 of 11 different cases" in s["sentence"]
        PartStart.model_validate({k: v for k, v in s.items() if k != "said"})
    s = C.pool(a, _hist([("Li Peng 2002", True), *late[1:]]))
    assert s["n"] == 7 and "leaving out 1 on which" in s["sentence"] and s["weak"]
    s = C.pool(a, {**_hist(late), "k": 30, "n": 60, "p": 31 / 62, "cases": None})  # two numbers of a page: nobody can see which cases are shared
    assert 0.1 < s["p"] < 0.5 and s["n"] is None and "halfway" in s["sentence"]
    assert "found the same" in C.pool(a, copy.deepcopy(a))["sentence"]


def test_a_run_that_was_killed_goes_on_with_its_finished_steps(tmp_path):
    class Writes(Stub):  # as the real runner does
        def run(self, prompt, out_dir, **kw):
            (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            return super().run(prompt, out_dir, **kw)
    js = lambda: [_judgement([_item("m1", "B")], web_items=[]) for _ in range(3)]  # noqa: E731
    _, n = _run(tmp_path, Writes(js()), "claude", votes=3)
    assert len(n) == 7
    (tmp_path / "o" / "result.json").rename(tmp_path / "gone.json")  # as if the machine had stopped just before the end
    (tmp_path / "o" / "steps" / "judge3" / "reply.json").rename(tmp_path / "gone2.json")
    st = Writes(js()[:1])
    st.prompts = ["x"] * 9
    res, n = _run(tmp_path, st, "claude", votes=3)
    assert n == ["judge3"] and res["valid"] and len(res["meta"]["votes"]) == 3


def test_a_count_that_only_one_of_two_searches_found_goes_halfway():
    """Darwin Port: "46 of 66 promises were kept" in one search, nothing that fits in the other. The start may not jump from 15% to 69% on that."""
    from implied.method.harness import counts as C
    from implied.method.schema import PartStart
    (pk, _), st = _reveal(), _hist([(f"Promise {i}", i < 46) for i in range(66)])
    broad = dict(pk["parts"][1]["start"])
    C.settle(pk, [{"B": copy.deepcopy(st)}, {}])
    s = pk["parts"][1]["start"]
    PartStart.model_validate(s)
    assert min(broad["p"], st["p"]) < s["p"] < max(broad["p"], st["p"]) and s["weak"] and "The other found none" in s["sentence"] and len(s["counts"]) == 1
    (pk, _) = _reveal()
    C.settle(pk, [{"B": copy.deepcopy(st)}])  # one search only (one vote): the count stands as before
    assert pk["parts"][1]["start"]["p"] == st["p"]


def test_a_rerun_takes_over_the_steps_of_an_earlier_run_that_asked_the_same(tmp_path):
    class Writes(Stub):
        def run(self, prompt, out_dir, **kw):
            (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            return super().run(prompt, out_dir, **kw)
    _run(tmp_path, Writes([_judgement([_item("m1", "B")], web_items=[])]), "claude")
    (tmp_path / "o").rename(tmp_path / "old")
    (tmp_path / "old" / "steps" / "judge" / "prompt.txt").write_text("an older prompt", encoding="utf-8")
    st = Writes([_judgement([_item("m1", "B")], web_items=[])])
    st.prompts = ["plan", "choose"]  # the stub answers by the order of the calls
    res, n = _run(tmp_path, st, "claude", reuse=tmp_path / "old")
    assert res["valid"] and n == ["judge"] and res["meta"]["reused_from"].endswith("old")
    assert (tmp_path / "o" / "steps" / "plan" / "prompt.txt").exists()  # the new folder is complete by itself


def test_free_text_is_written_down_in_the_same_first_call(tmp_path):
    q = {k: v for k, v in SPEC.items() if k != "search_terms"}
    st = Stub([_judgement([_item("m1", "B")])], plan={"question": q, **CHAIN})
    res = run4.run_parts(_au_snapshot(), tmp_path / "o", text="Will Albanese stay?", backend=st, model="ollama:stub", same_kind=SameKind(_past()),
                         search=news_search)
    pk = json.loads((tmp_path / "o" / "pack.json").read_text(encoding="utf-8"))
    assert res["valid"] and len(st.prompts) == 4 and pk["question"]["text"] == SPEC["text"] and pk["_target"]["ticker"] == f"{ALB}-AALB"


def test_an_unreadable_plan_becomes_one_part(tmp_path):
    st = Stub([_judgement()], plan={"structure": "chain", "parts": []})
    res, n = _run(tmp_path, st, "ollama:stub")
    rec = json.loads((tmp_path / "o" / "record.json").read_text(encoding="utf-8"))
    assert res["valid"] and len(n) == 4 and [s["id"] for s in rec["decomposition"]["sub_questions"]] == ["A"]


def test_a_ticker_hides_its_price_and_keeps_the_ladders_bounds(tmp_path):
    single = {**CHAIN, "structure": "single", "parts": [_part("CPI above three", "x" * 20)]}
    st = Stub([{**_judgement(), "items": [{**_item("m1", "A"), "accept_default": True}]}], plan=single)
    res = run4.run_parts(_ladder_snapshot(), tmp_path / "o", ticker="KXTESTCPI-27JAN-T3.0", backend=st, model="ollama:stub", same_kind=None,
                         search=lambda *a, **k: [])
    pk = json.loads((tmp_path / "o" / "pack.json").read_text(encoding="utf-8"))
    assert res["valid"], (res["failed"], res["harness"])
    assert pk["market"]["items"][0]["kind"] == "market_implied" and pk["_target"]["price"] == 0.45 and "45%" not in st.prompts[2]
    lo, hi = pk["market"]["items"][0]["bound"]
    assert lo <= res["q"] <= hi


# ------------------------------------------------------------------ the stages of a session
def test_the_session_stages_end_to_end(tmp_path, monkeypatch, capsys):
    snap = _au_snapshot()
    snap.path = "fixture"
    monkeypatch.setattr(K, "DEFAULT_ROOT", tmp_path / "skill")
    monkeypatch.setattr(cli, "get_snapshot", lambda a: snap)
    monkeypatch.setattr(run4.S, "load", lambda p: snap)
    monkeypatch.setattr(run4, "_same_kind", lambda: SameKind(_past()))
    real = R.news_for
    monkeypatch.setattr(R, "news_for", lambda *a, **k: real(*a, **{**k, "search": news_search}))
    out = tmp_path / "o"

    def stage(name, *more):
        rc = cli.main_forecast(["--stage", name, "--out", str(out), *more])
        return rc, json.loads(capsys.readouterr().out)
    rc, m = stage("plan", "Will Albanese still be prime minister after the election?")
    assert rc == 0 and "First write it down precisely" in (out / "plan_prompt.txt").read_text(encoding="utf-8")
    assert stage("choose")[0] == 1  # nothing written yet
    (out / "plan.json").write_text(json.dumps({"question": {k: v for k, v in SPEC.items() if k != "search_terms"}, **CHAIN}), encoding="utf-8")
    rc, m = stage("choose")
    assert rc == 0 and m["markets_hidden_because_they_ask_the_question"] >= 1 and "0.27" not in json.dumps(m)
    choice = choose_reply((out / "choose_prompt.txt").read_text(encoding="utf-8"))
    (out / "choice.json").write_text(json.dumps(choice), encoding="utf-8")
    rc, m = stage("prepare")
    assert rc == 0 and m["write"].endswith("count.json") and not (out / "prompt.txt").exists()
    monkeypatch.setattr(C, "open_page", lambda u: TEXT)
    (out / "count.json").write_text(json.dumps({"counts": [_count(sentence="Terms: 6 of 11")]}), encoding="utf-8")
    assert stage("prepare")[0] == 1
    (out / "count.json").write_text(json.dumps({"counts": [_count()], "none_found": ""}), encoding="utf-8")
    rc, m = stage("prepare")
    assert rc == 0 and (out / "choice_commit.json").is_file() and stage("prepare")[0] == 0
    (out / "choice.json").write_text(json.dumps({**choice, "markets": []}), encoding="utf-8")
    assert stage("prepare")[0] == 2 and stage("choose")[0] == 2  # the prices were read: too late to choose again
    (out / "judgement.json").write_text(json.dumps(_judgement([_item("m1", "B", why="A 95% chance.")], web_items=[])), encoding="utf-8")
    rc, m = stage("finish")
    assert rc == 1 and "95%" in json.dumps(m) and "0.27" not in json.dumps(m)
    (out / "judgement.json").write_text(json.dumps(_judgement([_item("m1", "B")], web_items=[_web()])), encoding="utf-8")
    rc, m = stage("finish")
    assert rc == 0 and m["valid"] and m["market_price_shown_last"] == 0.27 and set(m["parts"]) == {"Labor wins the election", "Albanese still leads Labor"}
    assert stage("finish")[1]["q"] == m["q"]
    (out / "judgement.json").write_text(json.dumps(_judgement([_item("m1", "B", 0.4)], web_items=[])), encoding="utf-8")
    assert stage("finish")[0] == 2


# ------------------------------------------------------------------ nothing changes for v0.3
def test_the_old_harness_stays_the_default_of_benchmarks(tmp_path, monkeypatch):
    import inspect
    assert inspect.signature(cli.run_forecast).parameters["harness"].default == "v0.3"
    assert set(bench.V4_ARMS) == {a for a in bench.ARMS if a.startswith("V4")}
    from implied.method.harness import HARNESS_VERSION, judge
    assert HARNESS_VERSION == "harness-v0.3" and judge.PROMPT_VERSION == "judge-v3"
    assert ForecastRecord.model_fields.keys() < PartsRecord.model_fields.keys()
    with pytest.raises(ValueError):
        cli.run_forecast(None, tmp_path, harness="v9")
    assert assemble.finish is not R.finish_parts
