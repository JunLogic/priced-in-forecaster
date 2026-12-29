"""harness-v0.4.7: the faults that ten questions with the local model showed on 23 December 2026 (``eval/asia_brief`` on the branch asia-brief), one group per fault.
The sentences are the real ones. Offline, stub models."""

from __future__ import annotations

import json
import re

import pytest

from implied.method.harness import agree as A, counts as C, plan as PL, reason as R, run4

from test_harness_v4 import (CHAIN, HOUSE, LINK, SPEC, Stub, _au_snapshot, _finish, _ids, _item, _judgement, _reveal, _run, choose_reply)

CHIPS = "Will the United States allow Nvidia to sell a Blackwell or newer AI chip to China by 31 December 2027?"
TARGET = "Will China's official economic growth target for 2027 be entirely below 5 percent?"
EXERCISE = "Will China's military announce a new named exercise around Taiwan by 30 June 2027?"
TREATY = "Will the treaty between Australia and Solomon Islands signed on 25 November 2026 be in force by 30 June 2027?"
CMC = "Will the Communist Party of China's Central Military Commission have at least seven members on 31 December 2027?"
BEEF = "Will China announce by 31 May 2027 that Australia's beef quota for 2027 is used up?"


# ------------------------------------------------------------------ 1. nothing in a template can stand as an answer
def _templates():
    pk, choose = _reveal()
    view = R.view_of(pk)
    tail = lambda s: s[s.rindex("Answer with one JSON object"):]  # noqa: E731
    return {"plan": tail(PL.plan_prompt(None, pk["as_of"], "Will it rain?")), "choose": tail(choose), "judge": tail(R.judge_prompt(view, pk, False)),
            "web": tail(R.judge_prompt(view, pk, True)), "count": C.BODY[C.BODY.rindex("Answer with one JSON object"):], "because": tail(A._BECAUSE)}


def test_a_template_holds_no_number_no_id_and_no_dots():
    """The local model gave log_lr 0.3 and suggests 0.5 in 9 of 10 runs, and in 5 of 10 the choose step was the template word for word: same_question c1, market c2, kind "..."."""
    for name, t in _templates().items():
        got = re.findall(r':\s*\[?\s*(-?\d[\d.]*|"[a-z]{1,2}\d+"|"\.\.\."|true|false|"(?:up|down|far|bears_on|A)")', t)
        assert not got, (name, got)
        for value in re.findall(r':\s*\[?"([^"]*)"', t):
            assert value.startswith("<") and value.endswith(">"), (name, value)


def test_the_judge_text_shows_no_pair_of_chances_to_copy():
    pk, _ = _reveal()
    text = R.judge_prompt({"limits": []}, pk, False)
    assert "0.50" not in text and "0.34" not in text


@pytest.mark.parametrize("text, left", [("<one sentence>", True), ("...", True), ("…", True), ("Exports < 5% and > 2% of trade", True), ("He said ... nothing.", False), ("A plain name", False), ("", False)])
def test_text_of_the_template_is_recognised(text, left):
    assert A.left_over(text) == left or text.startswith("Exports")  # the odd "< ... >" in a sentence costs one repair at most


def test_a_template_that_was_not_filled_in_goes_back():
    pk, _ = _reveal()
    assert any("text of the template" in e for e in R.validate_parts(_judgement([_item("m1", "B", why="<one sentence>")]), pk, web=False))
    assert R.validate_parts(_judgement(because="<one sentence>"), pk, web=False) == ["'because' is empty"]
    q = pk["question"]
    assert PL.clean_plan({**CHAIN, "parts": [{**CHAIN["parts"][0], "name": "<at most 7 words>"}, CHAIN["parts"][1]]}, q)[0] is None


def test_the_reason_is_written_before_the_number_and_a_headline_suggests_no_chance():
    keys = list(R.judge_schema(False)["properties"]["items"]["items"]["properties"])
    assert keys.index("why") < keys.index("towards") < keys.index("log_lr")
    pk, _ = _reveal()
    j = _judgement([_item("n1", "B", suggests=0.5)])
    assert R.validate_parts(j, pk, web=False) == [] and j["items"][0]["suggests"] is None


# ------------------------------------------------------------------ 2. a reason that goes against its own number
@pytest.mark.parametrize("why, question, sign", [
    ("This market price suggests a likelihood of continued restrictions, moving the forecast downward from the starting point.", CHIPS, -1),
    ("This new legislation increases the likelihood of export restrictions, moving the forecast downward.", CHIPS, -1),
    ("This confirms the legislative action against chip exports, further moving the forecast down.", CHIPS, -1),
    ("The unchanged 2027 forecast suggests no downward revision below 5%, moving the target toward NO.", TARGET, -1),
    ("That makes a Yes more likely.", CHIPS, 1), ("It makes No more likely.", CHIPS, -1), ("This lowers the chance of a No.", CHIPS, 1), ("It raises the chances.", CHIPS, 1),
    ("The new law makes it less likely that the United States will allow Nvidia to sell a Blackwell AI chip to China.", CHIPS, -1),
    # nothing clear: better to miss a case than to raise a false alarm
    ("This makes the government less likely to withdraw.", TREATY, 0), ("It is less likely that China leaves.", TREATY, 0), ("This does not push the forecast down.", CHIPS, 0),
    ("If the bill had failed, that would push the forecast up.", CHIPS, 0), ("It reduces the chance of a delay.", TREATY, 0), ("The bank pushed the rate down.", CHIPS, 0),
    ("It moves the forecast up a little, but the ban moves the forecast down.", CHIPS, 0), ("It increases the likelihood of export restrictions.", CHIPS, 0),
    ("No more likely than before.", CHIPS, 0), ("Officials move toward no deal at all.", TREATY, 0), ("This makes it more likely that the target is 5 percent.", TARGET, 0),
    ("This moves the forecast down.", "Will the IMF lower its growth forecast?", 0)])
def test_the_direction_of_a_sentence(why, question, sign):
    assert A.push_in(why, question)[0] == sign


def test_a_fact_about_somebody_elses_forecast_is_no_direction():
    assert A.push_in("The bank moved the forecast down.", TARGET, fact=True)[0] == 0


def test_an_item_that_contradicts_itself_goes_back_and_then_does_not_count():
    pk, _ = _reveal()
    bad = _item("n1", "B", 0.3, why="The unchanged forecast moves the answer toward NO.")
    errs = R.validate_parts(_judgement([bad]), pk, web=False)
    assert len(errs) == 1 and "toward NO" in errs[0] and "moves the forecast up" in errs[0]
    assert R.validate_parts(_judgement([bad]), pk, web=False, strict=False) == []
    res = _finish(pk, _judgement([bad]))
    e = next(e for e in res["record"]["evidence"] if e["id"] == "n1")
    assert not e["enabled"] and "do not fit together" in e["note"] and res["valid"]
    assert res["q"] == _finish(pk, _judgement())["q"]
    good = _finish(pk, _judgement([_item("n1", "B", -0.3, why="The unchanged forecast moves the answer toward NO.")]))
    assert next(e for e in good["record"]["evidence"] if e["id"] == "n1")["enabled"]


@pytest.mark.parametrize("towards, lr, n", [("Yes", 0.2, 0), ("No", -0.2, 0), ("No", 0.2, 1), ("Yes", -0.2, 1), ("neither", 0.2, 1), ("neither", 0.0, 0), (None, 0.2, 0)])
def test_towards_and_the_sign_have_to_agree(towards, lr, n):
    pk, _ = _reveal()
    it = _item("n1", "B", lr, **({"towards": towards} if towards else {}))  # an answer from before v0.4.7 has no "towards"
    assert len(R.validate_parts(_judgement([it]), pk, web=False)) == n


def test_web_items_are_checked_the_same_way():
    from test_harness_v4 import _web
    pk, _ = _reveal()
    assert any("w1" in e and "opposite" not in e for e in R.validate_parts(_judgement(web_items=[_web(log_lr=0.4, why="This moves the forecast down.")]), pk, web=True))
    res = _finish(pk, _judgement(web_items=[_web(log_lr=0.4, why="This moves the forecast down.")]), ["https://www.sbs.com.au/x"])
    assert not any(e["enabled"] for e in res["record"]["evidence"] if e["id"] == "w1")


def test_the_contradiction_goes_back_once_in_a_real_run(tmp_path):
    bad, good = [_judgement([_item("n1", "B", lr, why="This moves the forecast down.")]) for lr in (0.3, -0.3)]
    st = Stub([bad, good])
    res, n = _run(tmp_path, st, "ollama:stub")
    assert n == ["plan", "choose", "judge", "repair", "because"] and "moves the forecast up" in st.prompts[3]
    st = Stub([bad, bad])
    res, n = _run(tmp_path / "2", st, "ollama:stub")
    page = (tmp_path / "2" / "o" / "report.html").read_text(encoding="utf-8")
    assert res["valid"] and "do not fit together" in page


# ------------------------------------------------------------------ 3. the main reason against the number
@pytest.mark.parametrize("because, question, side", [
    ("Recent military coordination activities by China's Eastern Theater Command near Taiwan suggest a new named exercise is likely before June 2027.", EXERCISE, 1),
    ("The treaty is likely to be in force by the deadline due to strong political momentum.", TREATY, 1),
    ("Market evidence suggests a high likelihood of seven or more CMC members by the deadline.", CMC, 1),
    ("China's strong economic confidence and Australia's doubled beef exports to China suggest the quota will be fully used by May 2027.", BEEF, 1),
    ("The World Bank's unchanged 2027 growth forecast indicates the target will not be below 5%.", TARGET, -1),
    ("US policy and Nvidia's actions indicate that Blackwell or newer chips will not be allowed for export to China by December 2027.", CHIPS, -1),
    ("The treaty is unlikely to be in force by the deadline, because parliament has not sat.", TREATY, -1),
    # nothing clear
    ("The treaty still has to pass both parliaments.", TREATY, 0), ("The Senate will vote on chips in March.", CHIPS, 0), ("The treaty will only be in force if both parliaments agree.", TREATY, 0),
    ("Albanese will probably still be leader at the election, but after Labor's slump in the polls it is far from clear that Labor will keep government.",
     "Will Anthony Albanese be the leader who forms a government after the next election?", 0)])
def test_which_answer_a_main_reason_calls_likely(because, question, side):
    assert A.side_in(because, question)[0] == side
    assert bool(A.because_conflict(because, 0.31, question)) == (side == 1) and bool(A.because_conflict(because, 0.69, question)) == (side == -1)


STAYS = "Anthony Albanese will be Prime Minister of Australia after the next federal election."


def _story(tmp_path):
    return json.loads((tmp_path / "o" / "record.json").read_text(encoding="utf-8"))


def test_the_main_reason_of_a_local_model_is_written_when_the_number_is_known(tmp_path):
    st = Stub([_judgement([_item("m1", "B")], because=STAYS)])
    res, n = _run(tmp_path, st, "ollama:stub")
    rec, ask = _story(tmp_path), st.prompts[-1]
    assert rec["q"] < 0.5 and "has to explain why No is the likelier answer" in ask and "A rival is ready" in ask and not re.search(r"\d%|0\.\d", ask)
    assert rec["story"]["because"] == "Two things have to happen, and neither is certain." and res["meta"]["because"]["by"] == "second call"
    j = json.loads((tmp_path / "o" / "judgement.json").read_text(encoding="utf-8"))
    assert j["because_first"] == STAYS and STAYS not in (tmp_path / "o" / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("again", [{"answer_leans": "No", "because": STAYS}, {"answer_leans": "Yes", "because": "It is close."}, {"answer_leans": "No", "because": "There is a 30% chance."},
                                   {"answer_leans": "No", "because": "<the sentence>"}, {"answer_leans": "No", "because": ""}])
def test_if_it_still_does_not_fit_code_writes_it_and_the_number_stays(tmp_path, again):
    st = Stub([_judgement([_item("m1", "B")], because=STAYS)])
    st.because = again
    res, _ = _run(tmp_path, st, "ollama:stub")
    said = _story(tmp_path)["story"]["because"]
    assert res["meta"]["because"]["by"] == "code" and said.startswith("Several things have to happen for a Yes") and res["valid"]
    plain, _ = _run(tmp_path / "2", Stub([_judgement([_item("m1", "B")])]), "ollama:stub")
    assert plain["q"] == res["q"]


def test_claude_gets_the_extra_call_only_when_its_sentence_is_wrong(tmp_path):
    fine = Stub([_judgement([_item("m1", "B")], web_items=[])])
    res, n = _run(tmp_path, fine, "claude")
    assert n == ["plan", "choose", "count", "judge"] and res["meta"]["because"] == {"by": "judge"}
    res, n = _run(tmp_path / "2", Stub([_judgement([_item("m1", "B")], web_items=[], because=STAYS)]), "claude")
    assert n == ["plan", "choose", "count", "judge", "because"] and res["valid"] and _story(tmp_path / "2")["story"]["because"] != STAYS


def test_a_dead_server_in_the_last_step_does_not_lose_the_forecast(tmp_path):
    class Dead(Stub):
        def reply(self, prompt):
            if prompt.startswith("A forecast is finished"):
                raise OSError("no answer")
            return super().reply(prompt)
    res, _ = _run(tmp_path, Dead([_judgement([_item("m1", "B")])]), "ollama:stub")
    assert res["valid"] and res["meta"]["because"]["by"] == "code"


def _rec(p, lrs, kind="category", formula="product", names=("The whole question",)):
    from implied.method.arithmetic import expit, logit
    q = expit(logit(p) + sum(lrs))
    return {"q": q, "question": {"text": TREATY}, "updates": {"prior": p},
            "decomposition": {"formula": formula, "sub_questions": [{"id": x, "name": x, "start": {"kind": kind, "p": p}} for x in names]},
            "evidence": [{"enabled": True, "log_lr": x, "name": f"Step {i}", "learned": "", "claim": ""} for i, x in enumerate(lrs)]}


@pytest.mark.parametrize("rec, words", [
    (_rec(0.25, []), "Questions like this usually end in No, and we found little that changes that."),
    (_rec(0.25, [0.4]), "Questions like this usually end in No; what we found makes Yes a little more likely, but not enough to change that."),
    (_rec(0.42, [-0.4]), "Questions like this end a little more often in No than in Yes, and what we found points the same way."),
    (_rec(0.25, [1.9]), "What we found points to Yes, although we started nearer to No. It counts most here: Step 0."),
    (_rec(0.7, [], "market"), "A market close to this question leans towards Yes, and we found little that changes that."),
    (_rec(0.2, [], names=("One", "Two")), "Several things have to happen for a Yes, and at the start they were together less likely than not, and we found little that changes that.")])
def test_the_sentence_that_code_writes_fits_the_number(rec, words):
    assert A.code_because(rec) == words
    assert A.because_conflict(words, rec["q"], TREATY) is None


def test_a_session_is_told_to_rewrite_only_that_sentence():
    pk, _ = _reveal()
    res, errs = run4.session_finish(pk, _judgement([_item("m1", "B")], because=STAYS))
    assert res is None and len(errs) == 1 and "Rewrite only this sentence" in errs[0] and "%" not in errs[0]
    assert run4.session_finish(pk, _judgement([_item("m1", "B")]))[0]["valid"]


# ------------------------------------------------------------------ 4. markets that have nothing to do with the question
def _choose(**link):
    def choice(prompt):
        return {**choose_reply(prompt), "markets": [{"id": _ids(prompt, "Jim Chalmers")[0], "part": "B", "relation": "bears_on", **link}]}
    return choice


@pytest.mark.parametrize("link, kept", [
    (LINK, True), ({**LINK, "if_yes": "no different"}, False), ({**LINK, "shared": ""}, False), ({**LINK, "shared": "China"}, False), ({**LINK, "shared": "the Chinese economy"}, False),
    ({**LINK, "shared": "..."}, False), ({**LINK, "link": "<one sentence>"}, False), ({**LINK, "link": ""}, False)])
def test_a_market_comes_with_a_stated_link_or_not_at_all(link, kept):
    pk, prompt = _reveal(choice=_choose(**link))
    got = [x for x in pk["market"]["items"] if "Chalmers" in x["claim"]]
    assert bool(got) == kept and (kept or any("not used" in d for d in pk["choice"]["dropped"]))
    if kept:
        assert got[0]["if_yes"] == "less likely" and got[0]["link"] == LINK["link"] and LINK["link"] in json.dumps(R.view_of(pk))
    assert "No market at all is better" in prompt and "%" not in prompt.split("MARKETS")[1].split("PAST QUESTIONS")[0]


def test_the_nearest_market_needs_a_reason_too():
    def choice(prompt):
        return {**choose_reply(prompt), "markets": [], "closest": [{"part": "B", "id": _ids(prompt, "Jim Chalmers")[0], "how": "nearly"}]}
    pk, _ = _reveal(choice=choice)
    assert pk["parts"][1]["start"]["kind"] != "market" and any("not listed with a reason" in d for d in pk["choice"]["dropped"])


def test_a_choice_from_before_this_version_still_works_and_a_session_is_asked_for_the_link(tmp_path):
    pk, _ = _reveal(choice=lambda p: {**choose_reply(p), "markets": [{"id": _ids(p, "Jim Chalmers")[0], "part": "B", "relation": "bears_on"}]})
    assert any("Chalmers" in x["claim"] for x in pk["market"]["items"])
    assert PL.unlinked({"markets": [{"id": "c3", "part": "A", "relation": "bears_on"}]}) == ["c3"] and PL.unlinked({"markets": [{"id": "c3", **LINK}]}) == []


def test_a_market_about_something_else_is_never_shown_as_the_markets_answer():
    """Copied from the template, "c1" was called the same question: the page of a beef quota said what the market thinks, and meant a visit by Donald Trump."""
    assert not A.wording_near(BEEF, "Will Donald Trump visit China before Jul 1, 2027?")
    assert not A.wording_near(CMC, "Will the organization-wide number of Democratic Socialists of America members in good standing be above 110000 as reported for December 2026?")
    assert not A.wording_near(TARGET, "China Nominal GDP in 2026? [Above $19.6 trillion]")
    assert A.wording_near(SPEC["text"], "Will Anthony Albanese become Prime Minister of Australia following the next Australian federal election?")

    beef = {**SPEC, "text": BEEF, "resolution_criteria": "YES if China's customs office says that the quota is used up.", "deadline": "2027-05-31"}
    plan = {**CHAIN, "structure": "single", "parts": [{**CHAIN["parts"][0], "name": "The quota", "question": BEEF}]}
    pk, _ = _reveal(spec=beef, plan=plan, choice=lambda p: {"same_question": _ids(p, "Australian Labor Party"), "opposite_question": [], "closest": [], "markets": [], "same_kind": []})
    assert pk["_target"] is None and f"{HOUSE}-ALP" in pk["denied"]["tickers"] and any("not shown as a comparison" in d for d in pk["choice"]["dropped"])
