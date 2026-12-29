"""harness-v0.4.8: the two faults that ``docs/method/A5_WHY.md`` found, and the three judge runs that may begin in three places."""
import copy
import json

import pytest

from implied.method.arithmetic import expit, logit
from implied.method.harness import agree as A, counts as C, plan as PL, reason as R, run4
from implied.method.harness.report import _votes
from implied.method.l1 import _halfway
from implied.method.schema import PartStart
from test_harness_v4 import PAGE, Stub, _hist, _item, _judgement, _reveal, _run

LAWS = [(f"Law {i}", False) for i in range(16)]


def _mem(cases=LAWS, **kw):
    return {**_hist(cases), "note": C.MEMORY, "weak": True, **kw}


def test_who_says_how_the_cases_ended():
    assert C.from_memory({"outcomes_from": "memory"}) and not C.from_memory({"outcomes_from": "page", "rule": "from background knowledge"})
    assert C.from_memory({"rule": "The page supplies the list; each outcome comes from background knowledge."}) and not C.from_memory({"rule": "All terms since 1949."})
    assert "outcomes_from" in C.COUNT_SCHEMA["properties"]["counts"]["items"]["required"]


@pytest.mark.parametrize("got", [[{"B": _mem()}], [{"B": _mem()}, {"B": _mem(LAWS[:9])}]])
def test_a_count_from_memory_gets_half_of_the_say(got):
    (pk, _) = _reveal()
    broad = pk["parts"][1]["start"]["p"]
    C.settle(pk, copy.deepcopy(got))
    s = pk["parts"][1]["start"]
    st = PartStart.model_validate(s)
    assert s["p"] == pytest.approx(expit((logit(1 / 18) + logit(broad)) / 2)) and s["weak"] and C.MEMORY in s["note"]
    assert _halfway(st) and "no page that we opened says how these cases ended" in s["sentence"] and "said" not in s


def test_one_checked_count_is_enough():
    (pk, _) = _reveal()
    C.settle(pk, [{"B": _mem()}, {"B": _hist([(f"Term {i}", i < 10) for i in range(20)])}])
    s = pk["parts"][1]["start"]
    assert s["n"] == 20 and s["p"] == pytest.approx(11 / 22) and C.MEMORY not in (s["note"] or "")  # the remembered one is left out


def test_a_ladder_without_a_number_shows_its_other_steps():
    it = {"implied_p": None, "rungs": [{"strike": 5.1, "price": 0.11}, {"strike": 5.09, "price": 0.23}]}
    assert R._steps_of(it) == " Prices of the other steps: 5.09 at 23%, 5.1 at 11%." and R._steps_of({**it, "implied_p": 0.4}) == "" and R._steps_of({}) == ""
    dates = {"implied_p": None, "rungs": [{"strike": "2027-07-01", "price": 0.4}, {"strike": "2027-01-01", "price": 0.1}]}
    assert R._steps_of(dates) == " Prices of the other steps: 2027-01-01 at 10%, 2027-07-01 at 40%." and R._steps_of({**dates, "implied_p": 0.3}) == ""


def test_three_places_to_begin():
    (pk, _) = _reveal()
    broad = pk["parts"][1]["start"]["p"]
    C.settle(pk, [{"B": _hist([(f"Term {i}", i < 2) for i in range(30)])}])
    before = json.dumps(pk)
    ps = [C.other_start(pk, w)["parts"][1]["start"] for w in C.THREE]
    assert [round(s["p"], 6) for s in ps] == [round(3 / 32, 6), round(broad, 6), round(expit((logit(3 / 32) + logit(broad)) / 2), 6)] and json.dumps(pk) == before
    assert _halfway(PartStart.model_validate(ps[2])) and C.other_start(pk, "broad")["parts"][0] == pk["parts"][0]  # a part without a count never moves


class Counts(Stub):
    count = {"counts": [{"part": "B", "rule": "All terms since 1949.", "sentence": "Of the 30 terms since 1949, 2 ended so.", "cases": [], "k": 2, "n": 30, "outcomes_from": "page",
                         "source_url": PAGE, "published_at": ""}], "none_found": ""}


def _three(tmp_path, **kw):
    js = [_judgement([_item("m1", "B")], web_items=[]) for _ in range(3)]
    st = Counts(js)
    res, n = _run(tmp_path, st, "claude", votes=3, open_page=lambda u: "Of the 30 terms, 2 of 30 ended so. " * 30, **kw)
    return st, res, n


def test_a_run_with_three_starts_shows_one_whole_run_and_says_so(tmp_path):
    st, res, n = _three(tmp_path, starts="three")
    assert res["valid"], res["failed"]
    v = res["meta"]["votes"]
    assert [x["start"] for x in v] == ["count", "broad", "halfway"] and v[2]["shown"] and len({x["q"] for x in v}) == 3 and len(n) == 7
    rec = json.loads((tmp_path / "o" / "record.json").read_text(encoding="utf-8"))
    assert rec["q"] == v[2]["q"] and rec["decomposition"]["sub_questions"][1]["start"]["p"] == pytest.approx(v[2]["starts"]["B"], abs=1e-4)
    page = (tmp_path / "o" / "report.html").read_text(encoding="utf-8")
    assert "each time from another starting point" in page and "So we start halfway between that count and our first, rougher start" in page


def test_without_the_switch_all_judges_begin_in_one_place(tmp_path):
    st, res, _ = _three(tmp_path)
    v = res["meta"]["votes"]
    assert "start" not in v[0] and len({x["q"] for x in v}) == 1 and st.prompts[-1] == st.prompts[-2] == st.prompts[-3]
    assert "each time from the same starting point" in _votes({"range": {"votes": [0.2, 0.2, 0.2]}})


# ------------------------------------------------------------------ what the review of v0.4.7 found (docs/reviews/REVIEW_harness_v047.md)
def _rec(prior, q, lrs, formula="product", n=1, kind="category"):
    subs = [{"id": str(i), "name": f"Part {i}", "start": {"kind": kind, "p": prior}} for i in range(n)]
    return {"q": q, "question": {"text": "Will the treaty be in force by June 2027?"}, "updates": {"prior": prior}, "decomposition": {"formula": formula, "sub_questions": subs},
            "evidence": [{"enabled": True, "log_lr": x, "name": f"Step {i}", "learned": "", "claim": "c"} for i, x in enumerate(lrs)]}


@pytest.mark.parametrize("rec, has, not_", [
    (_rec(.5, .5, []), "about as often as in No", "more often"),
    (_rec(.5, .4, [-.4]), "makes No the likelier answer", "nearer to"),
    (_rec(.19, .31, [-1.0, .8], n=2), "makes Yes more likely, but not enough", "same way"),
    (_rec(.35, .485, [-1.0, .7], "sum_exclusive", 2), "makes Yes more likely, and that brings the answer close to the middle", "same way"),
    (_rec(.03, .38, [3.0]), "makes Yes much more likely", "little"),
    (_rec(.25, .25, [1.2, -1.2]), "pulls in both directions", "found little")])
def test_the_reason_that_code_writes_follows_the_answer_and_not_the_sum_of_the_steps(rec, has, not_):
    s = A.code_because(rec)
    assert has in s and not_ not in s


def test_one_step_never_pulls_in_both_directions():
    s = A.code_because(_rec(.18, .187, [.5], n=2))
    assert "both" not in s and "changes that very little" in s


def test_three_judges_begin_in_three_places_or_the_page_does_not_say_so():
    (pk, _) = _reveal()
    C.settle(pk, [{"B": _mem()}])  # a count from memory lies halfway already
    ps = [x["parts"][1]["start"] for x in C.three_starts(pk)]
    assert len({round(s["p"], 6) for s in ps}) == 3 and ps[0]["p"] == pytest.approx(1 / 18) and ps[2]["p"] == pk["parts"][1]["start"]["p"]
    assert all(PartStart.model_validate(s) for s in ps) and _halfway(PartStart.model_validate(ps[2]))
    (pk, _) = _reveal()
    assert C.three_starts(pk) == []
    two = lambda k, n: {**_hist([("x", True)]), "k": k, "n": n, "p": (k + 1) / (n + 2), "cases": None}  # noqa: E731
    C.settle(pk, [{"B": two(2, 30)}, {"B": two(9, 30)}])  # two counts that met halfway
    assert C.three_starts(pk) == []


def test_two_remembered_counts_without_lists_are_halved_too():
    (pk, _) = _reveal()
    broad, two = pk["parts"][1]["start"]["p"], lambda k, n: {**_mem([("x", True)]), "k": k, "n": n, "p": (k + 1) / (n + 2), "cases": None}
    C.settle(pk, [{"B": two(2, 30)}, {"B": two(1, 12)}])
    assert pk["parts"][1]["start"]["p"] == pytest.approx(expit((logit(3 / 32) + logit(broad)) / 2))


def test_a_surname_alone_is_a_name_too():
    assert not A.wording_near("Will Biden visit China in 2027?", "Will Trump visit China in 2027?") and A.wording_near("Will Trump visit China in 2027?", "Will Trump visit China in 2027?")
    assert not A.wording_near("Will Xi Jinping hold a formal bilateral meeting with the prime minister of Japan by 31 December 2027?", "Will Trump meet Xi Jinping in 2027?")
    assert A.wording_near("Will the US Congress pass a crypto bill in 2027?", "Will Congress pass a crypto bill in 2027?")


def test_the_second_call_is_told_the_truth_about_a_chain_that_fell():
    p = A.because_prompt(_rec(.57, .40, [1.0, -.8], n=2))
    assert "leaned towards Yes" in p and "does not lead to No" not in p and "Name what counts most for No" in p
    assert "close to the middle" in A.because_prompt(_rec(.5, .4, [-.4]))


@pytest.mark.parametrize("market", ["Will Donald Trump meet Xi Jinping between Jan 1, 2027 and Dec 31, 2027 (ET)?", "Will Joe Biden visit Japan by 31 December 2027?"])
def test_a_market_that_names_somebody_else_is_no_comparison(market):
    assert not A.wording_near("Will Xi Jinping hold a formal bilateral meeting with the prime minister of Japan by 31 December 2027?", market)
    assert not A.wording_near("Will China's suspended October 2025 rare earth export controls take effect by 31 December 2027?", "Will the U.S. raise its AI chip export ceiling for China before Jul 1, 2027?")


@pytest.mark.parametrize("s, q", [
    ("The Democrats are likely to win the Senate election in Texas.", "Will the Republicans win the Senate election in Texas?"),
    ("A rival is likely to win the governor election in Texas.", "Will Greg Abbott win the governor election in Texas?"),
    ("The first submarine is likely to arrive in late 2028, after the deadline.", "Will the first submarine arrive by 31 December 2027?"),
    ("The party will likely hold 45 seats in the Senate.", "Will the party hold more than 50 seats in the Senate?")])
def test_a_sentence_about_something_else_takes_no_side(s, q):
    assert A.side_in(s, q)[0] == 0


def test_somebody_elses_estimate_is_no_push():
    assert A.push_in("The central bank has moved the estimate down twice, which makes a cut more likely.")[0] == 0
    assert A.push_in("It points to No on the rival's own contest, which helps us.")[0] == 0
    assert A.push_in("This moves the forecast down.")[0] == -1


def test_the_short_list_says_why_a_contradicting_item_does_not_count(tmp_path):
    it = _item("m1", "B", 0.4, why="A rival is ready. This moves the forecast down.")
    res, _ = _run(tmp_path, Stub([_judgement([it], web_items=[]), _judgement([it], web_items=[])]), "claude")
    page = (tmp_path / "o" / "report.html").read_text(encoding="utf-8")
    left = page.split('class="leftout"')[1].split("</details>")[0]
    assert "The AI model" in left and "do not fit together" in left and "moves the forecast down" not in left and "opposite directions" not in page


def test_a_choice_begun_with_an_older_version_keeps_its_rules():
    cand = {"market_ids": {"c1": "T1"}, "past_ids": {}, "aside_ids": {}}
    plan = {"parts": [{"id": "A", "name": "x", "question": "Will x happen?"}], "structure": "single"}
    raw = {"same_question": [], "opposite_question": [], "closest": [{"part": "A", "id": "c1", "how": "nearly"}], "markets": [], "same_kind": []}
    assert PL.clean_choice(raw, plan, cand)[0]["markets"] == [] and PL.clean_choice({**raw, PL.BEFORE_LINKS: True}, plan, cand)[0]["markets"][0]["id"] == "c1"
    assert run4.BEFORE_LINKS == PL.BEFORE_LINKS


def test_a_sister_market_is_not_the_hidden_one():
    from implied.method.harness.find import names_ticker, sisters_of
    t, sis = "KXHUANGREFERRAL-27", "KXHUANGREFERRAL-27-JAN01"
    known = sisters_of([t, "KXA-1"], [t, sis, "KXA-1", "KXA-10", "KXB"])
    assert known == {t: [sis], "KXA-1": ["KXA-10"]}
    assert not names_ticker(t, f"rung {sis}: a bound; {sis.lower()}.html", known) and names_ticker(t, f"rung {sis}: a bound")  # without the list the check stays strict
    for x in (f"markets/{t}", f"{t}.", f"{t}.The price", f"{t}.html", f"{t}-YES", f"{t}-NO at 40", t.lower(), f"{t}-JAN02", f"{t}8", f"{sis} and {t}"):
        assert names_ticker(t, x, known), x


def test_the_view_still_refuses_the_hidden_market_itself():
    from implied.forecaster.world import LeakError
    (pk, _) = _reveal()
    t, it = pk["denied"]["tickers"][0], pk["market"]["items"][0]
    pk["sisters"] = {t: [f"{t}-X9"]}
    it["claim"] += f" {t}-X9"
    R.view_of(pk)
    for tail in ("", "-YES", "-X8"):
        with pytest.raises(LeakError):
            R.view_of({**pk, "market": {**pk["market"], "items": [{**it, "claim": it["claim"] + f" {t}{tail}"}]}})


# ------------------------------------------------------------------ the benchmark's arm for three starting points, and what keeps a question out
def test_the_arm_with_three_starts_waits_for_the_other_and_takes_over_its_steps(tmp_path, monkeypatch):
    from implied.method.harness import bench, cli
    calls = []
    monkeypatch.setattr(bench, "_bank_dir", lambda b: tmp_path)
    monkeypatch.setattr(bench, "_load_bank", lambda b: ({"tasks": [{"ticker": "Q1", "topic": "a"}]}, {"snapshot_path": "x"}))
    monkeypatch.setattr(bench.S, "load", lambda p: None)
    monkeypatch.setattr(cli, "run_forecast", lambda snap, td, **kw: calls.append(kw) or {"status": "ok", "q": 0.5, "valid": True, "meta": {}})
    assert bench.run_arm("b", "V4S+M", 10, True, say=lambda *_: None)["ran"] == 0 and not calls  # nothing to take over yet
    (tmp_path / "V4pM" / "Q1").mkdir(parents=True)
    (tmp_path / "V4pM" / "Q1" / "result.json").write_text("{}", encoding="utf-8")
    bench.run_arm("b", "V4S+M", 10, True, say=lambda *_: None)
    assert calls[0]["starts"] == "three" and calls[0]["votes"] == 3 and calls[0]["reuse"] == tmp_path / "V4pM" / "Q1" and calls[0]["harness"] == "v0.4"
    bench.run_arm("b", "S+M", 10, True, say=lambda *_: None)
    assert "starts" not in calls[1] and calls[1]["votes"] == 1


def test_a_try_that_was_thrown_away_flags_nothing_and_only_real_odds_can_be_the_rule(tmp_path, monkeypatch):
    from implied.method.harness import bench
    for s in ("judge", "judge-again", "judge2"):
        (tmp_path / "steps" / s).mkdir(parents=True)
        (tmp_path / "steps" / s / "transcript.jsonl").write_text("", encoding="utf-8")
    seen = {"meta": {"odds_seen": [{"step": "judge", "dropped": True, "hits": []}, {"step": "judge2", "dropped": False, "hits": []}]}}
    assert [json.dumps(p).count("again") for p in bench._read_by_the_answer(tmp_path, seen)] == [1, 0] and len(bench._read_by_the_answer(tmp_path, {})) == 3
    row = lambda i, q, kinds: {"task": i, "cluster": i, "crowd": 0.5, "q": q, "kl": abs(q - .5), "brier": (q - .5) ** 2, "valid": True, "leak": bool(kinds), "leak_kinds": kinds,  # noqa: E731
                               "denied_listed": 0, "schema_error_first": False, "schema_error_final": False, "tool_errors": 0, "wall_s": 1.0}
    flags = {"a": [], "b": ["near_target"], "c": ["near_target", "odds_pattern"]}
    got = lambda *_: ({arm: {i: row(i, q, k) for i, k in flags.items()} for arm, q in (("S+M", .4), ("V4+M", .3))}, {"snapshot": "s", "as_of": "t", "n": 3})  # noqa: E731
    monkeypatch.setattr(bench, "_load_bank", lambda b: ({"tasks": [{"cluster": i} for i in flags]}, {}))
    monkeypatch.setattr(bench, "bank_rows", got)
    assert bench.score("x", boots=20)["paired"]["V4+M - S+M"]["n"] == 1 and bench.score("x", boots=20, leave_out="odds")["paired"]["V4+M - S+M"]["n"] == 2
    with pytest.raises(ValueError):
        bench.score("x", leave_out="none")


def test_a_real_run_with_three_starts_takes_over_what_it_can(tmp_path):
    class Writes(Counts):
        def run(self, prompt, out_dir, **kw):
            (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            return super().run(prompt, out_dir, **kw)
    page = lambda u: "Of the 30 terms, 2 of 30 ended so. " * 30  # noqa: E731
    js = lambda n: [_judgement([_item("m1", "B")], web_items=[]) for _ in range(n)]  # noqa: E731
    _run(tmp_path, Writes(js(3)), "claude", votes=3, open_page=page)
    (tmp_path / "o").rename(tmp_path / "old")
    st = Writes(js(2))
    st.prompts = ["plan", "choose"]
    res, n = _run(tmp_path, st, "claude", votes=3, open_page=page, reuse=tmp_path / "old", starts="three")
    assert res["valid"] and n == ["judge2", "judge3"] and [v["start"] for v in res["meta"]["votes"]] == ["count", "broad", "halfway"]
