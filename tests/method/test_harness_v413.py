"""harness-v0.4.13: the subject's own record (docs/method/OWN_RECORD.md), counts that were refused, and one count of two searches."""

from __future__ import annotations

import copy
import json
import re
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pytest

from implied.method.arithmetic import expit, logit
from implied.method.harness import HARNESS_VERSION, agree as A, counts as C, explain as X, reason as R, report
from implied.method.l1 import _check_parts
from implied.method.runners.local import _Text
from implied.method.schema import record_from_dict

from test_harness_v4 import PAGE, TEXT, SPEC, CHAIN, SameKind, Stub, _au_snapshot, _count, _finish, _item, _judgement, _past, _reveal, _run, _web, choose_reply, news_search

DRILLS = "https://www.example.org/drills"
DATES = ["2016-03-08", "2018-05-23", "2018-10-14", "2022-04-01", "2025-12-29"]
LIST = "Named exercises near the island since 2011, with the day on which each one began. " * 8 + "All from 2012 on. 2016 March 8 First Sword. 2018 23-24 May Second Sword; 14 October 2018 Third Sword. 2022 April 1-2 Fourth Sword. Dec. 29, 2025 Fifth Sword."


def _own(dates=DATES, **kw):
    return {"part": "B", "act": "China announced a named large exercise near the island", "since": "2012-01-01", "since_is": "list begins", "since_why": "the page begins there",
            "acts": [{"date": d, "what": f"Exercise {i}"} for i, d in enumerate(dates, 1)], "source_url": DRILLS, "published_at": "", **kw}


def _apply(raw, pages=None, pk=None):
    pk, got = pk or _reveal()[0], {}
    seen = [{"url": u, "via": "WebFetch", "status": "ok"} for u in (DRILLS, PAGE)]
    return pk, got, C.apply(pk, {"counts": [], "own_records": [], "none_found": "", **raw}, seen, lambda u: {DRILLS: LIST, PAGE: TEXT, **(pages or {})}.get(u), got)


def test_code_makes_the_periods_and_every_one_is_listed():
    pk, got, bad = _apply({"own_records": [_own()]})
    r = got["own B"]
    assert not bad and r["n"] == len(r["cases"]) == 7 and r["k"] == sum(c["yes"] for c in r["cases"]) == 4, r  # two of the five fell into one period of two years
    assert r["p"] == pytest.approx(5 / 9) and r["sentence"].startswith("In 4 of the last 7 periods of about 2 years, China announced")
    assert r["cases"][-1]["case"].endswith("17 December 2026") and "8 March 2016: Exercise 1" in " ".join(c["how"] for c in r["cases"])


@pytest.mark.parametrize("change, word, reader", [
    ({"dates": []}, "in 0 of 7 periods", "never happened"), ({"dates": DATES[:1]}, "in 1 of 7 periods", "only once"), ({"dates": ["2018-05-23", "2018-10-14"]}, "in 1 of 7 periods", "At most one whole period"),
    ({"since": "2018-01-01", "dates": DATES[1:]}, "only 4 periods", "fewer than 5"), ({"since": "2016-03-08"}, "first act itself", "busier"),
    ({"dates": [*DATES[:4], "2025-11-29"]}, "2025-11-29", "did not find"), ({"dates": [*DATES, "2027-01-01"]}, "after the day", "after the day"),
    ({"source_url": "https://www.example.org/never-opened"}, "not a page that this run found", "not among")])
def test_what_is_no_record_is_refused_and_the_reader_is_told(change, word, reader):
    pk, got, bad = _apply({"own_records": [_own(**change)]})
    assert not got and word in bad[0], bad
    assert reader in pk["counts"]["refused"][0]["why"] and C.lost([(got, pk["counts"]["refused"])])


def test_a_page_that_our_program_cannot_open_gives_no_record():
    pk, got, bad = _apply({"own_records": [_own()]}, {DRILLS: None})
    assert not got and "could not open" in bad[0]


def test_dates_as_pages_write_them():
    d = date(2024, 10, 14)
    for t in ("2024-10-14", "14/10/2024", "October 14, 2024", "In 2024 there were two. On 14 October the second", "14–15 Oct 2024", "Oct. 13-15, 2024", "2024年10月14日", "14-Oct-2024", "2020 14 October\u00a02024", "14 October (2024)", "October 13, 14 and 16, 2024", "2024 " + "x " * 900 + "14 October"):
        assert C._date_there(d, True, t), t
    for t in ("October 2024", "14 October 2023", "14 May 2024", "In 2024 there was none. The next one: 14 October 2025", "14 October 2023. In 2024 there was none.", "October 2024, with 14 ships", "In 2023: 14 October\n2024 had none", "13 and 15 October 2024"):
        assert not C._date_there(d, True, t), t
    assert C._date_there(date(2025, 3, 31), True, "from 31 March to 2 April 2025") and C._date_there(date(2025, 12, 31), True, "31 December to 2 January 2026") and C._date_there(date(2024, 10, 15), False, "October 2024")
    assert not C._dates_on("In 2018 the ministry said that China may respond, and the Mayor of 3 towns agreed.")


def test_a_wrong_year_for_a_real_day_is_refused():
    """Review 1, M1: invented drills passed because their day and month stood on the page beside another year."""
    for wrong in ("2018-04-01", "2022-10-14", "2024-12-29"):
        assert not _apply({"own_records": [_own([*DATES, wrong])]})[1], wrong


def test_the_record_begins_where_the_list_begins():
    """Review 1, M2: in the North Korea trial the model began in the year in which the launches started again, on a page that lists them from 1984."""
    older = {DRILLS: LIST + " " + " ".join(f"Older drills: 3 {m} {y}." for y in (2009, 2010, 2011) for m in ("May", "June"))}
    pk, got, bad = _apply({"own_records": [_own()]}, older)
    assert not got and "older dates, from 6 months" in bad[0] and "could not tell where its list begins" in pk["counts"]["refused"][0]["why"]
    pk, got, bad = _apply({"own_records": [_own(since_is="actor began", since_why="The command was founded then")]}, older)
    assert not bad and "the actor itself began then, says the AI model: The command was founded then." in got["own B"]["rule"]


def test_older_dates_can_be_background_and_the_page_says_so():
    """Review 2: a true beginning was refused because the history section of the page held older dates."""
    older = {DRILLS: LIST + " " + " ".join(f"History: 3 {m} {y}." for y in (1904, 1950, 2009) for m in ("May", "June"))}
    r = _apply({"own_records": [_own(since_is="older dates are background")]}, older)[1]["own B"]
    assert "The page also holds older dates, the first from 1904. The AI model left those out, because they are about something else, and began on 1 January 2012: " in r["rule"] and "list begins there" not in r["rule"]
    other = {DRILLS: LIST, PAGE: "History. " * 60 + " ".join(f"3 {m} {y}." for y in (1904, 1950, 2009) for m in ("May", "June"))}
    r = _apply({"own_records": [_own()]}, other)[1]["own B"]  # older dates on another page than the cited one are no reason to refuse
    assert "older dates" not in r["rule"]


def test_a_beginning_has_to_stand_on_an_opened_page():
    """Review 2: "the list on the page begins there" was said of 1984, a year that the cited page does not hold."""
    pk, got, bad = _apply({"own_records": [_own(since="2000-01-01")]})
    assert not got and "stands on no page that you opened" in bad[0] and "stands on no page" in pk["counts"]["refused"][0]["why"]
    r = _apply({"own_records": [_own(since="2000-01-01")]}, {PAGE: "A list of all drills since 2000. " * 20})[1]["own B"]
    assert "a list on " in r["rule"] and r["pages"] == [PAGE]
    assert r["quiet"].startswith(" The first 7 of the 13 periods passed before the first act, on 8 March 2016."), r["quiet"]
    assert C.with_own({"p": .2, "lo": .1, "hi": .3}, [r])["note"].endswith("this record looks too quiet.")
    r = _apply({"own_records": [_own(["2000-01-05", *DATES], since="2000-01-01")]}, {DRILLS: LIST + " On 5 January 2000 the first."})[1]["own B"]
    assert not r["quiet"]


def test_small_words():
    r = _apply({"own_records": [_own(act="The agency issued an emergency order")]})[1]["own B"]
    assert "periods of about 2 years, the agency issued" in r["sentence"]
    pk, _ = _settled()
    assert "quiet periods between and after them are in the start" in str(R.view_of(pk)["parts"][1])
    one = {"q": 0.7, "decomposition": {"formula": "product", "sub_questions": [{"id": "B", "start": pk["parts"][1]["start"]}]}, "evidence": []}
    assert A.code_because(one).startswith("What the same actor did before and how other cases ended, taken together, ")
    p = _Text()
    p.feed("<dl><dt>14 October 2024</dt><dd>153</dd></dl>")
    assert "2024 153" in "".join(p.out)


def test_what_fills_no_whole_period_is_named_and_a_long_list_is_counted_right():
    r = _apply({"own_records": [_own()]})[1]["own B"]
    first = r["cases"][0]["case"]
    assert re.search(r"The first \d+ days do not fill a whole period, so they are not counted\.", r["rule"]), (first, r["rule"])
    r = _apply({"own_records": [_own(["2012-02-05", *DATES])]}, {DRILLS: LIST + " On 5 February 2012 the first."})[1]["own B"]
    assert r["k"] == 4 and "neither is what happened in them (5 February 2012: Exercise 1)" in r["rule"]
    pk = _reveal()[0]
    pk["question"]["deadline"] = "2027-01-15"
    pk, got, bad = _apply({"own_records": [_own()]}, pk=pk)
    r = got["own B"]
    assert not bad and r["n"] > 60 and len(r["cases"]) == r["k"] == 5 and f"Only the 5 of the {r['n']} periods" in r["rule"]
    assert f"The {r['n']} periods we counted" in report._cases({**r, "kind": "record", "counts": [r]})


def test_the_borders_of_a_period():
    """The day of the forecast is in the last period; the last day of one period is not in the next."""
    pk = _reveal()[0]
    pk["question"]["deadline"], end = "2027-03-27", date(2026, 12, 17)  # 100 days
    days = [end - timedelta(days=k) for k in (0, 99, 100, 199, 300)]
    pk, got, bad = _apply({"own_records": [_own([d.isoformat() for d in days], since="2025-01-01")]}, {DRILLS: "Since 2025: " * 50 + " ".join(d.isoformat() for d in days)}, pk)
    assert not bad and [c["yes"] for c in got["own B"]["cases"]][-4:] == [True, False, True, True] and got["own B"]["n"] == 7


@pytest.mark.parametrize("change, word", [({"source_url": "https://polymarket.com/event/x"}, "betting"), ({"published_at": "2027-01-05"}, "after the snapshot")])
def test_a_betting_site_or_a_later_page_gives_no_record(change, word):
    pk = _reveal()[0]
    r, bad = C.check_own(_own(**change), pk, {C.normalise_url(u) for u in (DRILLS, "https://polymarket.com/event/x")}, lambda u: LIST)
    assert r is None and word in bad[0]


def test_the_cells_of_a_table_are_not_one_word():
    """The first trial run: "Joint Sword-2024B", "14 October 2024" and "153" stood in one row and were read as one word, so China's own record was refused."""
    p = _Text()
    p.feed("<table><tr><td>Justice Mission-2025</td><td>29-30 December 2025</td><td>130</td></tr><tr><td>Joint Sword-2024B</td><td>14 October 2024</td><td>153</td></tr></table>")
    assert C._date_there(date(2024, 10, 14), True, "".join(p.out)) and C._date_there(date(2025, 12, 29), True, "".join(p.out))


def _settled(raw=None, second=None):
    pk, got, bad = _apply(raw or {"own_records": [_own()]})
    assert not bad, bad
    found = [got]
    if second:
        _, two, bad = _apply(second, pk=pk)
        assert not bad, bad
        found.append(two)
    C.settle(pk, found, C.unconfirmed(pk["parts"], [(g, [], [{"counts": [], "none_found": "We looked for other cases and found none."}]) for g in found]))
    return pk, pk["parts"][1]


def test_the_record_gets_exactly_half_of_the_say_and_the_start_is_never_firm():
    broad = _reveal()[0]["parts"][1]["start"]
    pk, p = _settled()
    assert C.OWN_WEIGHT == 0.5 and logit(p["start"]["p"]) == pytest.approx((logit(5 / 9) + logit(broad["p"])) / 2) and p["start"]["weak"] and p["start"]["without"] == broad == p["replaced_start"]
    # an act in every period: still half
    pk, got, bad = _apply({"own_records": [_own([f"{y}-06-01" for y in range(2012, 2027)])]}, {DRILLS: "Every year on 1 June. " * 30 + " ".join(f"June 1, {y}." for y in range(2012, 2027))})
    C.settle(pk, [got])
    p = pk["parts"][1]["start"]
    assert not bad and p["counts"][0]["k"] == p["counts"][0]["n"] == 7 and logit(p["p"]) - logit(broad["p"]) == pytest.approx((logit(8 / 9) - logit(broad["p"])) / 2)


def test_it_stands_beside_a_count_of_other_cases_and_two_records_meet_halfway():
    pk, p = _settled({"counts": [_count()], "own_records": [_own()]})
    assert p["start"]["without"]["k"] == 6 and logit(p["start"]["p"]) == pytest.approx((logit(7 / 13) + logit(5 / 9)) / 2)
    pk, p = _settled(second={"own_records": [_own(DATES[1:], since="2011-01-01")]})  # 3 of 7
    assert [c["k"] for c in p["start"]["counts"]] == [4, 3]
    assert logit(p["start"]["p"]) == pytest.approx(((logit(5 / 9) + logit(4 / 9)) / 2 + logit(p["start"]["without"]["p"])) / 2)


def test_the_record_passes_l1_and_a_wrong_weight_does_not():
    pk, _ = _settled({"counts": [_count()], "own_records": [_own()]})
    res = _finish(pk, _judgement())
    assert res["valid"], (res["failed"], res["l1"]["checks"])
    bad = copy.deepcopy(res["record"])
    st = bad["decomposition"]["sub_questions"][1]["start"]
    st["p"] = st["counts"][0]["p"]  # full trust
    assert "not halfway" in _check_parts(record_from_dict(bad))["detail"]
    for change, word in ((lambda s: s["without"].update(k=9), "not the count's"), (lambda s: s.update(weak=False), "is weak"), (lambda s: s["cases"][0].update(yes=not s["cases"][0]["yes"]), "list of periods"),
                         (lambda s: s["without"].update(without=copy.deepcopy(s["without"])), "only count once"), (lambda s: s.update(counts=s["counts"] * 3), "not halfway")):
        bad = copy.deepcopy(res["record"])
        change(bad["decomposition"]["sub_questions"][1]["start"])
        assert word in _check_parts(record_from_dict(bad))["detail"], word


def test_the_page_shows_both_rates_the_weight_the_periods_and_the_same_sum():
    pk, p = _settled()
    pk["refused_counts"] = [{"part": "B", "own": False, "what": "Of 14 stretches, 5 saw one.", "k": 5, "n": 14, "why": "These are periods of one and the same thing."}]
    res = _finish(pk, _judgement())
    v = X.build_view(res["record"], {"valid": True, "meta": {}}, res["pack"], judgement=_judgement())
    part = v["parts"][1]
    s = part["steps"][0]
    assert v["q"] == pytest.approx(res["q"]) and not v["alerts"] and s["kind"] == "record" and part["start"]["p"] == p["start"]["without"]["p"]
    assert expit(logit(part["start"]["p"]) + s["log_lr"]) == pytest.approx(p["start"]["p"])
    for design in report.DESIGNS:
        html = report.render_page(v, design)
        for t in ("What the same actor did before", "In 4 of the last 7 periods", "Each gets half of the say", "The 7 periods we counted", "Of 14 stretches, 5 saw one.", "Why not:", "How far the past of one actor goes"):
            assert t in html, (design, t)
    assert "own-B" in str(v["expert"]["items"]) and "Exercise 1" in str(R.view_of(pk)["parts"][1]["already_in_start"])


def test_one_count_of_two_is_halved_only_if_the_other_search_found_nothing():
    pk, got, _ = _apply({"counts": [_count()]})
    none, other = "We looked for other terms and found no list.", copy.deepcopy(pk)
    ref = [{"part": "B", "own": False, "what": "x", "why": "y"}]
    assert C.unconfirmed(pk["parts"][1:], [(got, [], []), ({}, [], [{"counts": [], "none_found": none}])]) == {}
    for refused, reply, why in ((ref, {"counts": [], "none_found": none}, C.REFUSED), ([], None, C.NO_REPLY), ([], {"counts": [], "none_found": "placeholder"}, C.NO_REPLY)):
        assert C.unconfirmed(pk["parts"][1:], [(got, [], []), ({}, refused, [reply])]) == {"B": why}
        one = copy.deepcopy(pk)
        C.settle(one, [got, {}], {"B": why})
        st = one["parts"][1]["start"]
        assert (st["k"], st["n"]) == (6, 11) and st["p"] == pytest.approx(7 / 13) and st["weak"] and why in st["note"] and "found none" not in st["sentence"]
        assert _finish(one, _judgement())["valid"]
    C.settle(other, [got, {}], {})
    assert other["parts"][1]["start"]["k"] is None and "found none that fit" in other["parts"][1]["start"]["sentence"]


class _Counting(Stub):
    """A whole run with stub answers; ``replies`` are those of the count steps."""
    replies: list = []

    def reply(self, prompt):
        if "how often did something like this happen before" in prompt:
            self.prompts.append(prompt)
            return self.replies.pop(0)
        return super().reply(prompt)

    def run(self, *a, **k):
        r = super().run(*a, **k)
        r["retrieval_log"] += [{"url": DRILLS, "retrieved_at": "2026-12-17T18:13:16Z", "how": "open"}] if r["retrieval_log"] else []
        return r


NONE = {"counts": [], "own_records": [], "none_found": ""}
PAGES = {DRILLS: LIST, PAGE: TEXT}.get


def _whole(tmp_path, *replies, **kw):
    st = _Counting([_judgement([_item("m1", "B")], web_items=[]) for _ in range(3)])
    st.replies = [copy.deepcopy(x) for x in replies]
    res, _ = _run(tmp_path, st, "claude", votes=3, open_page=PAGES, **kw)
    pk = json.loads((tmp_path / "o" / "pack.json").read_text(encoding="utf-8"))
    assert res["valid"], res["failed"]
    return pk, pk["parts"][1]["start"], (tmp_path / "o" / "report.html").read_text(encoding="utf-8")


def test_a_whole_run_says_what_became_of_the_other_search(tmp_path):
    """Review 1, M4: the other search found the own record only, and the page called that "no usable answer"."""
    pk, s, page = _whole(tmp_path / "a", {**NONE, "counts": [_count()]}, {**NONE, "own_records": [_own()]})
    assert s["without"]["k"] is None and "found none that fit" in page and C.NO_REPLY not in page and "What the same actor did before" in page
    pk, s, page = _whole(tmp_path / "b", None, None, {**NONE, "counts": [_count()]})
    assert (s["k"], s["n"]) == (6, 11) and s["weak"] and C.NO_REPLY in page
    once = {**NONE, "own_records": [_own(DATES[:1])]}
    pk, s, page = _whole(tmp_path / "c", once, once, once, {**NONE, "none_found": "withdrawn, because it happened only once"})
    assert not s.get("without") and len(pk["refused_counts"]) == 1 and "A count that we found but did not use" in page and "in 1 of 7 periods" in page


def test_the_second_search_shows_its_beginning_too(tmp_path, monkeypatch):
    """Review 3: the page said "8 of 19" and neither where that list began nor why."""
    pages = {DRILLS: LIST + " First plan: 2000.", PAGE: TEXT + " Drills since 2000."}
    monkeypatch.setitem(globals(), "PAGES", pages.get)
    why = "A judgement call about the command"
    _, s, page = _whole(tmp_path, {**NONE, "own_records": [_own()]}, {**NONE, "own_records": [_own(since="2000-01-01", since_why=why)]})
    assert len(s["counts"]) == 2 and "The second search: 4 of 13 periods" in page and "since 1 January 2000 into periods" in page and why in page and "What it counted: 8 March 2016" in page
    assert "In the second search: The first 7 of the 13 periods passed before the first act" in page
    first, = re.findall(r"The \d+ periods we counted", page)[:1]
    assert first != "The 13 periods we counted"


def test_another_page_that_holds_the_beginning_is_named_on_the_page():
    r = _apply({"own_records": [_own(since="2000-01-01")]}, {PAGE: "A list of all drills since 2000. " * 20})[1]["own B"]
    assert "its beginning or some of its dates stand on" in report._cases({**r, "kind": "record", "counts": [r]})


def test_three_starts_never_give_a_record_more_than_half(tmp_path):
    both = {**NONE, "counts": [_count()], "own_records": [_own()]}
    pk, s, _ = _whole(tmp_path, both, both, starts="three")
    assert s["without"] and C.three_starts(pk) == [] and C.other_start(pk, "count")["parts"][1]["start"] == s


def test_in_a_session_the_record_counts_and_an_earlier_refusal_is_shown(tmp_path, monkeypatch, capsys):
    from implied.method.harness import cli, run4, skill_data as K
    snap = _au_snapshot()
    snap.path, news = "fixture", R.news_for
    monkeypatch.setattr(K, "DEFAULT_ROOT", tmp_path / "skill")
    monkeypatch.setattr(cli, "get_snapshot", lambda a: snap)
    monkeypatch.setattr(run4.S, "load", lambda p: snap)
    monkeypatch.setattr(run4, "_same_kind", lambda: SameKind(_past()))
    monkeypatch.setattr(R, "news_for", lambda *a, **k: news(*a, **{**k, "search": news_search}))
    monkeypatch.setattr(C, "open_page", PAGES)
    out = tmp_path / "o"

    def stage(name, *more):
        return cli.main_forecast(["--stage", name, "--out", str(out), *more]), json.loads(capsys.readouterr().out)

    def write(name, x):
        (out / name).write_text(json.dumps(x), encoding="utf-8")
    stage("plan", "Will Albanese still be prime minister after the election?")
    write("plan.json", {"question": {k: v for k, v in SPEC.items() if k != "search_terms"}, **CHAIN})
    stage("choose")
    write("choice.json", choose_reply((out / "choose_prompt.txt").read_text(encoding="utf-8")))
    stage("prepare")
    write("count.json", {**NONE, "own_records": [_own()], "counts": [_count(cases=[], k=7, n=99)]})
    assert stage("prepare")[0] == 1
    write("count.json", {**NONE, "own_records": [_own()]})
    assert stage("prepare")[0] == 0
    pk = json.loads((out / "pack.json").read_text(encoding="utf-8"))
    assert pk["parts"][1]["start"]["without"] and [r["own"] for r in pk["refused_counts"]] == [False]
    write("judgement.json", _judgement([_item("m1", "B")], web_items=[_web()]))
    rc, said = stage("finish")
    page = (out / "report.html").read_text(encoding="utf-8")
    assert rc == 0 and said["valid"] and "What the same actor did before" in page and "A count that we found but did not use" in page


def test_a_refused_count_that_came_back_is_not_called_refused():
    r = {"part": "B", "own": False, "what": "5 of 14", "why": "w"}
    assert C.lost([({"B": {}}, [r])]) == [] and C.lost([({}, [r, r])]) == [r] and C.lost([({"own B": {}}, [r])]) == [r]


FROZEN = [("compare-repeat, second comparison", "7fd7b0f", "harness-v0.4.10"), ("big-compare, first comparison", "1bc96fa", "harness-v0.4.10"), ("everything-2", "469144b", "harness-v0.4.12")]


@pytest.mark.parametrize("name, commit, version", FROZEN)
def test_frozen_sets_keep_their_version(name, commit, version):
    """Their code is another commit: it knows no own record. And the 30 questions of 21 December run v0.3, which this change does not touch."""
    root = Path(__file__).resolve().parents[2]
    show = lambda f: subprocess.run(["git", "show", f"{commit}:src/implied/method/harness/{f}"], cwd=root, capture_output=True, text=True, encoding="utf-8")  # noqa: E731
    r = show("__init__.py")
    if r.returncode:
        pytest.skip(f"{commit} is not in this clone")
    assert f'HARNESS_VERSION_PARTS = "{version}"' in r.stdout and "own_records" not in show("counts.py").stdout
    assert HARNESS_VERSION == "harness-v0.3"
    for f in ("judge.py", "pack.py", "assemble.py", "market.py", "snapshot.py", "track.py"):  # what v0.3 and the track record are made of
        assert show(f).stdout.replace("\r\n", "\n") == (root / "src/implied/method/harness" / f).read_text(encoding="utf-8") or commit != "469144b", f


def test_the_live_experiment_has_no_forecast_program_of_ours():
    root = Path(__file__).resolve().parents[2]
    r = subprocess.run(["git", "ls-tree", "-r", "--name-only", "174615f", "src/implied/method"], cwd=root, capture_output=True, text=True)
    if r.returncode:
        pytest.skip("174615f is not in this clone")
    assert "src/implied/method/l1.py" in r.stdout and "harness/" not in r.stdout
