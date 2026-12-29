"""The Asia brief: numbers come from result.json, facts have a link and a date, the disclaimer is everywhere, nothing is hidden. Offline, stub model."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

from implied.method import brief as B
from implied.method.harness.explain import pct_text
from implied.method.signals.same_kind import SameKind

from test_harness_v4 import CHAIN, SPEC, _au_snapshot, _item, _judgement, _past, choose_reply, news_search

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "asia_brief"))
import run_asia  # noqa: E402

REAL = ROOT / "eval" / "asia_brief"


class Stub:
    """Answers plan, choose and judge; every judge run gives another strength."""

    model, think = "qwen-stub", False

    def __init__(self, crash=0):
        self.n, self.crash, self.judged = 0, crash, 0

    def ask_json(self, prompt, schema, think=False, num_predict=None):
        self.n += 1
        if self.crash:
            self.crash -= 1
            raise RuntimeError("broken")
        keys = schema["properties"]
        if "parts" in keys:
            r = copy.deepcopy(CHAIN)
        elif "same_question" in keys:
            r = choose_reply(prompt)
        else:
            self.judged += 1
            r = _judgement([_item("n1", "B", 0.1 * self.judged, name="He wants to stay", learned="He says he will contest the next election.", why="That makes a change less likely.")])
        return {"reply": json.dumps(r), "stats": []}


def _files(tmp_path, slugs=("one", "two")):
    qs = [{"slug": s, "theme": s.title(), "short": s, "spec": SPEC, "settled_by": "x"} for s in slugs]
    fx = {s: {"facts": [{"text": "He leads Labor.", "source": "ABC", "date": "2026-12-01", "url": "https://www.abc.net.au/x", "read": "page"}], "unknown": ["The date."]} for s in slugs}
    (tmp_path / "q.json").write_text(json.dumps({"questions": qs}), encoding="utf-8")
    (tmp_path / "f.json").write_text(json.dumps({"checked_on": "2026-12-23", "questions": fx}), encoding="utf-8")
    return tmp_path / "q.json", tmp_path / "f.json"


def _run(tmp_path, q, stub, only="one"):
    return run_asia.main(["--questions", str(q), "--out", str(tmp_path / "runs"), "--snapshot", "x", "--done", str(tmp_path / "done.json"), "--only", only, "--pages", ""],
                         backend=stub, search=news_search, same_kind=SameKind(_past()))


@pytest.fixture
def ran(tmp_path, monkeypatch):
    real = run_asia.run_parts
    monkeypatch.setattr(run_asia, "run_parts", lambda snap, *a, **k: real(_au_snapshot(), *a, **k))
    monkeypatch.setattr(run_asia, "watch", lambda: None)
    q, f = _files(tmp_path)
    st = Stub()
    assert _run(tmp_path, q, st) == 0
    return tmp_path, q, f, st


def test_numbers_on_the_pages_are_those_of_result_json(ran):
    tmp, q, f, _ = ran
    res = json.loads((tmp / "runs" / "one" / "result.json").read_text(encoding="utf-8"))
    assert res["valid"] and len(res["meta"]["votes"]) == 3
    B.build(q, f, None, tmp / "runs", tmp / "out")
    for p in (tmp / "out" / "asia_brief.html", tmp / "out" / "asia_brief" / "one.html"):
        assert re.search(r'<p class="big[^"]*" data-slug="one">([^<]*)</p>', p.read_text(encoding="utf-8")).group(1) == pct_text(res["q"])
    assert all(pct_text(v["q"]) in (tmp / "out" / "asia_brief.html").read_text(encoding="utf-8") for v in res["meta"]["votes"])


def test_the_disclaimer_the_model_and_the_date_are_on_every_page(ran):
    tmp, q, f, _ = ran
    B.build(q, f, None, tmp / "runs", tmp / "out")
    pages = [tmp / "out" / "asia_brief.html", *(tmp / "out" / "asia_brief").glob("*.html"), tmp / "runs" / "one" / "report.html"]
    assert len(pages) == 4 and run_asia.LABEL == B.DISCLAIMER
    for p in pages:
        assert B.DISCLAIMER in p.read_text(encoding="utf-8"), p
    for p in pages[:3]:
        t = p.read_text(encoding="utf-8")
        assert "qwen" in t and "No outcome is known" in t


@pytest.mark.parametrize("change", [lambda r: r.update(valid=False, failed=["market_bounds"]), lambda r: r.update(q=r["q"] + 0.05), lambda r: r.update(q=None)])
def test_an_invalid_or_doubtful_run_is_shown_without_a_number(ran, change):
    tmp, q, f, _ = ran
    p = tmp / "runs" / "one" / "result.json"
    res = json.loads(p.read_text(encoding="utf-8"))
    change(res)
    p.write_text(json.dumps(res), encoding="utf-8")
    B.build(q, f, None, tmp / "runs", tmp / "out")
    for name in ("asia_brief.html", "asia_brief/one.html"):
        t = (tmp / "out" / name).read_text(encoding="utf-8")
        assert f'data-slug="one">{B.NONE}</p>' in t
    assert "2 of 2 questions have no valid forecast" in (tmp / "out" / "asia_brief.html").read_text(encoding="utf-8")


def test_a_missing_run_is_not_hidden(ran):
    tmp, q, f, _ = ran
    got = B.build(q, f, None, tmp / "runs", tmp / "out")
    assert got["pages"] == 3 and got["numbers"]["two"].startswith(B.NONE)
    assert f'data-slug="two">{B.NONE}</p>' in (tmp / "out" / "asia_brief.html").read_text(encoding="utf-8")


def test_a_critical_review_is_shown_and_an_absent_one_is_named(ran):
    tmp, q, f, _ = ran
    r = tmp / "r.json"
    r.write_text(json.dumps({"questions": {"one": {"grade": "weak", "note": "It mixes up two elections."}}, "weakest": ["The set is small."], "verdict": "Not good enough to rely on"}), encoding="utf-8")
    B.build(q, f, r, tmp / "runs", tmp / "out")
    t = (tmp / "out" / "asia_brief.html").read_text(encoding="utf-8")
    assert "Our check: weak" in t and "It mixes up two elections." in t and "The set is small." in t
    assert t.index("Not good enough to rely on.") < t.index('class="set"') and "Treat it as a first guess" not in t
    B.build(q, f, None, tmp / "runs", tmp / "out")
    assert "Not reviewed" in (tmp / "out" / "asia_brief" / "one.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("bad", [{"url": "www.abc.net.au"}, {"date": "last week"}, {"date": ""}, {"source": ""}, {"read": None}])
def test_a_fact_without_a_link_or_a_date_stops_the_build(ran, bad):
    tmp, q, f, _ = ran
    d = json.loads(f.read_text(encoding="utf-8"))
    d["questions"]["two"]["facts"][0].update(bad)
    f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError):
        B.build(q, f, None, tmp / "runs", tmp / "out")


def test_a_finished_question_is_not_asked_again_and_kept_answers_are_reused(ran):
    tmp, q, _, st = ran
    n = st.n
    assert _run(tmp, q, st) == 0 and st.n == n  # finished: nothing is asked
    res = tmp / "runs" / "one" / "result.json"
    before = json.loads(res.read_text(encoding="utf-8"))["q"]
    res.rename(tmp / "cut.json")  # as if it was cut off just before the end
    again = Stub()
    assert _run(tmp, q, again) == 0 and again.n == 0
    assert json.loads(res.read_text(encoding="utf-8"))["q"] == before


def test_a_stop_request_ends_before_the_next_call(tmp_path):
    k = run_asia.KeptCalls(Stub(), tmp_path / "c", stop=lambda: True)
    with pytest.raises(SystemExit) as e:
        k.ask_json("x", {"properties": {"parts": 1}})
    assert e.value.code == run_asia.STOPPED


def test_a_crash_is_logged_and_tried_once_more(ran):
    tmp, q, _, _ = ran
    assert _run(tmp, q, Stub(crash=1), only="two") == 0
    log = [json.loads(x) for x in (tmp / "runs" / "runlog.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["event"] for x in log if x["slug"] == "two"] == ["fault: crash", "finished"]


def test_the_real_questions_and_facts():
    qs = json.loads((REAL / "questions.json").read_text(encoding="utf-8"))["questions"]
    fx = json.loads((REAL / "facts.json").read_text(encoding="utf-8"))["questions"]
    assert len(qs) == 10 == len({q["slug"] for q in qs}) and set(fx) == {q["slug"] for q in qs}
    B.check_facts(fx, [q["slug"] for q in qs])
    for q in qs:
        s = q["spec"]
        assert s["text"].endswith("?") and s["resolution_criteria"].startswith("YES if") and " NO " in s["resolution_criteria"]
        assert "2027-02-01" <= s["deadline"] <= "2027-12-31" and 2 <= len(fx[q["slug"]]["facts"]) <= 4


# ------------------------------------------------------------------ the Sonnet runner
def _sonnet(tmp_path, ask, cap=100, slugs=("one", "two")):
    import run_sonnet
    q, _ = _files(tmp_path, slugs)
    code = run_sonnet.main(["--questions", str(q), "--out", str(tmp_path / "s"), "--snapshot", "x", "--max-calls", str(cap), "--lanes", "1"], ask=ask)
    return code, [json.loads(x) for x in (tmp_path / "s" / "runlog.jsonl").read_text(encoding="utf-8").splitlines()]


def _answer(calls=7, used=0.1, **more):
    def ask(snap, d, *, counter, **k):
        for i in range(calls):
            counter(f"s{i}")
        d.mkdir(parents=True, exist_ok=True)
        res = {"valid": True, "q": 0.3, "failed": [], **more, "meta": {"calls": [{"rate_limit": {"unifiedWindows": {"seven_day": {"utilization": used, "resetsAt": 9e9}}}}]}}
        (d / "result.json").write_text(json.dumps(res), encoding="utf-8")
        return res
    return ask


def test_sonnet_runner_never_asks_twice_and_never_passes_its_cap(tmp_path):
    assert _sonnet(tmp_path, _answer())[0] == 0
    boom = lambda *a, **k: pytest.fail("asked again")  # noqa: E731
    assert _sonnet(tmp_path, boom)[0] == 0
    code, log = _sonnet(tmp_path / "b" if (tmp_path / "b").mkdir() is None else None, _answer(), cap=10)
    assert code == 3 and log[-1]["open"] == ["two"] and log[-1]["calls"] == 7
    code, log = _sonnet(tmp_path / "c" if (tmp_path / "c").mkdir() is None else None, _answer(calls=12), cap=10)
    assert code == 3 and log[-1]["calls"] == 10  # the cap also cuts inside a question


def test_sonnet_runner_stops_at_three_quarters_of_the_week_and_retries_a_fault_once(tmp_path):
    code, log = _sonnet(tmp_path, _answer(used=0.76))
    assert code == 3 and "seven_day" in log[-1]["why"]
    (tmp_path / "f").mkdir()
    code, log = _sonnet(tmp_path / "f", _answer(valid=False, failed=["model_timeout"]), slugs=("one",))
    assert [x["event"] for x in log] == ["fault", "fault", "end"] and code == 3


def test_a_claude_run_is_described_as_one_that_searched_the_web(ran):
    """The pages said 'small model on a home PC, cannot search the web': untrue for Sonnet, true for the local model."""
    tmp, q, f, _ = ran
    B.build(q, f, None, tmp / "runs", tmp / "local")
    local = (tmp / "local" / "asia_brief.html").read_text(encoding="utf-8")
    d = B.load(q, f, None, tmp / "runs")
    for it in d["items"]:
        if it["ok"]:
            it["view"]["model"] = "claude-sonnet-5-6"
    web, one = B.set_page(d), B.one_page(next(x for x in d["items"] if x["ok"]), d)
    assert "cannot search the web" in local and "searched the web" not in local
    assert "searched the web by itself" in web and "cannot search the web" not in web and "home PC" not in web + one
    assert B.DISCLAIMER_WEB in web and B.DISCLAIMER_WEB in one and "did its own search" in one


def test_weak_starting_points_are_named_by_kind():
    from implied.method.brief import _starts
    x = lambda kind, s: {"view": {"parts": [{"start": {"weak": True, "kind": kind, "sentence": s}}]}}
    got = _starts([x("category", "Of 103 past questions, 14%."), x("history", "So we start halfway between that count and our first."), x("history", "Of 6, none."), x("history", "Of 7, two.")], 10)
    assert got.startswith("4 of 10 have a weak starting point") and "1 started from a rough average" in got and "1 started halfway" in got and "2 started from only a handful" in got


def test_corrected_words_stand_on_the_one_page_too(ran):
    tmp, *_ = ran
    d = tmp / "runs" / "one"
    was = B.forecast_of(d)
    (d / "story.json").write_text(json.dumps({"because": "Only one side said so.", "items": {"n1": {"learned": "One source says it."}}}), encoding="utf-8")
    now = B.forecast_of(d)
    assert now["q"] == was["q"] and now["view"]["answer"]["because"] == "Only one side said so."
    assert "One source says it." in [s["learned"] for p in now["view"]["parts"] for s in p["steps"]]
