"""The M1 review's ways around L1 (REVIEW_method_m1_m5.md, M1-S1..S7): each used to pass."""

import copy
import json
from pathlib import Path

import pytest

from implied.method.arithmetic import MethodArithmeticError, safe_eval
from implied.method.bank import tasks as bank_tasks
from implied.method.l1 import (archived_url, check_file, check_records, main, normalise_url, source_domain)
from test_method_l1 import checks, failed, fresh, load, mutated, one

FX1 = "fx01_forecast_base_rate"


def warned(d):
    return sorted({w["check"] for w in one(d)["warnings"]})


def set_ev(d, *specs):
    """Evidence (url, log_lr) pairs, all in the retrieval log."""
    d["evidence"] = [dict(d["evidence"][0], id=f"e{i}", source_url=u, log_lr=v, direction="up" if v > 0 else "down")
                     for i, (u, v) in enumerate(specs, 1)]
    d["log"]["retrieval_log"] += [{"url": u} for u, _ in specs]


def with_ev(*specs, name=FX1):
    return mutated(name, lambda d: set_ev(d, *specs))


def test_the_good_fixtures_carry_no_warnings():
    for p in sorted((Path(__file__).parent / "fixtures").glob("fx*.json")):
        rep = one(json.loads(p.read_text(encoding="utf-8")))
        assert rep["pass"] and {w["check"] for w in rep["warnings"]} <= {"family_not_compared"}, rep


# --------------------------------------------------------------------------- S1
def test_s1_an_undated_base_rate_url_fails_but_a_dataset_name_does_not():
    d = mutated(FX1, lambda d: d["base_rate"].update(source_published_at=None))
    assert failed(d) == ["source_dates"] and "source_published_at" in checks(d)["source_dates"]["detail"]
    for name in ("task anchor", "BLS CES, 2000-2025"):
        d = mutated(FX1, lambda d: d["base_rate"].update(source=name, source_published_at=None))
        assert failed(d) == []


# --------------------------------------------------------------------------- S2
def task_for(d, **kw):
    q = d["question"]
    return {"task_id": d["record_id"], "mode": d["mode"], "as_of": d["as_of"], "market_id": q["question_id"],
            "venue": q["venue"], "ticker": q["market_ticker"], "event_ticker": q["event_ticker"], "family": None,
            "question": {"text": q["text"], "resolution_criteria": q["resolution_criteria"],
                         "edge_cases": q["edge_cases"], "deadline": q["deadline"]},
            "visible_price": {"price": d["log"]["market_price_seen"]}, **kw}


def test_s2_the_record_is_compared_with_its_task(tmp_path, capsys):
    good = load(FX1)
    tasks = {good["record_id"]: task_for(good)}
    rep = check_records([good], tasks=tasks)["records"][0]
    assert rep["pass"] and rep["checks"]["task_match"]["ok"] and "task_match" not in checks(good)

    def match(fn, name=None):
        d = copy.deepcopy(good)
        fn(d)
        return check_records([d], tasks=tasks)["records"][0]

    late = match(lambda d: (d.update(as_of="2099-01-01T00:00:00Z"), d["evidence"][0].update(published_at="2027-05-01")))
    assert [k for k, v in late["checks"].items() if not v["ok"]] == ["task_match"]  # the review's case
    for fn in (lambda d: d["question"].update(text="Another question?"), lambda d: d["log"].update(market_price_seen=0.9),
               lambda d: d["question"].update(deadline="2027-12-31"), lambda d: d["log"].update(anchor_price=0.4)):
        assert not match(fn)["checks"]["task_match"]["ok"]
    soft = match(lambda d: (d["question"].update(edge_cases=[]), d["log"].update(market_price_seen=None)))
    assert soft["pass"] and [w["check"] for w in soft["warnings"]] == ["task_match", "task_match"]
    renamed = match(lambda d: d.update(record_id=f"{d['record_id']}|claude-a"))  # how the runners name records
    assert renamed["checks"]["task_match"]["ok"]
    assert not check_records([good], tasks={})["records"][0]["pass"]
    # the command, with a tasks file and with a bank folder
    (tmp_path / "tasks").mkdir()
    body = json.dumps(task_for(good)) + "\n"
    (tmp_path / "tasks" / "forecast.jsonl").write_text(body, encoding="utf-8")
    (tmp_path / "r.jsonl").write_text(json.dumps(good) + "\n", encoding="utf-8")
    for t in (tmp_path, tmp_path / "tasks" / "forecast.jsonl"):
        assert main([str(tmp_path / "r.jsonl"), "--tasks", str(t)]) == 0
        assert json.loads(capsys.readouterr().out)["summary"]["checks"]["task_match"]["n_ok"] == 1
    assert main([str(tmp_path / "r.jsonl"), "--tasks", str(tmp_path / "missing")]) == 2
    assert check_file(tmp_path / "r.jsonl")["summary"]["n_pass"] == 1


def test_s2_a_record_filled_from_a_real_task_matches_it():
    from test_bank_question_block import BANK, FORECAST, STALE_ANCHOR, build
    assert BANK
    for ticker, mode in (("KXECONY-27-T3", FORECAST), ("KXPOLW-28", STALE_ANCHOR)):
        t = build(ticker, mode).agent_view()
        d = copy.deepcopy(load(FX1 if mode == FORECAST else "fx04_stale_anchor_h1"))
        d.update(record_id=t["task_id"] + "|r", as_of=t["as_of"], question=bank_tasks.question_block(t))
        d["log"].update(market_price_seen=(t.get("visible_price") or {}).get("price"),
                        anchor_price=(t.get("anchor") or {}).get("price"), anchor_as_of=(t.get("anchor") or {}).get("at"))
        if mode == STALE_ANCHOR:
            d["base_rate"]["p0"] = t["anchor"]["price"]
        rep = check_records([fresh(d)], tasks={t["task_id"]: t})["records"][0]
        assert rep["pass"], rep


# --------------------------------------------------------------------------- S3
def test_s3_a_token_second_domain_does_not_back_a_large_update():
    d = with_ev(("https://a.com/x", 3.0), ("https://b.com/x", 0.001))
    assert failed(d) == ["large_update_sources"] and "0.001" in checks(d)["large_update_sources"]["detail"]
    assert failed(with_ev(("https://a.com/x", 3.0), ("https://b.com/x", 0.2))) == []
    assert failed(with_ev(("https://a.com/x", 0.9), ("https://b.com/x", 0.1), ("https://c.com/x", 0.1))) == []


@pytest.mark.parametrize("second", [
    "https://web.archive.org/web/20261101000000/https://edition.cnn.com/b", "https://archive.ph/2026.11.01-1200/https://cnn.com/b",
    "https://web.archive.org/web/20261101000000*/cnn.com/b", "https://archive.ph/AbCd1",
    "https://webcache.googleusercontent.com/search?q=cache:abc123:https://www.cnn.com/b+&cd=1"])
def test_s3_an_archive_copy_is_not_a_second_source(second):
    d = with_ev(("https://www.cnn.com/a", 0.8), (second, 0.6))
    assert failed(d) == ["large_update_sources"]


def test_s3_archive_links_resolve_to_the_archived_site():
    assert archived_url("https://example.com/x") is None and archived_url("https://archive.ph/AbCd1") == ""
    assert archived_url("http://web.archive.org/web/2026id_/http://example.org/a?b=1") == "http://example.org/a?b=1"
    assert source_domain("https://web.archive.org/web/20261101/https://news.example.co.uk/x") == "example.co.uk"
    assert source_domain("https://www.bbc.com/news/1") == source_domain("https://www.bbc.co.uk/news/1") == "bbc.co.uk"
    ok = with_ev(("https://web.archive.org/web/20261101/https://example.org/a", 0.8), ("https://example.com/b", 0.6))
    assert failed(ok) == []  # two archived or live pages of different sites are two sources


def test_s3_a_decomposition_jump_is_flagged_and_a_constant_expression_fails():
    def jump(expression):
        def fn(d):
            d["base_rate"]["p0"] = 0.05
            d["evidence"] = []
            d["updates"]["prior_source"] = "decomposition"
            d["decomposition"].update(formula="custom_expression", expression=expression)
        return mutated("fx06_custom_expression", fn)
    assert failed(jump("0.95")) == ["decomposition"]
    d = jump("max(s1, s2)")
    rep = one(d)
    assert rep["pass"] and [w["check"] for w in rep["warnings"]] == ["decomposition_shift"]
    assert "0 enabled evidence items" in rep["warnings"][0]["detail"]


def test_s3_offsetting_updates_from_one_domain_are_a_warning():
    d = with_ev(("https://a.com/x", 3.0), ("https://a.com/y", -2.1))
    assert one(d)["pass"] and warned(d) == ["offsetting_updates"]


# --------------------------------------------------------------------------- S4
def test_s4_a_source_that_was_never_retrieved_fails():
    def log(d, *urls):
        d["log"]["retrieval_log"] = [{"url": u} for u in ("https://data.example.org/reference-class", *urls)]
    d = load(FX1)  # cites www.example.com/a and example.org/b
    d["evidence"][0]["source_url"] = "https://never-fetched.net/x"
    assert failed(d) == ["sources_retrieved"] and "never-fetched" in checks(d)["sources_retrieved"]["detail"]
    d["evidence"][0]["enabled"] = False  # not used, so not checked
    assert "sources_retrieved" not in failed(fresh(d))
    d = load(FX1)
    log(d, "http://example.com/a/?utm_source=x#top", "https://example.org/b")
    assert failed(d) == [] and warned(d) == []  # the same page
    log(d, "https://example.com/other", "https://example.org/b")
    assert failed(d) == [] and warned(d) == ["source_not_in_log"]  # a page next to it: a warning only
    d["log"]["retrieval_log"] = []
    assert "sources_retrieved" not in checks(d)  # the runner kept no log: nothing to compare
    d = mutated(FX1, lambda d: d["base_rate"].update(source="Table 3 (https://other.net/table3)."))
    assert failed(d) == ["sources_retrieved"]


def test_s4_a_failed_fetch_is_not_a_retrieval_but_only_warns():
    d = load(FX1)
    for r in d["log"]["retrieval_log"]:
        if r["url"].endswith("/a"):
            r["status"] = "error"
    assert failed(d) == [] and warned(d) == ["source_not_in_log"]


def test_s4_normalise_url():
    same = ["https://www.Example.com/News/Item/", "http://example.com:80/News/Item?utm_campaign=a&fbclid=1#c",
            "https://m.example.com/News/Item/amp/", "https://web.archive.org/web/2026/https://example.com/News/Item",
            "https://example.com/News//Item?ref=home"]
    assert {normalise_url(u) for u in same} == {"example.com/News/Item"}
    assert normalise_url("https://example.com/p?id=2&a=1") == "example.com/p?a=1&id=2"  # real parameters stay
    assert normalise_url("https://example.com/p?id=2") != normalise_url("https://example.com/p?id=3")


# --------------------------------------------------------------------------- S5
def test_s5_a_crashing_expression_fails_its_record_only():
    bad = copy.deepcopy(load("fx06_custom_expression"))
    bad["decomposition"]["expression"] = "s1 + " + "9" * 400
    rep = check_records([load(FX1), bad, load("fx05_noisy_or_no_market")])
    assert [r["pass"] for r in rep["records"]] == [True, False, True]
    assert "OverflowError" in rep["records"][1]["checks"]["decomposition"]["detail"]
    for expr in ("s1 + " + "9" * 400, "(" * 150 + "s1" + ")" * 150, "-" * 180 + "s1", "1e308 * 10 * s1"):
        try:
            safe_eval(expr, {"s1": 0.5})
        except MethodArithmeticError:
            pass  # the only exception that may leave safe_eval


def test_s5_any_exception_in_a_check_is_a_failed_check(monkeypatch):
    from implied.method import l1
    monkeypatch.setattr(l1, "combine", lambda *a, **k: 1 / 0)
    rep = l1.check_records([load(FX1), load("fx06_custom_expression")])["records"]
    assert rep[0]["pass"] and not rep[1]["pass"]
    assert "ZeroDivisionError" in rep[1]["checks"]["decomposition"]["detail"]


# --------------------------------------------------------------------------- S6
def test_s6_stale_anchor_must_use_its_anchor():
    sa = "fx04_stale_anchor_h1"
    d = load(sa)
    d["log"]["market_price_seen"] = 0.5
    assert failed(d) == ["mode_consistency"] and "is the target" in checks(d)["mode_consistency"]["detail"]
    d = load(sa)
    d["log"]["anchor_as_of"] = d["as_of"]
    assert failed(d) == ["mode_consistency"]
    d = mutated(sa, lambda d: d["base_rate"].update(p0=0.7))
    assert failed(d) == ["mode_consistency"] and "not the anchor price" in checks(d)["mode_consistency"]["detail"]
    d["notes"] = "The prior is the thin market's mid, not its last trade."
    assert failed(d) == [] and warned(d) == ["prior_not_anchor"]
    d = mutated(sa, lambda d: d["evidence"][0].update(published_at="2026-11-10"))
    assert failed(d) == [] and warned(d) == ["stale_evidence"]


# --------------------------------------------------------------------------- S7
def test_s7_change_log():
    q = load(FX1)["q"]
    entry = lambda as_of, a, b, **kw: {"as_of": as_of, "q_before": a, "q_after": b, "reason": "synthetic", **kw}

    def run(*entries):
        d = load(FX1)
        d["change_log"] = list(entries)
        return d
    good = run(entry("2026-11-18T00:00:00Z", 0.2, 0.3, evidence_added=["e1", "e9"]),
               entry("2026-11-19T00:00:00Z", 0.3, 0.25, evidence_removed=["e9"], evidence_changed=["e1"]),
               entry("2026-11-20T00:00:00Z", 0.25, q, evidence_added=["e2"]))
    assert failed(good) == [] and checks(good)["change_log"]["ok"]
    assert "change_log" not in checks(load(FX1))
    for bad, needle in (
            (run(entry("2026-11-19T00:00:00Z", 0.2, 0.3), entry("2026-11-18T00:00:00Z", 0.3, q)), "is not after"),
            (run(entry("2026-11-18T00:00:00Z", 0.2, 0.3), entry("2026-11-19T00:00:00Z", 0.4, q)), "previous q_after"),
            (run(entry("2026-11-18T00:00:00Z", 0.2, 0.9)), "the last q_after"),
            (run(entry("2026-11-21T00:00:00Z", 0.2, q)), "after the record's"),
            (run(entry("2026-11-18T00:00:00Z", 0.2, q, evidence_added=["e9"])), "e9 does not exist"),
            (run(entry("2026-11-18T00:00:00Z", 0.2, q, evidence_removed=["e1"])), "still enabled")):
        assert failed(bad) == ["change_log"] and needle in checks(bad)["change_log"]["detail"]


# --------------------------------------------------------------------------- warnings in the report
def test_warnings_never_fail_a_record_and_are_counted():
    old = load(FX1)
    old["log"]["method_version"] = "method-v0.1"
    rep = check_records([old, load(FX1), load("fx07_ladder_t3")])
    assert rep["summary"]["n_pass"] == 3
    assert rep["summary"]["warnings"] == {"duplicate_record_id": 2, "family_not_compared": 1, "method_version": 1}


def test_skill_states_the_rules_l1_enforces():
    skill = (Path(__file__).resolve().parents[2] / ".claude/skills/bayes-forecast/SKILL.md").read_text(encoding="utf-8")
    flat = " ".join(skill.split())
    for needle in ("`source_published_at` is required too", "retrieval log **[L1]**", ">= 0.2 together",
                   "another prior fails unless `notes` says why", "copy it unchanged into `question`",
                   "say in `notes` which item changed and why"):
        assert needle in flat, needle
    assert "until it holds" not in flat  # M1-N6: no fitting log_lr backwards
