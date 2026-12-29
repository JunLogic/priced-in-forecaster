"""The second review's SHOULDs (REVIEW_method_m1_m5.md, method-fix / M3 / M4) and the D-87.5 L1 rule (method-fix2).

Each test here failed on method-m5 5f2846c and passes after the fix (checked by running this file against an export of it).
"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from runner_helpers import fake_backend, make_bank

from implied.method import l1, leak, scoring
from implied.method.leak import key_terms, load_deny_list, scan_text
from implied.method.runners import batch, denylist, frontier, prompts
from implied.method.runners.batch import BatchRunner, RunDir, Stop

from m4_helpers import loose_targets, rec, tgt  # noqa: F401

FIX = Path(__file__).parent / "fixtures"


def fx(name="fx01_forecast_base_rate"):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


def runner_made(d, pages=(), calls=("WebFetch",)):
    """The record as a runner leaves it: runner:setup first, then the run's calls and pages."""
    d["log"]["tool_calls"] = [{"tool": "runner:setup", "input": {}}] + [{"tool": t, "input": {"url": "x"}} for t in calls]
    d["log"]["retrieval_log"] = [{"url": u, "retrieved_at": "2026-11-20T00:10:00Z", "via": "WebFetch", "status": "ok"} for u in pages]
    return d


def checks(d, outputs=None):
    rep = l1.check_records([d], outputs={d["record_id"]: outputs} if outputs is not None else None)["records"][0]
    return {k: v for k, v in rep["checks"].items()}, rep


ALL_PAGES = ("https://data.example.org/reference-class", "https://www.example.com/a", "https://example.org/b")


# ---------------------------------------------------------------- 1. D-87.5: L1 against the run's own log

def test_a_run_that_retrieved_nothing_cannot_cite_anything():
    c, rep = checks(runner_made(fx(), pages=(), calls=()))
    assert not rep["pass"]
    assert not c["sources_retrieved"]["ok"] and "no retrieval at all" in c["sources_retrieved"]["detail"]
    assert not c["base_rate_provenance"]["ok"] and "no tool output" in c["base_rate_provenance"]["detail"]


def test_a_complete_log_needs_the_page_itself_not_its_site():
    d = runner_made(fx(), pages=("https://www.example.com/other", *ALL_PAGES[:1], ALL_PAGES[2]))
    c, _ = checks(d, outputs=["of the 40 cases, 7 happened"])
    assert not c["sources_retrieved"]["ok"] and "www.example.com/a" in c["sources_retrieved"]["detail"]
    assert c["base_rate_provenance"]["ok"]


def test_the_base_rate_count_must_be_in_a_tool_output():
    d = runner_made(fx(), pages=ALL_PAGES)
    assert checks(d, outputs=["of the 40 cases, 7 happened"])[0]["base_rate_provenance"]["ok"]
    c, _ = checks(d, outputs=["of the 1400 cases, 7 happened on 2026-12-40", "rate 0.40"])
    assert not c["base_rate_provenance"]["ok"] and "n = 40" in c["base_rate_provenance"]["detail"]
    c, rep = checks(d)  # outputs not given: the count is not looked for, and the report says so
    assert c["base_rate_provenance"]["ok"] and any(w["check"] == "base_rate_count_unverified" for w in rep["warnings"])


def test_stale_anchor_prior_and_hand_made_records_keep_their_rules():
    d = runner_made(fx("fx04_stale_anchor_h1"), pages=(), calls=())
    d["evidence"] = []
    c, _ = checks(d, outputs=[])
    assert c["base_rate_provenance"]["ok"]
    d = fx()
    d["log"]["retrieval_log"] = []                      # hand-made, no runner:setup: nothing to compare with
    c, _ = checks(d)
    assert "sources_retrieved" not in c and "base_rate_provenance" not in c


def test_check_command_reads_tool_outputs_from_the_batch(tmp_path, capsys):
    d = runner_made(fx(), pages=ALL_PAGES)
    d["log"]["transcript_path"] = "b1/run1/transcript.jsonl"
    run = tmp_path / "b1" / "run1"
    run.mkdir(parents=True)
    (run / "tool_log.jsonl").write_text(json.dumps({"tool": "WebFetch", "input": {}, "result": "cases: 39", "is_error": False})
                                        + "\n", encoding="utf-8")
    recs = tmp_path / "b1" / "records.jsonl"
    recs.write_text(json.dumps(d) + "\n", encoding="utf-8")
    assert l1.main([str(recs), "--runs", str(tmp_path / "b1"), "--out", str(tmp_path / "r.json")]) == 1
    rep = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert not rep["records"][0]["checks"]["base_rate_provenance"]["ok"]
    # method-v0.4: the base-rate block must also match a logged base-rate answer (D-88.2)
    from implied.method.signals.base_rate import query_hash
    ev = (d.get("question") or {}).get("event_ticker")
    q = {"as_of": d["as_of"], "exclude_events": [ev] if ev else []}   # fix3b F3-M3: the answer's query is checked
    ans = {"p0": d["base_rate"]["p0"], "n": 40, "n_yes": 8, "query": q, "query_hash": query_hash(q)}
    d["base_rate"]["tool"] = {"n": 40, "k": 8, "rate": ans["p0"], "query_hash": query_hash(q)}
    recs.write_text(json.dumps(d) + "\n", encoding="utf-8")
    (run / "tool_log.jsonl").write_text(json.dumps({"tool": "base_rate", "input": {}, "result": json.dumps(ans)}) + "\n",
                                        encoding="utf-8")
    assert l1.main([str(recs), "--runs", str(tmp_path / "b1"), "--out", str(tmp_path / "r.json")]) == 0


def test_python_calc_echo_is_not_a_count():
    assert batch.base_rate_n_seen({"base_rate": {"n": 40}}, [{"tool": "python_calc", "input": {}, "result": "40"}]) is False
    assert batch.base_rate_n_seen({"base_rate": {"n": 40}}, [{"tool": "kalshi_tool", "input": {}, "result": '{"n": 40}'}]) is False


# ---------------------------------------------------------------- 2. the scorer counts tasks without a record

def _batch_dir(tmp_path, name, runner_id, outcomes):
    d = tmp_path / name
    d.mkdir()
    (d / "batch.json").write_text(json.dumps({"batch": name, "config": {"runner_id": runner_id}}), encoding="utf-8")
    for tid, out in outcomes.items():
        (d / tid).mkdir()
        (d / tid / "status.json").write_text(json.dumps({"state": "done", "outcome": out, "task_id": tid,
                                                         "mode": "hidden_price"}), encoding="utf-8")
    return d


def test_missing_records_are_counted_and_arms_compared_on_common_tasks(tmp_path):
    targets = [tgt(f"T{i}", 0.2 + 0.05 * i, f"E{i}") for i in range(6)]
    a = [rec(f"T{i}", 0.3, runner="frontier:sonnet") for i in range(6)]
    b = [rec(f"T{i}", 0.5, runner="local:tiny", model="tiny") for i in range(3)]          # the local arm failed on T3..T5
    batches = scoring.load_batches([_batch_dir(tmp_path, "fa", "frontier:sonnet", {f"T{i}": "valid" for i in range(6)}),
                                    _batch_dir(tmp_path, "lb", "local:tiny", {**{f"T{i}": "valid" for i in range(3)},
                                                                              "T3": "no_record", "T4": "schema_fail",
                                                                              "T5": "runner_error"})])
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    out = scoring.score(a + b, scoring.TargetIndex(targets), "hidden_price", allow_unscanned=True, now=now, batches=batches)
    cov = out["arms"]["local:tiny"]["hidden_price"]["coverage"]
    assert (cov["tasks_asked"], cov["n_scored"], cov["n_no_record"], cov["n_schema_fail"], cov["n_asked_not_scored"]) == (6, 3, 2, 1, 3)
    assert cov["with_missing_as_baseline"]["n_tasks"] == 6
    rows = out["arms"]["local:tiny"]["hidden_price"]["rows"]
    d3 = sum(r["loss"]["kl"]["agent"] - r["loss"]["kl"]["stratum_base_rate"] for r in rows)
    assert cov["with_missing_as_baseline"]["diff"] == pytest.approx(d3 / 6)
    pair = out["paired"]["hidden_price"]["frontier:sonnet vs local:tiny"]
    assert (pair["n_common_tasks"], pair["only_in_a"], pair["only_in_b"]) == (3, 3, 0) and pair["ci95"] is None
    assert "Arm against arm" in scoring.to_markdown(out) and "Coverage: asked 6" in scoring.to_markdown(out)
    # without --batches the report says that missing tasks are not counted
    out = scoring.score(b, scoring.TargetIndex(targets), "hidden_price", allow_unscanned=True, now=now)
    assert "not given" in out["arms"]["local:tiny"]["hidden_price"]["coverage"]["tasks_asked"]


def test_a_leak_report_for_another_run_of_the_same_record_id_is_no_scan():
    r = rec("T0", 0.3)
    r.chain.hash = "aaa"
    rep = {"records": [{"record_id": r.record_id, "flag": False, "reasons": [], "scanned": True, "policy": "denied",
                        "near_target_checked": True, "record_hash": "bbb"}]}
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "l.json"
        p.write_text(json.dumps(rep), encoding="utf-8")
        leaks = scoring.load_leaks([p])
    assert scoring.leak_for(leaks, r) is None
    r.chain.hash = "bbb"
    assert scoring.leak_for(leaks, r)["complete"]


def test_l1_failures_are_counted_and_sliced():
    targets = [tgt("T0", 0.3, "E0"), tgt("T1", 0.4, "E1")]
    bad = rec("T1", 0.4)
    bad.updates.q_raw = 0.9                               # arithmetic no longer holds
    out = scoring.score([rec("T0", 0.3), bad], scoring.TargetIndex(targets), "hidden_price", allow_unscanned=True,
                        now=datetime(2026, 12, 12, tzinfo=timezone.utc))
    layer = out["arms"]["frontier-sonnet"]["hidden_price"]
    assert layer["coverage"]["n_l1_fail"] == 1 and layer["slices"]["l1_pass_only_unverified"]["n_records"] == 1


# ---------------------------------------------------------------- 3. the Python guard

def test_python_guard_has_no_tail_switch_no_sqlite_and_an_allow_list(tmp_path):
    run = tmp_path / "runs" / "b1" / "task"
    scratch, elsewhere = run / "scratch", tmp_path / "other_agent_scratch"
    scratch.mkdir(parents=True)
    elsewhere.mkdir()
    (elsewhere / "raw_pull.json").write_text("prices", encoding="utf-8")
    (run / "kalshi_run.json").write_text("{}", encoding="utf-8")
    env = frontier.child_env(sys.executable, run / "kalshi_run.json")
    repo = prompts.REPO.as_posix()

    def py(*args):
        return subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True, cwd=scratch)

    for args in (["-c", f"print(open('{repo}/README.md').read())", "-m", "implied.method", "kalshi-tool"],
                 ["-c", f"print(open('{(elsewhere / 'raw_pull.json').as_posix()}').read())"],
                 ["-c", f"import sqlite3; sqlite3.connect('{(elsewhere / 'x').as_posix()}' + '.d' + 'b')"],
                 ["-c", "import sqlite3; sqlite3.connect('file:' + 'feeds.d' + 'b?mode=ro', uri=True)"],
                 ["-c", "import sqlite3; sqlite3.connect(':memory:')"]):  # ATTACH would open any file (RR6)
        r = py(*args)
        assert r.returncode != 0 and "agent run" in r.stderr, (args, r.stdout, r.stderr)
    r = py("-c", "import sqlite3, statistics, fractions, decimal, datetime, uuid; print('ok')")
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_leak_scanner_scans_a_kalshi_tool_tail(tmp_path):
    w = leak._Run(load_deny_list())
    ok = leak.ToolResult("Bash", {"command": "python -m implied.method kalshi-tool market KXA-1"}, "{}", False)
    tail = leak.ToolResult("Bash", {"command": "python -c \"print(1)\" -m implied.method kalshi-tool"}, "{}", False)
    chained = leak.ToolResult("Bash", {"command": "python -m implied.method kalshi-tool market KXA-1; cat x"}, "{}", False)
    assert w.classify(ok)[0] == "kalshi_tool"
    assert w.classify(tail)[0] == "shell" and w.classify(chained)[0] == "shell"


# ---------------------------------------------------------------- 4. as_of age limit

def test_a_task_older_than_the_limit_is_refused_without_a_model_call(tmp_path, monkeypatch):
    bank = make_bank(tmp_path / "bank")
    t = prompts.load_tasks([bank])[0]
    home = tmp_path / "home"
    b = fake_backend(home, ["ok"], monkeypatch)
    late = lambda: t["as_of_ts"] + 13 * 3600
    br = BatchRunner(b, "b1", root=tmp_path / "runs", sleep=lambda s: None, say=lambda s: None, max_age_h=12, clock=late)
    out = br.run([t])
    assert out["outcomes"] == {"stale_as_of": 1} and out["runs_used"] == 0 and not (home / "calls.jsonl").exists()
    st = RunDir(tmp_path / "runs" / "b1", t).read_status()
    assert st["state"] == "refused" and st["as_of_lag_s"] == 13 * 3600 and st["max_age_h"] == 12
    # flag instead: the run happens and the record says how old its as_of was
    br = BatchRunner(b, "b2", root=tmp_path / "runs", sleep=lambda s: None, say=lambda s: None, max_age_h=12, clock=late,
                     stale="flag")
    assert br.run([t])["outcomes"] == {"valid": 1}
    setup = json.loads(RunDir(tmp_path / "runs" / "b2", t).record.read_text(encoding="utf-8"))["log"]["tool_calls"][0]["input"]
    assert setup["as_of_lag_s"] == 13 * 3600 and setup["as_of_stale"] is True and setup["stale_policy"] == "flag"
    # within the limit nothing changes; the default limit is 12 h
    assert batch.DEFAULT_MAX_AGE_H is None or batch.DEFAULT_MAX_AGE_H["forecast"] == 12  # the conftest switches it off
    br = BatchRunner(b, "b3", root=tmp_path / "runs", sleep=lambda s: None, say=lambda s: None, max_age_h=12,
                     clock=lambda: t["as_of_ts"] + 600)
    assert br.run([t])["outcomes"] == {"valid": 1}


def test_cli_has_the_age_options():
    import argparse
    ap = argparse.ArgumentParser()
    frontier.add_common(ap)
    a = ap.parse_args(["--batch", "x", "--tasks", "y", "--max-age-h", "0", "--stale", "flag"])
    assert a.max_age_h == 0 and a.stale == "flag"


# ---------------------------------------------------------------- 5. deny list v0.3

@pytest.mark.parametrize("url,hit", [
    ("https://kalshidata.com/m/x", "kalshidata.com"), ("https://www.oddpool.com/", "oddpool.com"),
    ("https://predictionhunt.com/x", "predictionhunt.com"), ("https://polymarketanalytics.com/", "polymarketanalytics.com"),
    ("https://electionbettingodds.com/", "electionbettingodds.com"), ("https://futuresearch.ai/screwworm", "futuresearch.ai"),
    ("https://kalshi-com.translate.goog/markets/x?_x_tr_sl=auto", "kalshi.com"), ("https://r.jina.ai/kalshi.com", "kalshi.com"),
    ("https://www.metaculus.com/q/1", None), ("https://www.reuters.com/a", None), ("https://news-com.translate.goog/a", None)])
def test_forecast_mode_denies_live_price_sites(url, hit):
    assert denylist.denied_by(url, "forecast") == hit
    assert load_deny_list().match(url, "forecast") == hit         # the scanner's answer is the runner's
    assert denylist.load()["version"] == "denied-domains-v0.3"


def test_denied_modes_still_deny_aggregators_and_proxies():
    for url in ("https://www.metaculus.com/q/1", "https://r.jina.ai/https://futuresearch.ai/x", "https://oddpool-com.translate.goog/"):
        assert denylist.denied_by(url, "hidden_price") and load_deny_list().match(url, "hidden_price")


# ---------------------------------------------------------------- 6. odds with a surname only; percent questions

VANCE = key_terms("Will JD Vance announce a run for the 2028 Republican presidential nomination?")


@pytest.mark.parametrize("text,cls", [
    ("Vance's odds of entering stand at 66%.", "odds_pattern"),
    ("On Kalshi, Vance trades at 41%.", "odds_pattern"),
    ("Latest: Vance 73%.", "near_target"),
])
def test_surname_odds_flag(text, cls):
    hits, _ = scan_text(text, VANCE, target=0.73)
    assert cls in {h["class"] for h in hits}, hits


@pytest.mark.parametrize("text", [
    "Vance won 73% of the vote in his county.",                   # a share of people
    "Vance said 55% of voters back the plan.",                    # not near the price, no odds word
    "Vance spoke for 73 minutes; the probability of rain is 20%.",  # weak odds word, one term, far from the price
    "In Ohio, the governor polled 74% while Vance was abroad.",   # the number is next to another name
])
def test_surname_false_positives(text):
    hits, _ = scan_text(text, VANCE, target=0.30)
    assert not hits, hits


def test_percent_questions_need_a_betting_word():
    terms = key_terms("Will US GDP growth in 2026 be above 2.3%?")
    text = "GDP growth probabilities: 2.1% in the previous survey, between 2.5 and 3.9 percent this year."
    hits, sup = scan_text(text, terms, target=0.40, family={"B2.0": 0.025}, pct_question=True)
    assert not hits and {s["why"] for s in sup} <= {"percent question", "quantity"}
    hits, _ = scan_text("Kalshi traders give GDP growth above 2.3% a 41% chance.", terms, target=0.40, pct_question=True)
    assert "near_target" in {h["class"] for h in hits}
    assert leak.percent_question("Will CPI inflation exceed 3%?") and not leak.percent_question("Will Vance run?")


def test_self_reported_price_flags_and_notes_go_to_hand_check(tmp_path):
    from test_leak import record, run_of, target
    rec_ = record()
    rec_["notes"] = "A search result showed Kalshi odds; not used."
    rec_["log"] = {"tool_calls": [{"tool": "runner:agent_report", "input": {"agent_reported_price": 0.04,
                                                                           "notes_market_mention": "Kalshi"}}]}
    r = leak.scan_run(run_of(tmp_path, [], rec=rec_), target(), load_deny_list())
    assert r["flag"] and r["reasons"] == ["self_reported"] and r["hand_check"] == ["notes mention 'Kalshi'"]


def test_finalise_keeps_what_the_agent_reported(tmp_path):
    bank = make_bank(tmp_path / "bank")
    t = [x for x in prompts.load_tasks([bank]) if x["mode"] == "hidden_price"][0]
    raw = {"log": {"market_price_seen": 0.04}, "notes": "the Polymarket page was in a search result"}
    rec_, notes = prompts.finalise(raw, t, runner_id="r", model="m", setup={}, tool_log=[], retrieval_log=[],
                                   transcript_path="x", started_at="2026-12-12T06:00:00Z", finished_at="2026-12-12T06:01:00Z")
    rep = [c for c in rec_["log"]["tool_calls"] if c["tool"] == "runner:agent_report"][0]["input"]
    assert rec_["log"]["market_price_seen"] is None and rep == {"agent_reported_price": 0.04, "notes_market_mention": "Polymarket"}


# ---------------------------------------------------------------- 7. one unexpected exception does not end the batch

def test_runner_error_is_stored_and_the_batch_goes_on(tmp_path, monkeypatch):
    bank = make_bank(tmp_path / "bank")
    ts = prompts.load_tasks([bank])
    b = fake_backend(tmp_path / "home", ["ok"], monkeypatch)
    br = BatchRunner(b, "b1", root=tmp_path / "runs", sleep=lambda s: None, say=lambda s: None)
    real = br._one
    monkeypatch.setattr(br, "_one", lambda task: (_ for _ in ()).throw(AttributeError("boom")) if task is ts[1] else real(task))
    out = br.run(ts)
    assert out["outcomes"] == {"runner_error": 1, "valid": len(ts) - 1}
    st = RunDir(tmp_path / "runs" / "b1", ts[1]).read_status()
    assert st["outcome"] == "runner_error" and "AttributeError: boom" in st["traceback"]
    br = BatchRunner(b, "b2", root=tmp_path / "runs", sleep=lambda s: None, say=lambda s: None)
    monkeypatch.setattr(br, "_one", lambda task: (_ for _ in ()).throw(KeyError("x")))
    with pytest.raises(Stop) as e:
        br.run(ts)
    assert e.value.code == 6
