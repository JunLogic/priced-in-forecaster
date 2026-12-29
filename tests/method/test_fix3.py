"""method-fix3 (Prompt 68, D-88): the REV3 review's FX2-S1..S4 and G0-S1..S3, and D-88.1..D-88.5.

Scorer = runner L1 (S1), no n <= 1 loophole (S2), snippet-only sources, per-mode age limits, the runner-filled base-rate
block (D-88.2/.5), equal tools for G0 and B (D-88.1), a research step before a stale_anchor record (D-88.3).
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from implied.method import l1, scoring
from implied.method.schema import record_from_dict

from m4_helpers import loose_targets, rec, tgt  # noqa: F401

FIX = Path(__file__).parent / "fixtures"
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def runner_made(r, batch, task, calls=("base_rate",), pages=()):
    """A ForecastRecord as a runner leaves it, with its run folder (tool_log.jsonl) under ``batch``."""
    d = r.model_dump(mode="json")
    d["log"]["tool_calls"] = [{"tool": "runner:setup", "input": {}}] + [{"tool": t, "input": {}} for t in calls]
    d["log"]["retrieval_log"] = [{"url": u, "retrieved_at": "2026-12-01T00:00:00Z", "via": "WebFetch", "status": "ok"}
                                 for u in pages]
    d["log"]["transcript_path"] = f"{batch.name}/{task}/transcript.jsonl"
    return record_from_dict(d)


def write_run(batch, task, results, outcome="valid", tool="kalshi_tool"):
    d = batch / task
    d.mkdir(parents=True, exist_ok=True)
    (d / "tool_log.jsonl").write_text("".join(json.dumps({"tool": tool, "input": {}, "result": x}) + "\n"
                                              for x in results), encoding="utf-8")
    (d / "status.json").write_text(json.dumps({"state": "done", "outcome": outcome, "task_id": task, "mode": "hidden_price"}),
                                   encoding="utf-8")


# ---------------------------------------------------------------- S1: the scorer's L1 is the runner's L1

def test_scorer_l1_recheck_reads_the_runs_tool_outputs(tmp_path):
    b = tmp_path / "b1"
    b.mkdir()
    (b / "batch.json").write_text(json.dumps({"config": {"runner_id": "frontier-sonnet"}}), encoding="utf-8")
    pages = ("https://a.example.org/x",)
    good, bad = rec("T0", 0.3), rec("T1", 0.4)
    for r in (good, bad):
        r.base_rate.source, r.base_rate.n = "resolved reference class", 40
    good, bad = runner_made(good, b, "T0", pages=pages), runner_made(bad, b, "T1", pages=pages)
    from implied.method.signals.base_rate import query_hash
    q = {"as_of": good.as_of, "exclude_events": [good.question.event_ticker] if good.question.event_ticker else []}
    for r in (good, bad):
        r.base_rate.tool = {"n": 40, "k": 8, "rate": 0.2, "query_hash": query_hash(q)}
    write_run(b, "T0", [json.dumps({"n": 40, "n_yes": 8, "p0": 0.2, "query": q, "query_hash": query_hash(q)})], tool="base_rate")
    write_run(b, "T1", ['{"n": 12}'])                                   # the record's n = 40 is in no output: typed
    targets = scoring.TargetIndex([tgt("T0", 0.3, "E0"), tgt("T1", 0.4, "E1")])
    # the runner's view of the same records (check --runs = what the runner does)
    items = [r.model_dump(mode="json") for r in (good, bad)]
    runner = l1.check_records(items, outputs=l1.outputs_for_batch(b, items))
    runner_fail = {x["record_id"] for x in runner["records"] if not x["pass"]}
    assert runner_fail == {bad.record_id}
    out = scoring.score([good, bad], targets, "hidden_price", allow_unscanned=True, now=NOW,
                        batches=scoring.load_batches([b]))
    layer = out["arms"]["frontier-sonnet"]["hidden_price"]
    assert scoring.l1_failures([good, bad], scoring.load_batches([b])) == runner_fail
    assert layer["coverage"]["n_l1_fail"] == 1 and layer["slices"]["l1_pass_only"]["n_records"] == 1
    assert "tool outputs" in out["l1_recheck"]
    # without --batches the slice is labelled unverified and the count check does not run
    out = scoring.score([good, bad], targets, "hidden_price", allow_unscanned=True, now=NOW)
    assert "NOT compared" in out["l1_recheck"]
    assert "l1_pass_only" not in out["arms"]["frontier-sonnet"]["hidden_price"]["slices"]


@pytest.mark.parametrize("tool", ["Bash", "python_calc"])
def test_scorer_and_runner_agree_on_stored_fixture_records(tmp_path, tool):
    batch = tmp_path / 'batch'
    batch.mkdir()
    (batch / 'batch.json').write_text('{"config":{"runner_id":"fixture"}}', encoding='utf-8')
    rows = [runner_made(rec(f'FIXTURE-{i}', 0.3), batch, f'FIXTURE-{i}', calls=(tool,)) for i in range(2)]
    for i in range(2):
        write_run(batch, f'FIXTURE-{i}', [f'fixture count {10 + i}'], tool=tool)
    path = batch / 'records.jsonl'
    path.write_text(''.join(row.model_dump_json() + '\n' for row in rows), encoding='utf-8')
    items = [o for _, o in l1.iter_jsonl(path)]
    runner = l1.check_records(items, outputs=l1.outputs_for_batch(batch, items))
    runner_fail = {x["record_id"] for x in runner["records"] if not x["pass"]}
    records, _ = scoring.load_records([path])
    assert scoring.l1_failures(records, scoring.load_batches([batch])) == runner_fail
    assert runner_fail == {row.record_id for row in rows}


# ---------------------------------------------------------------- S2 + D-88.4: provenance, snippets, age limits

def _fx(name="fx01_forecast_base_rate"):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


def _made(d, pages=(), listed=(), calls=("kalshi_tool",)):
    d["log"]["tool_calls"] = [{"tool": "runner:setup", "input": {}}] + [{"tool": t, "input": {}} for t in calls]
    d["log"]["retrieval_log"] = (
        [{"url": u, "retrieved_at": "2026-11-20T00:10:00Z", "via": "WebFetch", "status": "ok"} for u in pages]
        + [{"url": u, "retrieved_at": "2026-11-20T00:10:00Z", "via": "WebSearch", "status": "listed"} for u in listed])
    return d


ALL = ("https://data.example.org/reference-class", "https://www.example.com/a", "https://example.org/b")


def _l1(d, outputs):
    return l1.check_records([d], outputs={d["record_id"]: outputs})


def test_n_of_one_no_longer_passes_provenance_outside_the_anchor_prior():
    d = _made(_fx(), pages=ALL)
    d["base_rate"]["n"] = 1                                  # FX2-S2: KXPHXHOME wrote n = 1, p0 = 0.06
    rep = _l1(d, ["nothing with that count"])["records"][0]
    assert not rep["checks"]["base_rate_provenance"]["ok"]


def test_the_anchor_prior_exemption_needs_the_anchor_price():
    d = _fx("fx04_stale_anchor_h1")
    _made(d, pages=[e["source_url"] for e in d["evidence"]])
    d["base_rate"].update(source="task anchor", n=1)
    assert l1.is_anchor_prior(l1.ForecastRecord.model_validate(d)) == (abs(d["base_rate"]["p0"] - d["log"]["anchor_price"]) < 1e-6)
    d["base_rate"]["p0"] = d["log"]["anchor_price"]
    assert l1.is_anchor_prior(l1.ForecastRecord.model_validate(d))
    d["base_rate"]["p0"] = min(0.99, d["log"]["anchor_price"] + 0.1)   # "task anchor" with another p0: not the anchor prior
    assert not l1.is_anchor_prior(l1.ForecastRecord.model_validate(d))


def test_a_page_seen_only_in_search_results_is_flagged_snippet_only():
    d = _made(_fx(), pages=ALL[:2], listed=ALL[2:])
    rep = _l1(d, ["of the 40 cases, 7 happened"])
    r = rep["records"][0]
    assert r["checks"]["sources_retrieved"]["ok"]               # listed counts as retrieved (snippet level)
    cited_b = [e["id"] for e in d["evidence"] if e["enabled"] and "example.org/b" in e["source_url"]]
    assert r["snippet_only"] == cited_b and cited_b
    assert any(w["check"] == "snippet_only" for w in r["warnings"])
    assert rep["summary"]["snippet_only"]["n_records"] == 1 and rep["summary"]["snippet_only"]["rate"] == 1.0
    # opened as well: not snippet-only
    d = _made(_fx(), pages=ALL, listed=ALL[2:])
    assert _l1(d, ["of the 40 cases, 7 happened"])["records"][0]["snippet_only"] == []


def test_age_limit_is_two_hours_for_the_price_modes_and_twelve_elsewhere(tmp_path, monkeypatch):
    from implied.method.runners import batch
    from runner_helpers import fake_backend
    monkeypatch.setattr(batch, "DEFAULT_MAX_AGE_H", {"hidden_price": 2.0, "stale_anchor": 2.0, "forecast": 12.0})
    br = batch.BatchRunner(fake_backend(tmp_path / "h", ["ok"], monkeypatch), "b", root=tmp_path / "runs", say=lambda s: None)
    t0 = "2026-12-12T09:00:00Z"
    for mode, ok_at, stale_at in (("hidden_price", 1.9, 2.1), ("stale_anchor", 1.9, 2.1), ("forecast", 11.9, 12.1)):
        task = {"mode": mode, "as_of_ts": int(datetime(2026, 12, 12, 9, tzinfo=timezone.utc).timestamp())}
        for h, stale in ((ok_at, False), (stale_at, True)):
            at = datetime.fromtimestamp(task["as_of_ts"] + int(h * 3600), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            assert br.age(task, at)["as_of_stale"] is stale, (mode, h, t0)
    br = batch.BatchRunner(br.b, "b2", root=tmp_path / "runs", say=lambda s: None, max_age_h=24)   # override: all modes
    assert br.max_age_for("hidden_price") == br.max_age_for("forecast") == 24


# ---------------------------------------------------------------- S3 + D-88.2/.5: the runner fills the base-rate block

def _ans(p0, n, k, h, d=None, **kw):
    """A logged answer of the real base-rate tool call (fix3b F3-M3: tagged by texts_from_calls, query hashes to query_hash,
    as of the record's as_of, own event excluded)."""
    from implied.method.provenance import BR_TAG
    from implied.method.signals.base_rate import query_hash
    d = d or _fx()
    ev = (d.get("question") or {}).get("event_ticker")
    q = {"label": h, "as_of": d["as_of"], "exclude_events": [ev] if ev else []}
    return BR_TAG + json.dumps({"p0": p0, "n": n, "n_yes": k, "query": q, "query_hash": query_hash(q), **kw})


def test_runner_fills_the_block_from_the_nearest_logged_answer_and_l1_matches_it():
    from implied.method.provenance import fill_base_rate
    d = _made(_fx(), pages=ALL)
    d["base_rate"].update(p0=0.207, n=999)                                # the model typed n = 999
    texts = [_ans(0.6, 10, 6, "qa", d), _ans(0.21, 40, 8, "qb", d, ci95=[0.1, 0.35]), "unrelated page"]
    note = fill_base_rate(d, "forecast", texts)
    assert note["base_rate_filled"] and d["base_rate"]["n"] == 40 and d["base_rate"]["tool"]["n_model"] == 999
    assert d["base_rate"]["tool"]["query"]["label"] == "qb" and note["base_rate_p0_consistent"]
    r = _l1(d, texts)["records"][0]
    assert r["checks"]["base_rate_tool"]["ok"], r["checks"]["base_rate_tool"]
    # a block that no logged answer has (typed or edited) fails
    d["base_rate"]["tool"]["k"] = 9
    assert not _l1(d, texts)["records"][0]["checks"]["base_rate_tool"]["ok"]
    # p0 far from the tool's rate fails (P0_TOL = 0.005)
    d["base_rate"]["tool"]["k"] = 8
    d2 = json.loads(json.dumps(d))
    d2["base_rate"]["p0"] = 0.5
    c = _l1(d2, texts)["records"][0]["checks"]["base_rate_tool"]
    assert not c["ok"] and "within 0.005" in c["detail"]


def test_no_base_rate_answer_means_no_block_and_an_l1_failure():
    from implied.method.provenance import fill_base_rate
    d = _made(_fx(), pages=ALL)
    assert fill_base_rate(d, "forecast", ["of the 40 cases, 7 happened"])["base_rate_filled"] is False
    c = _l1(d, ["of the 40 cases, 7 happened"])["records"][0]["checks"]
    assert c["base_rate_provenance"]["ok"] and not c["base_rate_tool"]["ok"]     # D-88.2 reported as its own check


def test_stale_anchor_p0_is_the_anchor():
    d = _fx("fx04_stale_anchor_h1")
    _made(d, pages=[e["source_url"] for e in d["evidence"]], calls=("WebSearch",))
    assert _l1(d, [])["records"][0]["checks"]["base_rate_tool"]["ok"]
    d["base_rate"]["source"] = "my own judgement"
    assert not _l1(d, [])["records"][0]["checks"]["base_rate_tool"]["ok"]


# ---------------------------------------------------------------- D-88.3: a research step before a stale_anchor record

def test_stale_anchor_needs_a_search_before_the_record():
    d = _fx("fx04_stale_anchor_h1")
    _made(d, pages=[e["source_url"] for e in d["evidence"]], calls=("kalshi_tool",))
    assert not _l1(d, [])["records"][0]["checks"]["research_step"]["ok"]
    for calls in (("WebSearch",), ("news_search",)):
        _made(d, pages=[e["source_url"] for e in d["evidence"]], calls=calls)
        assert _l1(d, [])["records"][0]["checks"]["research_step"]["ok"]
    d["log"]["tool_calls"].append({"tool": "Bash", "input": {"command": "python -m implied.method run-tool news-search x"}})
    d["log"]["tool_calls"] = [c for c in d["log"]["tool_calls"] if c["tool"] != "news_search"]
    assert _l1(d, [])["records"][0]["checks"]["research_step"]["ok"]


def test_stale_anchor_score_reports_the_q_equals_anchor_rate_next_to_kl():
    targets = [tgt("T0", 0.3, "E0", mode="stale_anchor", anchor=0.25), tgt("T1", 0.4, "E1", mode="stale_anchor", anchor=0.5)]
    recs = [rec("T0", 0.25, mode="stale_anchor"), rec("T1", 0.45, mode="stale_anchor")]
    out = scoring.score(recs, scoring.TargetIndex(targets), "stale_anchor", allow_unscanned=True, now=NOW)
    qa = out["arms"]["frontier-sonnet"]["stale_anchor"]["primary"]["q_eq_anchor"]
    assert (qa["n"], qa["of"], qa["rate"]) == (1, 2, 0.5)
    assert "q = anchor 1/2" in scoring.to_markdown(out)


# ---------------------------------------------------------------- D-88.1: equal tools from one definition

def test_g0_and_b_have_identical_tools_in_the_comparison_arm():
    from implied.method.runners import arms
    from implied.method.runners.frontier import ClaudeBackend
    from implied.method.runners.local import LocalBackend
    b = ClaudeBackend("sonnet", exe=["claude"], python="C:/py/python.exe")
    from implied.method.runners.local_tools import NewsSearch
    g0 = LocalBackend("tiny", "http://127.0.0.1:1", api="ollama", tool_api="native", search=NewsSearch())
    assert b.offered_tools() == g0.offered_tools() == set(arms.tools_for("comparison"))
    for mode in ("hidden_price", "stale_anchor", "forecast"):
        assert g0.offered_tools(mode) == set(arms.SHARED_TOOLS)
    argv = b.argv("hidden_price")
    assert "WebSearch" not in argv[argv.index("--tools") + 1] and "WebFetch" not in " ".join(argv[argv.index("--allowedTools"):
                                                                                                argv.index("--disallowedTools")])
    assert b.runner_id == "frontier:sonnet"
    live = ClaudeBackend("sonnet", exe=["claude"], python="C:/py/python.exe", arm="live")
    assert live.runner_id == "frontier-live:sonnet" and {"web_search", "web_fetch"} <= live.offered_tools()
    assert "B-live" in live.record_note()["arm"] and "news_index" in b.record_note()


def test_run_tool_applies_the_run_files_as_of_and_own_event(tmp_path, monkeypatch, capsys):
    from implied.method.runners import agent_tools, local_tools
    seen = {}

    def fake(args, task, table=None):
        seen.update(args=args, task=task)
        return args, json.dumps({"p0": 0.2, "n": 40, "n_yes": 8, "query_hash": "h"}), False
    monkeypatch.setattr(local_tools, "base_rate_tool", fake)
    rf = tmp_path / "kalshi_run.json"
    rf.write_text(json.dumps({"mode": "hidden_price", "as_of": "2026-12-12T08:21:47Z", "event_ticker": "KXA-1",
                              "denied_events": ["KXA-1"]}), encoding="utf-8")
    monkeypatch.setenv("IMPLIED_METHOD_RUN_FILE", str(rf))
    assert agent_tools.main(["base-rate", "will x", "--horizon-days", "30"]) == 0
    assert seen["task"]["as_of"] == "2026-12-12T08:21:47Z" and seen["task"]["event_ticker"] == "KXA-1"
    assert '"query_hash": "h"' in capsys.readouterr().out
    assert agent_tools.main(["news-search", "x"]) == 2          # no news source in this run file


def test_pyguard_lets_run_tool_through_like_kalshi_tool():
    src = (Path(__file__).parents[2] / "src/implied/method/runners/pyguard/sitecustomize.py").read_text(encoding="utf-8")
    assert '_RUN_TOOL = ["-m", "implied.method", "run-tool"]' in src and "_args[:3] in (_TOOL, _RUN_TOOL)" in src


def test_bash_news_search_lists_its_hits_in_the_retrieval_log():
    from implied.method.runners.transcript import Transcript
    t = Transcript()
    t.feed(json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "a", "name": "Bash", "input": {
        "command": "python -m implied.method run-tool news-search fed"}}]}}))
    t.feed(json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "a", "content":
        'Links: [{"title": "Fed holds", "url": "https://news.example.com/fed"}]\n\n- Fed holds'}]}}))
    rows = t.retrieval_log("hidden_price")
    assert [(r["url"], r["status"]) for r in rows] == [("https://news.example.com/fed", "listed")]
