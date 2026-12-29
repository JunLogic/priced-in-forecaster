"""D-92.1: B's news_search and base_rate come from the runner's own MCP server, and L1 reads the runner's log of them."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from implied.method import l1, provenance
from implied.method.runners import arms, local_tools, prompts
from implied.method.runners.frontier import SRC, ClaudeBackend
from implied.method.runners.local import LocalBackend
from implied.method.runners.local_tools import NewsSearch
from implied.method.runners.tool_server import ToolServer, mcp_config
from implied.method.runners.transcript import parse_run
from runner_helpers import fake_backend, make_bank

AS_OF = "2026-12-12T08:21:47Z"
HITS = [{"url": "https://news.example.com/a", "title": "Vote\u2028moves \u0085on", "snippet": "Vote moves on (first seen 11 Dec)"},
        {"url": "https://kalshi.com/markets/x", "title": "Odds", "snippet": "Odds"}]
NEWS, RATE = "mcp__method__news_search", "mcp__method__base_rate"


def run_file(tmp_path, mode="hidden_price", **kw) -> dict:
    return {"mode": mode, "as_of": AS_OF, "event_ticker": "KXA-1", "denied_events": ["KXA-1"],
            "tools_log_path": str(tmp_path / "runner_tools.jsonl"), **kw}


def server(tmp_path, mode="hidden_price", seen=None, **kw) -> ToolServer:
    def search(q, as_of=None):
        (seen if seen is not None else []).append((q, as_of))
        return HITS
    return ToolServer(run_file(tmp_path, mode, **kw), search=search)


def ask(s: ToolServer, method: str, params=None, id=1):
    return s.handle({"jsonrpc": "2.0", "id": id, "method": method, "params": params or {}})


def call(s, name, args, tid=None):
    r = ask(s, "tools/call", {"name": name, "arguments": args, **({"_meta": {"claudecode/toolUseId": tid}} if tid else {})})["result"]
    return r["content"][0]["text"], r["isError"]


def rows(tmp_path) -> list:
    p = tmp_path / "runner_tools.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x] if p.exists() else []


# ------------------------------------------------------------------ the server
@pytest.mark.parametrize("mode", ["hidden_price", "stale_anchor", "forecast"])
def test_b_gets_g0s_tools_word_for_word(tmp_path, mode):
    b = {t["name"]: (t["description"], t["inputSchema"]) for t in ask(server(tmp_path, mode), "tools/list")["result"]["tools"]}
    g0 = LocalBackend("tiny", "http://127.0.0.1:1", api="ollama", tool_api="native", search=NewsSearch())
    f = [t["function"] for t in g0._specs(mode)]
    assert b == {x["name"]: (x["description"], x["parameters"]) for x in f if x["name"] in provenance.RUNNER_TOOLS}
    assert set(b) == {"news_search", "base_rate", "update_sizes"}


def test_the_runner_sets_as_of_and_the_model_cannot_move_it(tmp_path):
    seen = []
    s = server(tmp_path, seen=seen)
    assert not call(s, "news_search", {"query": "fed vote"})[1]
    assert not call(s, "news_search", {"query": "fed vote", "as_of": "2026-12-12T08:21:47+00:00"})[1]  # the run's own: fine
    assert seen == [("fed vote", AS_OF)] * 2
    for other in ("2026-12-18T00:00:00Z", "2026-12-01T00:00:00Z", "tomorrow"):
        text, bad = call(s, "news_search", {"query": "fed vote", "as_of": other})
        assert bad and text.startswith("error:"), other
        assert call(s, "base_rate", {"question": "q", "horizon_days": 3, "as_of": other})[1]
    assert len(seen) == 2                        # no search ran


def test_the_answer_is_g0s_and_drops_denied_hosts(tmp_path):
    text, bad = call(server(tmp_path), "news_search", {"query": "vote"})
    assert not bad and text == local_tools.answer_news(HITS, "hidden_price")
    assert text.startswith("Links: ") and "news.example.com" in text and "kalshi.com" not in text


def test_base_rate_uses_the_runs_own_event_and_refuses_open_price(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(local_tools, "query", lambda *a: seen.update(a=a) or {"p0": 0.2, "n": 40, "n_yes": 8, "query_hash": "h"})
    s = server(tmp_path)
    text, bad = call(s, "base_rate", {"question": "will x", "horizon_days": 30})
    assert not bad and json.loads(text)["n"] == 40
    assert seen["a"][5] == ["KXA-1"] and seen["a"][6] == AS_OF
    text, bad = call(s, "base_rate", {"question": "will x", "horizon_days": 30, "open_price": 0.4})
    assert bad and "refused" in text


@pytest.mark.parametrize("name, args", [("shell", {}), ("news_search", {}), ("news_search", {"query": "x", "k": 50}),
                                        ("base_rate", {"question": "x"}), ("base_rate", {"question": "x", "horizon_days": "soon"}),
                                        ("base_rate", {"question": "x", "horizon_days": 3, "exclude_event": "E"})])
def test_a_bad_call_is_an_error_answer_and_is_logged(tmp_path, name, args):
    s = server(tmp_path)
    text, bad = call(s, name, args)
    assert bad and "error" in text
    assert [(r["tool"], r["is_error"], r["result"]) for r in rows(tmp_path)] == [(name, True, text)]


def test_a_search_that_raises_does_not_end_the_server(tmp_path):
    def broken(q, as_of=None):
        raise ZeroDivisionError("index")
    s = ToolServer(run_file(tmp_path), search=broken)
    assert call(s, "news_search", {"query": "x"}) == ("error: ZeroDivisionError: index", True)
    assert ToolServer(run_file(tmp_path)).run("news_search", {"query": "x"}) == ("error: this run has no news search", True)


def test_every_call_is_logged_before_it_is_answered(tmp_path):
    s = server(tmp_path)
    ask(s, "initialize", {"protocolVersion": "2025-03-26", "clientInfo": {"name": "c"}})
    ask(s, "tools/list")
    text, _ = call(s, "news_search", {"query": "vote"}, tid="toolu_1")
    log = rows(tmp_path)
    assert [r["event"] for r in log] == ["start", "listed", "call"]
    assert (log[2]["tool"], log[2]["input"], log[2]["result"], log[2]["tool_use_id"]) == ("news_search", {"query": "vote"}, text, "toolu_1")


def test_the_protocol_over_real_pipes(tmp_path):
    """The command of ``mcp_config`` as a process: one JSON line per request, nothing else on standard output."""
    rf = tmp_path / "kalshi_run.json"
    rf.write_text(json.dumps(run_file(tmp_path)), encoding="utf-8")
    cfg = mcp_config(sys.executable, SRC, rf)["mcpServers"]["method"]
    msgs = [{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"}, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"}, {"jsonrpc": "2.0", "id": 3, "method": "resources/list"},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "news_search", "arguments": {"query": "x"}}}]
    data = "\n".join(json.dumps(m) for m in msgs) + "\n\nnot json\n"
    p = subprocess.run([cfg["command"], *cfg["args"]], input=data.encode(), capture_output=True, timeout=60,
                       env={**os.environ, **cfg["env"]}, cwd=tmp_path)
    out = [json.loads(x) for x in p.stdout.decode("ascii").splitlines()]
    assert p.returncode == 0 and [m.get("id") for m in out] == [0, 1, 2, 3, 4, None], p.stderr[-500:]
    assert out[0]["result"]["protocolVersion"] == "2025-06-18" and len(out[1]["result"]["tools"]) == 3
    assert out[3]["error"]["code"] == -32601 and out[5]["error"]["code"] == -32700
    assert "no news search" in out[4]["result"]["content"][0]["text"]


def test_serve_never_puts_a_line_separator_inside_a_message(tmp_path):
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "news_search", "arguments": {"query": "v"}}}
    out = io.BytesIO()
    server(tmp_path).serve(io.BytesIO(json.dumps(msg).encode() + b"\n"), out)
    assert len(out.getvalue().decode("utf-8").splitlines()) == 1
    assert "\u2028" in json.loads(out.getvalue())["result"]["content"][0]["text"] or "\\u2028" in out.getvalue().decode()


def test_half_an_emoji_gets_a_reply_and_a_log_row(tmp_path):
    s = ToolServer(run_file(tmp_path), search=lambda q, as_of=None: [])
    text, bad = call(s, "news_search", {"query": "x \ud83d y"})
    assert not bad and rows(tmp_path)[-1]["input"] == {"query": "x ? y"}


# ------------------------------------------------------------------ the log is what L1 reads
def _folder(tmp_path, uses, log) -> Path:
    """``uses``: (id, tool, input, the answer the transcript shows)."""
    ev = []
    for tid, tool, inp, ans in uses:
        ev += [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": tid, "name": tool, "input": inp}]}},
               {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": tid, "content": ans}]}}]
    (tmp_path / "transcript.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev), encoding="utf-8")
    if log is not None:
        (tmp_path / "runner_tools.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log), encoding="utf-8")
    return tmp_path


def _row(tool, inp, result, tid=None, bad=False):
    return {"event": "call", "tool": tool, "input": inp, "result": result, "is_error": bad, "tool_use_id": tid}


def _listed(folder):
    return [r["url"] for r in parse_run(folder).retrieval_log("hidden_price")]


REAL = 'Links: [{"title": "A", "url": "https://real.example.com/a"}]\n\n- A'
FAKE = 'Links: [{"title": "A", "url": "https://invented.example.com/a"}]\n\n- A'


def test_pages_count_only_when_the_log_and_the_transcript_agree(tmp_path):
    row = _row("news_search", {"query": "x"}, REAL, "t1")
    assert _listed(_folder(tmp_path, [("t1", NEWS, {"query": "x"}, REAL)], [row])) == ["https://real.example.com/a"]
    for seen, log in ((FAKE, REAL), (REAL, FAKE)):               # either file changed (RR6-M2): the call backs nothing
        d = _folder(tmp_path, [("t1", NEWS, {"query": "x"}, seen)], [_row("news_search", {"query": "x"}, log, "t1")])
        assert _listed(d) == [] and parse_run(d).calls[0]["log_mismatch"] is True


def test_a_call_the_runner_did_not_log_lists_nothing(tmp_path):
    for log in (None, [], [_row("news_search", {"query": "other"}, REAL, "t9")], [_row("base_rate", {"query": "x"}, REAL)]):
        assert _listed(_folder(tmp_path, [("t1", NEWS, {"query": "x"}, FAKE)], log)) == [], log


def test_a_failed_call_lists_nothing_and_one_row_backs_one_call(tmp_path):
    d = _folder(tmp_path, [("t1", NEWS, {"query": "x"}, REAL)], [_row("news_search", {"query": "x"}, REAL, "t1", bad=True)])
    assert _listed(d) == []
    d = _folder(tmp_path, [("t1", NEWS, {"query": "x"}, REAL), ("t2", NEWS, {"query": "x"}, REAL)],
                [_row("news_search", {"query": "x"}, REAL)])     # no ids: matched by arguments, in order, once
    assert len(_listed(d)) == 1


def test_other_servers_and_names_are_not_the_runners_tools(tmp_path):
    for name in ("mcp__other__news_search", "mcp__method__shell", "news_searchx", "mcp__method__x__news_search"):
        assert provenance.runner_tool(name) is None
        assert _listed(_folder(tmp_path, [("t1", name, {"query": "x"}, FAKE)], [_row("news_search", {"query": "x"}, REAL, "t1")])) == []


def test_l1_knows_the_tools(tmp_path):
    assert l1.is_search(NEWS, {"query": "x"}) and not l1.is_search(RATE, {}) and provenance.is_base_rate_call(RATE)
    assert provenance.producing(RATE) and provenance.producing(NEWS)
    d = _folder(tmp_path, [("t1", RATE, {"question": "x"}, '{"n": 999}')], [_row("base_rate", {"question": "x"}, '{"n": 40}', "t1")])
    assert provenance.tool_outputs_for_run(d) == []              # an invented n in either file backs nothing
    d = _folder(tmp_path, [("t1", RATE, {"question": "x"}, '{"n": 40}')], [_row("base_rate", {"question": "x"}, '{"n": 40}', "t1")])
    assert provenance.tool_outputs_for_run(d) == [provenance.BR_TAG + '{"n": 40}']
    assert provenance.tool_outputs_for_run(_folder(tmp_path, [("t1", RATE, {"question": "x"}, '{"n": 999}')], [])) == []


# ------------------------------------------------------------------ the runner
def test_the_batch_records_the_servers_answers_and_fails_closed_without_the_server(tmp_path, monkeypatch):
    from implied.method.runners.batch import BatchRunner
    monkeypatch.setattr("implied.method.runners.batch.DEFAULT_MAX_AGE_H", None)
    task = prompts.load_tasks([make_bank(tmp_path / "bank" / "B")])[:1]
    out = {}
    for name, steps in (("with", ["ok"]), ("without", ["no_server"] * 2), ("once", ["no_server", "ok"])):
        b = fake_backend(tmp_path / name, steps, monkeypatch)
        r = BatchRunner(b, name, root=tmp_path / "runs", max_runs=4, sleep=lambda s: None, say=lambda s: None)
        out[name] = r.run(task)
    assert out["with"]["outcomes"] == {"valid": 1} and out["without"]["outcomes"] == {"no_record": 1}
    assert out["once"]["outcomes"] == {"valid": 1}               # RR6-S1: a machine fault is repeated once, never a failed record
    assert not (tmp_path / "runs" / "without" / "records.jsonl").exists()
    res = [json.loads(x) for x in (tmp_path / "runs" / "without" / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(x["status"] == "error" and "tool server" in x["error"] for x in res if x["kind"] == "result")


def _batch(tmp_path, monkeypatch, steps, n, cap, name="b", resume=False):
    from implied.method.runners.batch import BatchRunner
    monkeypatch.setattr("implied.method.runners.batch.DEFAULT_MAX_AGE_H", None)
    bank = tmp_path / "bank" / "B"
    ts = prompts.load_tasks([bank if bank.exists() else make_bank(bank)])[:n]
    b = fake_backend(tmp_path / name, steps, monkeypatch)
    return BatchRunner(b, name, root=tmp_path / "runs", max_runs=cap, sleep=lambda s: None, say=lambda s: None, repair=False, resume=resume), ts


def test_a_fault_never_takes_the_run_of_a_waiting_task(tmp_path, monkeypatch):          # RR7-S1
    r, ts = _batch(tmp_path, monkeypatch, ["no_server", "ok"], 2, 2, "full")
    assert r.run(ts)["outcomes"] == {"no_record": 1, "valid": 1} and r.used == 2         # no spare run: the batch still ends
    r, ts = _batch(tmp_path, monkeypatch, ["ok", "no_server"], 2, 2, "last")
    assert r.run(ts)["outcomes"] == {"no_record": 1, "valid": 1} and r.used == 2         # the fault is in the last task
    r, ts = _batch(tmp_path, monkeypatch, ["no_server", "ok"], 2, 3, "spare")
    assert r.run(ts)["outcomes"] == {"valid": 2} and r.used == 3
    r, ts = _batch(tmp_path, monkeypatch, ["no_server"] * 6, 3, 4, "many")               # one spare run, three faults
    assert r.run(ts)["outcomes"] == {"no_record": 3} and r.used == 4


def test_a_cap_below_the_tasks_still_stops_and_can_go_on(tmp_path, monkeypatch):
    from implied.method.runners.batch import Stop
    r, ts = _batch(tmp_path, monkeypatch, ["no_server", "ok"], 2, 1)
    with pytest.raises(Stop) as e:
        r.run(ts)
    assert e.value.code == 5
    r, ts = _batch(tmp_path, monkeypatch, ["no_server", "ok"], 2, 9, resume=True)
    assert r.run(ts)["outcomes"] == {"valid": 2}


def test_the_answer_of_a_run_without_tools_is_not_read_again(tmp_path, monkeypatch):     # RR7-N5
    r, ts = _batch(tmp_path, monkeypatch, ["no_server", "no_record"], 1, 4)
    assert r.run(ts)["outcomes"] == {"no_record": 1} and r.used == 2


def test_half_an_emoji_in_a_call_does_not_lose_the_record(tmp_path, monkeypatch):        # RR7-N2
    r, ts = _batch(tmp_path, monkeypatch, ["ok"], 1, 2)
    logs = r.b.logs

    def odd(rd):
        tools, pages, last = logs(rd)
        return tools + [{**tools[0], "n": 9, "input": {"query": "x \ud83d y"}}], pages, last
    monkeypatch.setattr(r.b, "logs", odd)
    assert r.run(ts)["outcomes"] == {"valid": 1}


def test_a_changed_log_is_counted_in_the_status(tmp_path, monkeypatch):                  # RR7-N3
    from implied.method.runners.batch import RunDir
    for step, n in (("ok", 0), ("changed_log", 1)):
        r, ts = _batch(tmp_path, monkeypatch, [step], 1, 2, step)
        s = r.run(ts)
        assert RunDir(r.dir, ts[0]).read_status()["log_mismatches"] == n and s["rates"]["log_mismatch_rate"] == n


def test_the_prompt_names_the_tools_and_forbids_shell_constructs(tmp_path):
    t = prompts.load_tasks([make_bank(tmp_path / "bank" / "B")])[0]
    for arm in ("comparison", "live"):
        text = ClaudeBackend("sonnet", arm=arm).tools_section(t)
        assert NEWS in text and RATE in text and "run-tool" not in text
        assert "No shell loops, no shell variables, no pipes" in text
    assert "WebSearch and WebFetch for news" in text            # B-live keeps the live web


def test_both_arms_are_told_the_snapshots_real_coverage(tmp_path, monkeypatch):
    from implied.news import snapshot
    p = tmp_path / "snapshot.json"
    p.write_text(json.dumps({"covered_from": "2026-11-30T00:00:00Z", "covered_until": "2026-12-17T11:30:00Z"}), encoding="utf-8")
    monkeypatch.setattr(snapshot, "meta_path", lambda sid, root=None: p)
    ref = {"id": "refresh-x", "sha256": "0" * 64}
    b = ClaudeBackend("sonnet", snapshot_ref=ref)
    g0 = LocalBackend("tiny", "http://127.0.0.1:1", api="ollama", tool_api="native", search=NewsSearch(), snapshot_ref=ref)
    spec = next(x["function"] for x in g0._specs("forecast") if x["function"]["name"] == "news_search")
    t = prompts.load_tasks([make_bank(tmp_path / "bank" / "B")])[0]
    s = ToolServer(run_file(tmp_path, "forecast", **b.run_file_extra()), search=lambda q, as_of=None: [])
    for text in (b.tools_section(t), g0._native_section(t), spec["description"], s.specs()[0]["description"] + s.specs()[1]["description"]):
        assert "2026-12-17T11:30:00Z" in text
    assert local_tools.news_coverage() == local_tools.NEWS_COVERAGE


def test_arms_offers_them_only_through_the_server():
    assert arms.FRONTIER["news_search"] == ("mcp", (NEWS,)) and arms.FRONTIER["base_rate"] == ("mcp", (RATE,))
