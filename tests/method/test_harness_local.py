"""Small-model mode (Prompt 75): ollama structured output, native news_search tool, one repair retry. Offline (a fake
ollama ``_chat``; no server, no model)."""

from __future__ import annotations

import json

from implied.method.harness import local, pack as P
from implied.method.harness.judge import JUDGEMENT_SCHEMA
from tests.method.test_harness import _ladder_snapshot


class FakeChat:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages, fmt=None, tools=None, think=False, num_predict=None):
        self.calls.append({"fmt": fmt, "tools": tools, "n": len(messages), "think": think, "messages": list(messages)})
        return self.replies.pop(0)


def _msg(content="", tool_calls=None, ev=100):
    m = {"role": "assistant", "content": content}
    if tool_calls:
        m["tool_calls"] = tool_calls
    return {"message": m, "eval_count": ev, "eval_duration": int(1e9), "prompt_eval_count": 500,
            "prompt_eval_duration": int(5e8), "total_duration": int(2e9), "load_duration": 0}


HIT = {"url": "https://news.example.org/cpi", "title": "CPI cools",
       "snippet": "CPI cools (news.example.org, first seen 2026-12-10T00:00:00Z)"}


def _run(monkeypatch, tmp_path, replies, **kw):
    snap = _ladder_snapshot()
    pk = P.build_pack(snap, ticker="KXTESTCPI-27JAN-T3.0", news="none")
    j = local.OllamaJudge(model="qwen3:8b", **kw)
    fake = FakeChat(replies)
    monkeypatch.setattr(j, "_chat", fake)
    monkeypatch.setattr(local, "ollama_ps", lambda host: [{"name": "qwen3:8b", "size": 7, "size_vram": 7}])
    monkeypatch.setattr("implied.method.runners.local_tools.NewsSearch.__call__", lambda self, q, as_of=None: [HIT])
    view = P.model_view(pk)
    out = tmp_path / "run"
    out.mkdir()
    jj, res, meta = local.run_local_judgement(j, pk, view, out, "2026-12-17T18:20:00Z")
    return pk, jj, res, meta, fake, out


def test_tool_round_then_structured_answer(monkeypatch, tmp_path):
    final = {"items": [{"id": "m1", "use": True, "accept_default": True, "log_lr": 0, "reason": "ladder"}],
             "web_items": [{"claim": "CPI cools", "source_url": HIT["url"], "published_at": "2026-12-10T00:00:00Z",
                            "log_lr": -0.1, "reason": "softer"}], "summary": "s"}
    tc = [{"function": {"name": "news_search", "arguments": {"query": "test cpi"}}}]
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [_msg(tool_calls=tc), _msg(json.dumps(final))])
    assert fake.calls[0]["tools"] and fake.calls[0]["fmt"] is None
    assert fake.calls[1]["fmt"] == JUDGEMENT_SCHEMA
    assert res["valid"], res["failed"]
    w1 = next(e for e in res["record"]["evidence"] if e["id"] == "w1")
    assert w1["enabled"]  # its URL came from this run's own tool call
    assert meta["tool_calls_made"] == 1 and meta["tok_per_s"] == 100.0 and not meta["repaired"]
    assert res["record"]["log"]["model"] == "ollama:qwen3:8b"
    assert (out / "transcript.jsonl").exists()


def test_one_repair_retry_on_schema_failure(monkeypatch, tmp_path):
    good = {"items": [{"id": "m1", "use": True, "accept_default": True, "log_lr": 0, "reason": "ok"}], "summary": "s"}
    bad = {"items": [{"id": "zz", "use": True, "accept_default": True, "log_lr": 0, "reason": "?"}], "summary": "s"}
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [_msg("no tools"), _msg(json.dumps(bad)),
                                                                _msg(json.dumps(good))])
    assert meta["repaired"] and meta["schema_errors_first"] and not meta["schema_errors_final"]
    assert res["valid"]


def test_second_schema_failure_gives_an_invalid_record(monkeypatch, tmp_path):
    bad = {"items": [{"id": "zz", "use": True, "accept_default": True, "log_lr": 0, "reason": "?"}], "summary": "s"}
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [_msg(""), _msg(json.dumps(bad)), _msg("not json")])
    assert not res["valid"] and "judgement_schema" in res["failed"]
    assert res["record"]["q"] == res["record"]["base_rate"]["p0"]  # nothing used: q = p0, and it is marked invalid


GOOD = json.dumps({"items": [{"id": "m1", "use": True, "accept_default": True, "log_lr": 0, "reason": "ok"}], "summary": "s"})


def test_enforced_search_runs_at_least_two_searches_before_the_answer(monkeypatch, tmp_path):
    from implied.method.leak import read_transcript
    qs = json.dumps({"queries": ["test cpi", "cpi january"]})
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [_msg(qs), _msg(GOOD)], enforce_search=True)
    assert fake.calls[0]["fmt"] == local.SEARCH_SCHEMA and not fake.calls[0]["tools"]
    assert fake.calls[1]["fmt"] == JUDGEMENT_SCHEMA and len(fake.calls) == 2
    assert res["valid"], res["failed"]
    assert meta["tool_calls_made"] == 2 and meta["tool_errors"] == 0
    got = [r for r in read_transcript(out / "transcript.jsonl") if r.tool == "news_search"]
    assert [r.input["query"] for r in got] == ["test cpi", "cpi january"] and all(HIT["url"] in r.text for r in got)


def test_enforced_search_asks_again_then_fails_the_record(monkeypatch, tmp_path):
    one = json.dumps({"queries": ["test cpi", "Test  CPI"]})
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [_msg(one), _msg(one), _msg(GOOD)], enforce_search=True)
    assert not res["valid"] and "min_searches" in res["failed"] and meta["tool_calls_made"] == 1
    (tmp_path / "b").mkdir()
    two = json.dumps({"queries": ["cpi energy"]})
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path / "b", [_msg(one), _msg(two), _msg(GOOD)], enforce_search=True)
    assert res["valid"] and meta["tool_calls_made"] == 2


def test_the_cli_picks_the_enforced_search_backend():
    from implied.method.harness.cli import judge_backend
    assert judge_backend("ollama-search:qwen3:30b-a3b")[1].enforce_search and not judge_backend("ollama:qwen3:8b")[1].enforce_search
    assert judge_backend("ollama-search:qwen3:30b-a3b")[1].model == "qwen3:30b-a3b"


# ------------------------------------------------------------------ thinking on while it searches (WORKLIST_dec21b item 3)
def _tc(q, i="c1"):
    return {"id": i, "function": {"name": "news_search", "arguments": {"query": q}}}


def _think(thinking="let me see", done="stop", **kw):
    r = _msg(**kw)
    r["message"]["thinking"], r["done_reason"] = thinking, done
    return r


def test_thinking_stays_on_in_the_search_rounds_and_in_the_structured_answer(monkeypatch, tmp_path):
    from implied.method.leak import read_transcript
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [
        _think(tool_calls=[_tc("test cpi", "a"), _tc("energy prices", "b")]), _think(content=GOOD)], think=True)
    assert [c["think"] for c in fake.calls] == [True, True]
    assert fake.calls[0]["tools"] and fake.calls[0]["fmt"] is None
    assert fake.calls[1]["fmt"] == JUDGEMENT_SCHEMA and not fake.calls[1]["tools"]
    assert "at least 2" in fake.calls[0]["messages"][0]["content"]
    assert res["valid"], res["failed"]
    assert meta["tool_calls_made"] == 2 and meta["searches_by"] == "tool calls" and meta["thinking_chars"] == 20
    sent = fake.calls[1]["messages"]
    assert sent[1]["thinking"] == "let me see" and [m["role"] for m in sent] == ["user", "assistant", "tool", "tool"]
    got = [r for r in read_transcript(out / "transcript.jsonl") if r.tool == "news_search"]
    assert [r.input["query"] for r in got] == ["test cpi", "energy prices"] and all(HIT["url"] in r.text for r in got)


def test_an_answer_without_searching_is_sent_back_to_search(monkeypatch, tmp_path):
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [
        _think(content=GOOD), _think(tool_calls=[_tc("test cpi")]), _think(tool_calls=[_tc("Test  CPI"), _tc("oil price", "d")]),
        _think(content=GOOD)], think=True)
    assert meta["tool_calls_made"] == 2 and res["valid"]  # the repeated query was refused, not counted
    asks = [m["content"] for m in fake.calls[-1]["messages"] if m["role"] == "user"][1:]
    assert len(asks) == 1 and "0 of the 2" in asks[0]
    assert any("already searched" in m["content"] for m in fake.calls[-1]["messages"] if m["role"] == "tool")


def test_a_model_that_never_calls_the_tool_still_searches_twice(monkeypatch, tmp_path):
    qs = json.dumps({"queries": ["test cpi", "cpi january"]})
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [_think(content="no")] * local.THINK_ROUNDS + [
        _msg(qs), _think(content=GOOD)], think=True)
    assert meta["searches_by"] == "structured fallback" and meta["tool_calls_made"] == 2 and res["valid"]


def test_no_search_at_all_fails_the_record(monkeypatch, tmp_path):
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [_think(content="no")] * local.THINK_ROUNDS + [
        _msg("{}"), _msg("{}"), _think(content=GOOD)], think=True)
    assert not res["valid"] and "min_searches" in res["failed"]


def test_an_answer_cut_off_while_thinking_is_asked_for_again_without_thinking(monkeypatch, tmp_path):
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [
        _think(tool_calls=[_tc("a b", "a"), _tc("c d", "b")]), _think(content="", done="length"), _msg(GOOD)], think=True)
    assert [c["think"] for c in fake.calls] == [True, True, False]  # the grammar then leaves no room for anything but JSON
    assert fake.calls[2]["fmt"] == JUDGEMENT_SCHEMA and res["valid"] and meta["cut_off"] == 1
    assert not meta["repaired"] and not meta["schema_errors_first"]


def test_a_cut_off_answer_does_not_use_up_the_one_repair(monkeypatch, tmp_path):
    """KXMANDERSSONOUT in skill-bench-2: cut off, then a used item without a reason, and no repair was left."""
    bad = json.dumps({"items": [{"id": "m1", "use": True, "accept_default": True, "log_lr": 0, "reason": ""}], "summary": "s"})
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [
        _think(tool_calls=[_tc("a b", "a"), _tc("c d", "b")]), _think(content="", done="length"), _msg(bad), _msg(GOOD)], think=True)
    assert meta["repaired"] and meta["schema_errors_first"] == ["m1: a used item needs a reason"]
    assert res["valid"] and not meta["schema_errors_final"]


def test_the_record_names_the_thinking_mode(monkeypatch, tmp_path):
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [
        _think(tool_calls=[_tc("a b", "a"), _tc("c d", "b")]), _think(content=GOOD)], think=True)
    assert res["record"]["log"]["model"] == "ollama-think:qwen3:8b"  # its own row on the scoreboard


def test_old_reasoning_is_dropped_when_the_context_would_overflow(monkeypatch, tmp_path):
    big = _think(tool_calls=[_tc("a b", "a"), _tc("c d", "b")])
    big["prompt_eval_count"], big["eval_count"] = 5000, 6000
    pk, jj, res, meta, fake, out = _run(monkeypatch, tmp_path, [big, _think(content=GOOD)], think=True)
    assert all("thinking" not in m for m in fake.calls[1]["messages"]) and meta["reasoning_dropped"]
    first = json.loads((out / "transcript.jsonl").read_text(encoding="utf-8").splitlines()[1])["message"]
    assert first["thinking"] == "let me see"  # the transcript keeps it


def test_chat_sends_think_and_the_default_mode_is_unchanged(monkeypatch):
    import io
    sent = []

    def opener(req, timeout=None):
        sent.append(json.loads(req.data))
        return io.BytesIO(b"{}")
    monkeypatch.setattr(local.urllib.request, "urlopen", opener)
    j = local.OllamaJudge()
    j._chat([])
    j._chat([], think=True, num_predict=7)
    assert sent[0]["think"] is False and "num_predict" not in sent[0]["options"]
    assert sent[1]["think"] is True and sent[1]["options"]["num_predict"] == 7


def test_the_think_backend_and_its_benchmark_arm():
    from implied.method.harness import bench
    from implied.method.harness.cli import judge_backend
    j = judge_backend("ollama-think:qwen3:30b-a3b")[1]
    assert j.think and not j.enforce_search and j.model == "qwen3:30b-a3b"
    assert bench.LOCAL_ARMS["L30T+M"] == "ollama-think:qwen3:30b-a3b" and "L30T+M" in bench.ARMS
