"""trace-review (WS-10b): transcript parsing in both formats, escaping, no external loads, note keys, seal refusal."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from implied.method import seal
from implied.method.harness import trace

CLAUDE_LINES = [
    {"type": "system", "subtype": "init", "tools": ["WebSearch"]},
    {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": ""}]}},
    {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": "t1", "name": "WebSearch", "input": {"query": "rba february"}}]}},
    {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}},
    {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": "boom <script>alert(1)</script>"}]}},
    {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Final JSON here"}]}},
    {"type": "result", "subtype": "success", "num_turns": 3, "result": "{\"items\": []}"},
]

LOCAL_LINES = [
    {"message": {"role": "user", "content": "PROMPT"}},
    {"message": {"role": "assistant", "content": "", "thinking": "hmm",
                 "tool_calls": [{"function": {"name": "news_search", "arguments": {"q": "rates"}}}]}},
    {"message": {"role": "tool", "tool_name": "news_search", "content": "[]"}},
    {"message": {"role": "assistant", "content": "{\"items\": []}"}},
]


def _lines(rows):
    return [json.dumps(r) for r in rows] + ["", "not json"]


def test_parse_claude_stream_json():
    steps = trace.parse_transcript(_lines(CLAUDE_LINES))
    kinds = [s["kind"] for s in steps]
    assert kinds == ["tool_call", "tool_result", "text", "final"]  # empty thinking, system, rate limit dropped
    assert steps[0]["title"] == "tool call: WebSearch" and "rba february" in steps[0]["body"]
    assert steps[1]["title"] == "tool result (error)"
    assert "num_turns" in steps[3]["body"]


def test_parse_local_format():
    steps = trace.parse_transcript(_lines(LOCAL_LINES))
    assert [s["kind"] for s in steps] == ["prompt", "thinking", "tool_call", "tool_result", "text"]
    assert steps[2]["title"] == "tool call: news_search"
    assert steps[3]["title"] == "tool result: news_search"


def _run_folder(tmp_path, name="run", rows=CLAUDE_LINES, q=0.4):
    d = tmp_path / name
    d.mkdir()
    (d / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (d / "prompt.txt").write_text("PROMPT", encoding="utf-8")
    (d / "judgement.json").write_text(json.dumps({"items": [{"id": "m1", "use": True}]}), encoding="utf-8")
    (d / "result.json").write_text(json.dumps({"valid": True, "q": q, "meta": {"wall_s": 12.5, "model": "m"},
                                               "l1": {"checks": {"schema": {"ok": True}, "arithmetic": {"ok": False}},
                                                      "warnings": [{"check": "snippet_only"}]}}), encoding="utf-8")
    return d


def test_render_two_runs_escaped_self_contained(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "SEALED_ROOT", tmp_path / "sealed")
    a = trace.load_run(_run_folder(tmp_path, "a"))
    b = trace.load_run(_run_folder(tmp_path, "b", LOCAL_LINES, 0.6))
    assert b["steps"][0]["title"] == "prompt (prompt.txt)" and b["steps"][1]["kind"] == "thinking"  # repeat dropped
    page = trace.render_trace([a, b], "t <b>x</b>")
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "t &lt;b&gt;x&lt;/b&gt;" in page
    assert not re.search(r"<(link|img|iframe)\b|\bsrc=|@import|fetch\(|XMLHttpRequest", page)
    assert "default-src 'none'" in page and "NOT a scoring tool" in page
    assert "fail: arithmetic" in page
    keys = re.findall(r'<textarea data-key="([^"]+)"', page)
    assert len(keys) == len(set(keys)) == len(a["steps"]) + len(b["steps"]) + 2
    with pytest.raises(ValueError):
        trace.render_trace([a, b, a])


def test_refuses_folder_in_sealed_store(tmp_path, monkeypatch):
    root = tmp_path / "sealed"
    root.mkdir()
    monkeypatch.setattr(seal, "SEALED_ROOT", root)
    d = _run_folder(root, "x")
    with pytest.raises(seal.SealedContentError):
        trace.load_run(d)


def test_record_goes_through_seal_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "SEALED_ROOT", tmp_path / "sealed")
    d = _run_folder(tmp_path)
    (d / "record.json").write_text(json.dumps({"record_id": "r", "q": 0.5, "question": {"text": "Q?"},
                                               "log": {"model": "m"}}), encoding="utf-8")
    seen = []

    def fake_guard(rows, what, sources=()):
        seen.append(what)
        raise seal.SealedContentError("sealed")

    monkeypatch.setattr(seal, "guard", fake_guard)
    with pytest.raises(seal.SealedContentError):
        trace.load_run(d)
    assert seen == ["trace-review"]


def test_cli_writes_page_and_caps_two(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(seal, "SEALED_ROOT", tmp_path / "sealed")
    d = _run_folder(tmp_path)
    out = tmp_path / "t.html"
    assert trace.main([str(d), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    with pytest.raises(SystemExit):
        trace.main([str(d), str(d), str(d), "--out", str(out)])


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_js_parses():
    subprocess.run(["node", "-e", "new Function(" + json.dumps(trace.JS) + ")"], check=True, timeout=60)


# ---------------------------------------------------------------- review rb of PR #47 (47-M1). Synthetic folders only.
def _batch_record(d, i=1):
    (d / "record.json").write_text(json.dumps({"record_id": f"live-pull-task-{i}|B|x", "q": 0.77, "question": {
        "text": "Q", "market_ticker": f"KXFAKE-{i}", "event_ticker": "KXFAKE"}, "log": {"model": "opus"}}), encoding="utf-8")
    return d


@pytest.mark.parametrize("place, marker", [("launch74/runs/method/sealed/runs/batch1", None), ("LAUNCH74/Runs/Method/SEALED", None),
                                           ("moved/store/runs/batch1", "STORE.json"), ("moved/store/runs/batch1", "LOOKS_HEAD.json")])
def test_another_checkouts_sealed_store_is_refused(tmp_path, place, marker):
    root = tmp_path / place
    root.mkdir(parents=True)
    if marker:
        (tmp_path / "moved/store" / marker).write_text("{}", encoding="utf-8")
    with pytest.raises(seal.SealedContentError):
        trace.load_run(_batch_record(_run_folder(root, "t1", q=0.77)))


@pytest.mark.parametrize("name, extra", [("forecast_kalshi_KXFAKE-1_X", None), ("copy", "task.json"), ("copy", "status.json")])
def test_a_batch_run_without_a_record_is_refused(tmp_path, monkeypatch, name, extra):
    monkeypatch.setattr(seal, "SEALED_ROOT", tmp_path / "sealed")
    d = _run_folder(tmp_path, name)
    if extra:
        (d / extra).write_text(json.dumps({"task_id": "x"}), encoding="utf-8")
    with pytest.raises(seal.SealedContentError):
        trace.load_run(d)
    assert trace.load_run(_batch_record(d))["q"] == 0.77                # an explore run, with its record, still opens


@pytest.mark.parametrize("how", ["plain", "upper", "relative", "dotdot", "longprefix", "unc", "junction"])
def test_every_way_to_write_the_path_is_refused(tmp_path, monkeypatch, how):
    root = tmp_path / "sealed"
    root.mkdir()
    monkeypatch.setattr(seal, "SEALED_ROOT", root)
    p = str(_run_folder(root, "x"))
    if how == "relative":
        monkeypatch.chdir(tmp_path)
        p = "sealed/x"
    elif how == "dotdot":
        p = str(root / "x" / ".." / "x")
    elif how != "plain" and sys.platform != "win32":
        pytest.skip("Windows path forms")
    elif how == "upper":
        p = p.upper()
    elif how == "longprefix":
        p = "\\\\?\\" + p
    elif how == "unc":
        p = "\\\\localhost\\" + p[0] + "$" + p[2:]
    elif how == "junction":
        import _winapi
        _winapi.CreateJunction(str(root), str(tmp_path / "j"))
        p = str(tmp_path / "j" / "x")
    try:
        usable = Path(p).is_dir()
    except OSError:
        usable = False
    if not usable:
        pytest.skip("this path form is not usable here")
    with pytest.raises(seal.SealedContentError):
        trace.load_run(p)
