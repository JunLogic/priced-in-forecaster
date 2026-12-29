"""Offline tests for the parallel Qwen journal."""

import pytest

from scripts.signal_test import run_think_v3c as v3c
from scripts.signal_test.full_run import Job
from scripts.signal_test.run_think import append_record


def test_v3c_replay_accepts_interleaved_tasks_and_preserves_pending_request(tmp_path, monkeypatch):
    journal = tmp_path / "attempts.jsonl"
    monkeypatch.setattr(v3c, "ATTEMPTS", journal)
    a, b = [Job({"task_id": key, "as_of": "2026-07-01", "p_base": "0.25"}, key, 0.3, []) for key in ("a", "b")]
    cfg = {"fixture": True}

    def start(out, job, arm):
        keys = v3c.old.identity(job, arm, 1)
        append_record(out, {**keys, "kind": "start"})
        return keys

    def length(out, job, keys):
        append_record(out, v3c.old.apply_score(job, {**keys, "kind": "result", "status": "length", "wall_seconds": 1}))

    with journal.open("xb") as out:
        append_record(out, {"kind": "header", "config": cfg})
        ap, bp = start(out, a, "P"), start(out, b, "P")
        length(out, b, bp)
        bp0 = start(out, b, "P0")
        length(out, b, bp0)
        length(out, a, ap)
        start(out, a, "P0")
    ledger = v3c.replay([a, b], cfg)
    assert ledger.paired == 1 and ledger.counts["P"]["length"] == 2
    assert ledger.tasks["a"].pending["arm"] == "P0"
    assert ledger.tasks["a"].terminal[0]["p"] == 0.25 and ledger.tasks["b"].retry == 0
    with journal.open("ab") as out:
        append_record(out, {**v3c.old.identity(b, "P", 1), "kind": "start"})
    with pytest.raises(ValueError, match="per-task arm order"):
        v3c.replay([a, b], cfg)


def test_request_uses_full_slot_context_and_length_does_not_retry(monkeypatch):
    cfg = {"options": {"num_ctx": 8192, "num_predict": 4096}}
    job = Job({"task_id": "fixture", "as_of": "2026-07-01", "p_base": "0.25"}, "question", 0.4, [])

    def fake(endpoint, payload):
        assert endpoint == "/api/chat" and payload["options"] == cfg["options"] and payload["think"] is True
        return {"model": v3c.MODEL, "done": True, "done_reason": "length",
                "message": {"content": '{"p":0.5}', "thinking": "fixture"}}

    monkeypatch.setattr(v3c, "ollama", fake)
    entry = v3c.old.apply_score(job, {**v3c.old.identity(job, "P", 1), **v3c.infer(job, "P", len, cfg)})
    assert entry["status"] == "length" and entry["p"] == 0.25
