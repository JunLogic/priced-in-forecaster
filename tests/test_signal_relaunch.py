"""Offline tests for the two frozen worker protocols and shared scoring."""

import json

from scripts.signal_test import relaunch_score as score
from scripts.signal_test import run_haiku as haiku
from scripts.signal_test import run_think_v3b as qwen
from scripts.signal_test.full_run import Job
from implied.forecaster.reward import kl


def test_qwen_length_is_terminal_and_only_normal_invalid_is_retried(monkeypatch):
    job = Job({"task_id": "fake", "as_of": "2026-07-01", "p_base": "0.255"}, "Question", 0.3, [])
    response = {"model": qwen.MODEL, "done": True, "done_reason": "length",
                "message": {"content": '{"p":0.51}', "thinking": "fixture"}}
    monkeypatch.setattr(qwen, "request", lambda *_: response)
    capped = qwen.apply_score(job, {"arm": "P", "attempt": 1, **qwen.infer(job, "P", len)})
    state = qwen.State()
    state.result(capped)
    assert capped["status"] == "length" and capped["p"] == 0.255
    assert state.retry == 0 and state.finished == [capped] and state.counts["P"]["length"] == 1
    response["done_reason"] = "stop"
    response["message"]["content"] = '{"p":4}'
    invalid = qwen.apply_score(job, {"arm": "P0", "attempt": 1, **qwen.infer(job, "P0", len)})
    state.result(invalid)
    assert invalid["status"] == "invalid" and "p" not in invalid and state.retry == 1


def test_haiku_selective_reask_and_usage_limit():
    assert haiku.parse_reply('{"k01":0.3,"k02":0.4,"k02":0.5,"k03":true,"bad":0.8}',
                             ["k01", "k02", "k03"]) == {"k01": 0.3}
    assert haiku.parse_reply('```json\n{"k01":0.3}\n```', ["k01"]) == {}
    jobs = {k: Job({"task_id": k, "as_of": "2026-07-01", "p_base": "0.255"}, k, 0.3, [])
            for k in ("k01", "k02", "k03")}
    state = haiku.State()
    plan = [("HP", jobs)]
    state.result({"wall_seconds": 1, "status": "reply", "raw_reply": '{"k01":0.4}'}, plan)
    assert set(state.next_call(plan)[0]) == {"k02", "k03"}
    state.result({"wall_seconds": 1, "status": "limit", "resume_after": "when"}, plan)
    assert state.retry == 1 and state.limits == 1 and set(state.next_call(plan)[0]) == {"k02", "k03"}
    state.result({"wall_seconds": 1, "status": "reply", "raw_reply": '{"k02":0.6}'}, plan)
    assert [(r["p"], r["fallback"], r["position"]) for r in state.finished[0]] == [
        (0.4, False, 1), (0.6, False, 2), (0.255, True, 3),
    ]


def test_scorers_render_synthetic_outputs_without_model_calls():
    jobs = []
    for i in range(20):
        b, y = 0.25, 0.12 if i % 2 else 0.62
        row = {"task_id": str(i), "target_id": str(i), "as_of": "2026-07-01", "event": str(i // 2),
               "stratum": "ladder", "n_clues": str(i % 5)}
        for arm, p in (("base", b), ("v12_clues", 0.3), ("C", 0.35), ("A", b), ("A0", b)):
            row[f"p_{arm}"], row[f"kl_{arm}"] = str(p), str(kl(y, p))
        jobs.append(Job(row, "Synthetic question", y, []))
    for cloud, arms in ((False, qwen.ARMS), (True, haiku.ARMS)):
        entries = {(j.row["task_id"], arm): {
            "p": 0.4 if arm == arms[0] else 0.3, "thinking": None if cloud else "Synthetic reasoning.",
            "status": "valid", "fallback": False, "used_base_rate": False, "position": i + 1, "batch_size": len(jobs),
        } for i, j in enumerate(jobs) for arm in arms}
        quality = {a: {"tasks": 20, "valid": 17, "fallback": 3, "length": 3} for a in arms}
        done = {"config": {"freeze_commit": "fixture"}, "pm_db_sha256": {"before": "fixture"}}
        rows, report = score.report_for(jobs, entries, quality, done, cloud)
        report["intersection"] = None
        assert len(rows) == 20 and report["reading"] == "inconclusive: truncation"
        doc = score.markdown(report, cloud)
        assert doc.startswith(score.SCOPE) and doc.count("Held-out events") == 1
        assert ("HP position check" in doc) == cloud
        if cloud:
            assert sum(r["tasks"] for r in report["hp_position_quintiles"].values()) == 20
        json.dumps(report)
