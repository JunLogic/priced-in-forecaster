"""Offline checks for the frozen run, retries and paired reporting."""

import io
import json

import numpy as np
import pytest

from scripts.signal_test import full_run, run_report


def job(task_id, clues):
    row = {"task_id": task_id, "event": f"event-{task_id}", "as_of": "2026-01-01", "p_base": "0.20",
           "n_clues": str(len(clues)), "kl_base": "0", "kl_v12_clues": "0.1"}
    return full_run.Job(row, f"question-{task_id}", 0.20, clues)


def test_shuffle_only_reassigns_prices():
    clues = [{"question": f"clue-{i}", "price": i / 5, "strength": 0.2 * i} for i in range(5)]
    item = job("sample", clues)
    first = dict(full_run.prompts(item, np.random.default_rng(full_run.SEED)))
    second = dict(full_run.prompts(item, np.random.default_rng(full_run.SEED)))
    m, c, s = (json.loads(first[arm]) for arm in ("M", "C", "S"))

    assert first == second
    assert m == {"question": "question-sample", "as_of_date": "2026-01-01"}
    assert c == {**m, "clues": clues}
    assert [r["question"] for r in s["clues"]] == [r["question"] for r in clues]
    assert [r["strength"] for r in s["clues"]] == [r["strength"] for r in clues]
    assert sorted(r["price"] for r in s["clues"]) == sorted(r["price"] for r in clues)
    assert s != c
    assert dict(full_run.prompts(job("empty", []), np.random.default_rng(full_run.SEED))) == {
        "M": full_run.make_prompt("question-empty", "2026-01-01"),
        "C": full_run.make_prompt("question-empty", "2026-01-01", []),
    }


def test_arm_fallback_and_complete_pairs(monkeypatch):
    clues = [{"question": f"clue-{i}", "price": 0.3 * i, "strength": 0.5} for i in (1, 2)]
    items = [job("empty", []), job("has-clues", clues)]
    replies = iter(['{"p":0.20}', '{"p":1}', '{"p":true}', '{"p":0.20}', '{"p":0.22}', '{"p":0.30}'])

    def model(path, request):
        assert path == "/api/chat" and request["think"] is False and "tools" not in request
        return {"model": full_run.MODEL, "done_reason": "stop", "message": {"content": next(replies)}}

    monkeypatch.setattr(full_run, "ollama", model)
    log = io.StringIO()
    rng = np.random.default_rng(full_run.SEED)
    for item in items:
        for arm, prompt in full_run.prompts(item, rng):
            full_run.run_arm(item, arm, prompt, log, full_run.DIGEST)
    data = log.getvalue()
    rows, counts = run_report.verify_log(items, io.StringIO(data))

    assert counts["scheduled"] == 5 and counts["requests"] == 6
    assert counts["invalid_attempts"] == 2 and counts["persistent_failures"] == 1
    assert counts["by_arm"]["M"]["invalid_attempts"] == 0
    assert rows[0]["p_C"] == rows[0]["p_S"] == 0.2
    assert rows[0]["kl_C"] == rows[0]["kl_S"] == 0
    assert rows[0]["status_C"] == "base_rate" and rows[0]["status_S"] == "reused_C_base_rate"
    assert run_report.contrasts(rows)["s_minus_c"]["n"] == 1
    complete = run_report.contrasts(rows, complete_only=True)
    assert complete["delta_v"]["n"] == 1 and complete["b_minus_m"]["n"] == 2
    with pytest.raises(ValueError, match="wrong log metadata"):
        run_report.verify_log(items, io.StringIO(data.replace(full_run.DIGEST, "different", 1)))


def test_primary_requires_both_lower_bounds_to_pass():
    clues = [{"question": "clue one", "price": 0.4, "strength": 0.2},
             {"question": "clue two", "price": 0.5, "strength": 0.3}]
    jobs = [job("one", clues), job("two", clues)]
    rows = [{**item.row, "target_id": item.row["task_id"], "stratum": "ladder", "clues": '[["a",0.2],["b",0.3]]',
             "kl_v12_full": "0.20", "kl_v12_clues": "0.20", "kl_base": "0.05",
             "p_M": 0.3, "kl_M": 0.12, "kl_C": 0.10, "kl_S": 0.14,
             "status_M": "valid", "status_C": "valid", "status_S": "valid"} for item in jobs]

    report = run_report.analyses(rows, jobs)

    assert report["decision"] == "NO-GO"
    assert report["overall"]["contrasts"]["delta_v"]["lo"] > 0
    assert report["overall"]["contrasts"]["delta_b"]["lo"] < 0
    assert report["secondary"]["mean_strength"]["0.25–<0.50"]["tasks"] == 2
    assert report["memory_screen"]["review"][0]["question"] == "question-one"

    for row in rows:
        row["kl_base"] = "0.15"
    assert run_report.analyses(rows, jobs)["decision"] == "GO"
