"""Offline coverage for resuming durable attempts and cross-fitted shrinkage."""

import json

import numpy as np
import pytest

from scripts.signal_test import run_think, score_think
from scripts.signal_test.full_run import Job


def test_replay_recovers_torn_tail_and_preserves_in_flight_attempt(tmp_path):
    path = tmp_path / "attempts.jsonl"
    config = {"options": {"num_predict": 1536, "temperature": 0}}
    job = Job({"task_id": "example", "as_of": "2026-01-01", "p_base": "0.25"}, "Question", 0.25, [])
    plan = [(job, "P")]
    first = run_think.metadata(job, "P", 1, config)
    with path.open("xb") as log:
        run_think.append_record(log, {"scope": run_think.SCOPE, "kind": "header", "config": config, "started_at": "test"})
        run_think.append_record(log, {**first, "kind": "start"})
        log.write(b'{"partially written":')
    original = path.read_bytes()
    run_think.repair_torn_tail(path)
    assert path.read_bytes().startswith(original)
    state = run_think.replay(plan, config, path)
    assert state.requests == 1 and state.pending["attempt"] == 1 and not state.finished

    second = run_think.metadata(job, "P", 2, config)
    with path.open("ab") as log:
        for expected in (first, second):
            if expected == second:
                run_think.append_record(log, {**second, "kind": "start"})
            failure = run_think.failed(job, expected, "interrupted")
            run_think.append_record(log, {**failure, "wall_seconds": 0, "thinking": "stored reasoning"})
    state = run_think.replay(plan, config, path)
    assert state.requests == 2 and state.invalid_attempts == 2 and state.failures == 1
    assert state.finished[0]["p"] == 0.25 and state.finished[0]["thinking"] == "stored reasoning"


def test_cross_fit_uses_only_other_events_and_exact_base_endpoint():
    rows = [{"event": f"event-{i // 2}", "p_base": "0.25", "kl_base": 0.0, "p_P": 0.85, "p_P0": 0.85}
            for i in range(20)]
    folds = np.array([(i // 2) % 5 for i in range(20)])
    truth = np.array([0.85 if fold == 0 else 0.25 for fold in folds])
    result = score_think.cross_fit(rows, truth, folds)
    assert result["lambda_by_fold"]["P"][0]["lambda"] == 0.0
    assert all(r["fold"] == fold for r, fold in zip(rows, folds))
    assert all(r["p_shrunk_P"] == 0.25 for r in rows if r["fold"] == 0)
    assert all(r["p_shrunk_P"] == r["p_shrunk_P0"] for r in rows)
    leaking = folds.copy()
    leaking[0] = 1
    with pytest.raises(ValueError, match="event spans"):
        score_think.cross_fit(rows, truth, leaking)


def test_direction_and_reading_boundaries():
    rows = [{"event": "one", "p_base": "0.25", "p_P": 0.27},
            {"event": "two", "p_base": "0.25", "p_P": 0.24}]
    item = score_think.movement(rows, np.array([0.4, 0.4]), "P")
    assert item["moved"] == item["correct_on_moved"] == 1
    assert item["direction"]["lo"] == 1.0
    raw = {key: {"lo": 0} for key in score_think.RAW}
    rescue = {key: {"lo": 0} for key in score_think.SHRUNK}
    assert score_think.exploratory(raw, rescue, item["direction"]) == "Directional only"
    for key in rescue:
        rescue[key]["lo"] = 0.01
    assert score_think.exploratory(raw, rescue, {"lo": None}) == "promising: plan a fresh-event confirmation"
