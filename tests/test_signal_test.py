"""Offline checks for the train-only clue experiment and its bounded smoke runner."""

import io
import json
from types import SimpleNamespace

import pytest

from scripts.signal_test import baselines, smoke


def test_context_drops_any_key_and_averages_unrelated_as_zero(monkeypatch):
    def label(kind, strength=None):
        return baselines.Label(kind, strength, 20)

    candidates = [SimpleNamespace(market_id=mid) for mid in ("rule", "haiku", "terra", "clue", "zero", "rest")]
    full = baselines.Context({}, "question", "", "", "", None, candidates)
    haiku = {("t", "haiku"): label("EQUIVALENT"), ("t", "terra"): label("CLUE", 0.7),
             ("t", "clue"): label("CLUE", 0.8), ("t", "zero"): label("CLUE", 0),
             ("t", "rest"): label("UNRELATED")}
    terra = {("t", "terra"): label("BOUND"), ("t", "clue"): label("UNRELATED")}
    monkeypatch.setattr(baselines.rules, "label", lambda w, t, c, a: ("BOUND" if c == "rule" else None, ""))
    task = SimpleNamespace(task_id="task", target_id="t", as_of=30)

    clues, rest, strengths = baselines.filter_context(None, task, full, haiku, terra)

    assert [c.market_id for c in clues.candidates] == ["clue", "zero"]
    assert [c.market_id for c in rest.candidates] == ["clue", "zero", "rest"]
    assert strengths == {"clue": 0.4, "zero": 0}
    assert full.candidates == candidates
    with pytest.raises(ValueError, match="later as-of"):
        baselines.filter_context(None, SimpleNamespace(**vars(task) | {"as_of": 19}), full, haiku, terra)


@pytest.mark.parametrize("line", ["{busted", "", '{"target_id": "outside the signal set"}'])
def test_bad_label_line_is_fatal(tmp_path, line):
    path = tmp_path / "labels.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"labels\.jsonl:1:"):
        baselines.read_labels(path, {"signal"}, 1)


@pytest.mark.parametrize("reply", ['{"p": true}', '{"p": "0.5"}', '{"p": NaN}', '{"p": 1}', '{"p": 0}',
                                   '{"p": 0.5, "p": 0.5}', '{"p": 0.5, "extra": 0}', '[0.5]', '0.5'])
def test_invalid_forecasts_are_rejected(reply):
    with pytest.raises(ValueError):
        smoke.validate(reply)


def test_smoke_arms_keep_truth_out_and_validate_retry(monkeypatch):
    prompts = []

    def reply(path, payload):
        prompts.append(json.loads(payload["messages"][1]["content"]))
        assert path == "/api/chat"
        return {"done_reason": "stop", "model": smoke.MODEL, "message": {"content": '{"p": 1}' if len(prompts) == 1
                                                                          else '{"p": 0.99}'}}

    monkeypatch.setattr(smoke, "ollama", reply)
    clue = {"question": "a clue", "price": 0.7, "strength": 0.3}
    row = {"task_id": "private ID", "as_of": "2026-07-01", "kl_v12_clues": "0.1"}
    log = io.StringIO()
    results = smoke.smoke([row], {row["task_id"]: ("target", [clue], 0.99)}, "test digest", log)

    assert [r["valid"] for r in results] == [False, True, True]
    assert results[1]["kl"] == results[2]["kl"] == 0
    assert [json.loads(line) for line in log.getvalue().splitlines()] == results
    memory = {"question": "target", "as_of_date": "2026-07-01"}
    assert prompts == [memory, memory, {**memory, "clues": [clue]}]
