"""Offline checks of the anchored prompts, scoring and exploratory reading."""

import io
import json
import re

import pytest

from scripts.signal_test import anchor, anchor_report
from scripts.signal_test.full_run import Job
from scripts.signal_test.smoke import SYSTEM, make_prompt


def sample(clues):
    return Job({"task_id": "sample", "as_of": "2026-02-01", "p_base": "0.255"}, 'Question with "quotes" and é', 0.4, clues)


def test_frozen_templates_only_prepend_the_reference_block():
    frozen = (anchor.ROOT / anchor.FREEZE).read_text(encoding="utf-8")
    system, a0, a = re.findall(r"```text\n(.*?)\n```", frozen, re.S)
    assert frozen.startswith(anchor.SCOPE)
    assert system == SYSTEM
    for clues in ([], [{"question": "CLUE", "price": 0.41, "strength": 0.5}]):
        job = sample(clues)
        for arm, template, context in (("A0", a0, None), ("A", a, clues)):
            ref, payload = template.split("\n\n")
            payload = payload.replace("{question_json}", json.dumps(job.question, ensure_ascii=False))
            payload = payload.replace("{as_of_date_json}", json.dumps(job.row["as_of"]))
            if context is not None:
                payload = payload.replace("{clues_json}", json.dumps(context, ensure_ascii=False, separators=(",", ":")))
            assert payload == make_prompt(job.question, job.row["as_of"], context)
            assert anchor.anchored_messages(job, arm) == [
                {"role": "system", "content": system},
                {"role": "user", "content": f"{ref.format(b=0.255, b_pct=25.5)}\n\n{payload}"},
            ]


def test_retry_fallback_and_replay(monkeypatch):
    job = sample([])
    frozen = {key: "0" for key in anchor_report.TASK_FIELDS} | job.row
    responses = iter(['{"p":0.41}', '{"p":2}', '{"p":false}'])

    def local(path, payload):
        assert path == "/api/chat" and payload["think"] is False and "tools" not in payload
        return {"model": anchor.MODEL, "done_reason": "stop", "message": {"content": next(responses)}}

    monkeypatch.setattr(anchor, "ollama", local)
    log = io.StringIO()
    for arm in anchor.ARMS:
        anchor.run_arm(job, arm, log)
    entries = log.getvalue()
    rows, stats = anchor_report.verify_log([job], [frozen], io.StringIO(entries))
    assert rows[0]["p_A0"] == 0.41
    assert rows[0]["p_A"] == 0.255 and rows[0]["status_A"] == "base_rate"
    assert stats["scheduled"] == 2 and stats["requests"] == 3 and stats["failure_rate"] == 0.5
    assert stats["by_arm"]["A0"]["invalid_attempts"] == 0
    with pytest.raises(ValueError, match="wrong metadata"):
        anchor_report.verify_log([job], [frozen], io.StringIO(entries.replace(anchor.DIGEST, "different", 1)))


def test_exploratory_reading_and_inclusive_prediction_tails():
    contrasts = {key: {"mean": 0.02, "lo": 0.01} for key in anchor_report.EVIDENCE_KEYS}
    assert anchor_report.reading(contrasts) == "promising, run the Kalshi confirmation"
    contrasts["a0_minus_a"]["lo"] = 0
    assert anchor_report.reading(contrasts) == "Partial"
    contrasts["a0_minus_a"]["mean"] = 0
    assert anchor_report.reading(contrasts) == "anchoring does not rescue the clue arm at 8B zero-shot"
    result = anchor_report.distribution([{"p_A": x} for x in (0.1, 0.11, 0.9, 0.91)], "A")
    assert result["share_at_or_above_0.9"] == 0.5
    assert result["share_at_or_below_0.1"] == 0.25
