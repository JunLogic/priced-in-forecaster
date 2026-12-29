"""Offline checks for Haiku's committed reply-format amendment."""

import pytest

from scripts.signal_test.audit_haiku_parse import parse_amended, reasons


@pytest.mark.parametrize("reply", [
    '{"k01": 0.01, "k02": 0.99}',
    '\n```\n{"k02": 0.99, "k01": 0.01}\n```\n',
    ' \t```json\n{"k01": 0.01, "k02": 0.99}\n``` \t',
    'My reply follows.\n{"k01": 0.01, "k02": 0.99}\nEnd.',
])
def test_accept_exact_object_with_or_without_wrapper(reply):
    assert parse_amended(reply, ("k01", "k02")) == {"k01": 0.01, "k02": 0.99}


@pytest.mark.parametrize("reply", [
    '{"k01":0.2}', '{"k01":0.2,"k02":0.2,"k03":0.2}', '["k01",0.2,"k02",0.2]',
    '{"k01":0.2,"k02":0.3} {"k01":0.2,"k02":0.3}', '{"k01":0.2, "k02":',
])
def test_reject_wrong_key_set_or_multiple_or_incomplete_objects(reply):
    assert parse_amended(reply, ("k01", "k02")) == {}


@pytest.mark.parametrize("invalid", ['true', '"0.2"', 'NaN', '0.009', '0.991', '{"p":0.2}', '0.23,"k02":0.25'])
def test_key_must_have_one_valid_numeric_value(invalid):
    reply = '{"k01":0.2,"k02":' + invalid + '}'
    assert parse_amended(reply, ("k01", "k02")) == {"k01": 0.2}


def test_audit_distinguishes_fenced_valid_from_mixed_value_errors():
    entry = {"status": "reply", "task_ids": {"k01": "one", "k02": "two"}, "stop_reason": "end_turn"}
    entry["raw_reply"] = '```json\n{"k01":0.3, "k02":0.6}\n```'
    assert reasons(entry, {}, parse_amended(entry["raw_reply"], entry["task_ids"])) == ("code_fenced_otherwise_valid",)
    entry["raw_reply"] = '{"k01":true,"k02":1.1}'
    assert reasons(entry, {}, {}) == ("out_of_range", "non_numeric")
