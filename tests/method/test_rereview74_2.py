"""Re-review 2 of the pilot launch (docs/reviews/REVIEW_pilot_launch_rereview.md, f6b8ac9): B2-M1, B2-M2."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from implied.method import seal
from implied.method.runners import prompts
from tests.method.test_rereview74 import _update_task
from tests.method.test_seal import _jsonl, reg  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[2]


def _explore_check():
    spec = importlib.util.spec_from_file_location("pilot_explore_check_rr2", ROOT / "scripts" / "method" / "pilot_explore_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ B2-M1
def test_preflight_sealed_reads_the_sealed_update_bank_inside_the_store(reg, monkeypatch, capsys):
    conf = _update_task(reg["confirm"][0])
    bank = seal.sealed_root() / "banks" / "fixture-update" / "b"
    _jsonl(bank / "tasks" / "forecast.jsonl", [conf])
    mod = _explore_check()
    monkeypatch.setattr(sys, "argv", ["pilot_explore_check.py", "preflight-sealed", str(bank), conf["as_of"]])
    assert mod.main() == 0
    assert capsys.readouterr().out.strip() == "1"


def test_explore_preflight_still_refuses_a_confirm_update_bank(reg, monkeypatch, tmp_path):
    conf = _update_task(reg["confirm"][0])
    bank = tmp_path / "bank"
    _jsonl(bank / "tasks" / "forecast.jsonl", [conf])
    mod = _explore_check()
    monkeypatch.setattr(sys, "argv", ["pilot_explore_check.py", "preflight", str(bank), conf["as_of"]])
    with pytest.raises(seal.SealedContentError):
        mod.main()


# ------------------------------------------------------------------ B2-M2
def test_in_store_exemption_covers_only_bank_task_files_and_errors_carry_no_values(reg):
    store = seal.sealed_root()
    rec = {"record_id": "r1", "mode": "forecast", "q": 0.4321, "as_of": "2026-12-20T00:00:00Z"}
    records = store / "runs" / "batch-c-b" / "records.jsonl"
    _jsonl(records, [rec])
    with pytest.raises(Exception) as e:
        prompts.load_tasks([records], sealed_runner=True)
    assert "0.4321" not in str(e.value)
    assert not prompts._store_task_file(records, store.resolve())
    assert prompts._store_task_file(store / "banks" / "x" / "b" / "tasks" / "forecast.jsonl", store.resolve())
    assert not prompts._store_task_file(store / "banks" / "x" / "tasks" / "records.jsonl", store.resolve())


def test_a_non_task_row_outside_the_store_is_reported_without_its_values(tmp_path):
    f = tmp_path / "tasks.jsonl"
    f.write_text(json.dumps({"task_id": "t", "q": 0.8765}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as e:
        prompts.load_tasks([f])
    assert "0.8765" not in str(e.value) and "not a task" in str(e.value)
