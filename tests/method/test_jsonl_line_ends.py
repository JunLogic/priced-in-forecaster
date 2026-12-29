"""D-93.2: only a newline ends a row of a JSONL file. ``str.splitlines`` also cuts at U+0085 and U+2028, which a genuine title
or market rule can hold unescaped, so every reader must split on the newline alone."""

import json
import re
from pathlib import Path

import pytest

from implied.method.bank import pilot_drop, tasks, update
from implied.method import seal
from implied.method.runners import prompts

SEPS = ["\x85", "\u2028", "\u2029", "\x0b", "\x0c", "\x1c"]
SRC = Path(tasks.__file__).resolve().parents[1]


def _write(p: Path, *rows) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\r\n" for r in rows).encode("utf-8"))
    return p


@pytest.fixture(params=[s for s in SEPS if json.dumps(s, ensure_ascii=False) == f'"{s}"'], ids=lambda s: f"U+{ord(s):04X}")
def row(request):
    return {"task_id": "hidden_price:kalshi:A-1:b", "note": f"a{request.param}b"}


def test_the_bank_and_update_readers_keep_such_a_row_whole(tmp_path, monkeypatch, row):
    monkeypatch.setattr(seal, "guard", lambda rows, *a, **k: rows)
    _write(tmp_path / "tasks" / "hidden_price.jsonl", row, row)
    _write(tmp_path / "targets" / "targets.jsonl", row)
    assert tasks.read_tasks(tmp_path) == [row, row]
    assert tasks.read_targets(tmp_path) == [row]
    assert update._raw_jsonl(tmp_path / "targets" / "targets.jsonl") == [row]
    assert pilot_drop._task_rows(tmp_path) == [row, row]
    assert seal._read_entries(tmp_path / "targets" / "targets.jsonl") == [row]


def test_the_runners_task_loader_keeps_such_a_row_whole(tmp_path, monkeypatch, row):
    monkeypatch.setattr(seal, "guard", lambda rows, *a, **k: rows)
    monkeypatch.setattr(prompts, "_view_ok", lambda r: r)
    p = _write(tmp_path / "tasks" / "hidden_price.jsonl", row)
    assert [t["note"] for t in prompts.load_tasks([p])] == [row["note"]]


def test_no_file_reader_in_the_package_uses_splitlines():
    hits = [f"{p.relative_to(SRC)}:{i}" for p in SRC.rglob("*.py") for i, ln in enumerate(p.read_text(encoding="utf-8").split("\n"), 1)
            if re.search(r"read_text\(.*\)\.splitlines\(\)", ln)]
    assert hits == []
