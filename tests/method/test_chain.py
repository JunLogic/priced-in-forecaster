"""implied.method.chain: append-only JSONL hash chain (synthetic, offline)."""

import json

import pytest

from implied.live import db
from implied.method import chain


def test_append_verify_head_and_reload(tmp_path):
    p = tmp_path / "c" / "snapshots.jsonl"
    c = chain.Chain(p)
    assert c.head() == (0, chain.GENESIS)
    assert c.verify() == {"ok": True, "rows": 0, "seq": 0, "head": chain.GENESIS, "kinds": {}, "path": str(p)}
    e1 = c.append("snapshot", {"market_id": "kalshi:A", "price": 0.42, "nested": {"b": [1, 2]}}, key="kalshi:A@t")
    e2, e3 = c.append_many([("record", {"q": 0.3}), ("look", {"who": "lead"}, "look-1")])
    assert (e1["seq"], e2["seq"], e3["seq"]) == (1, 2, 3)
    assert e1["prev_hash"] == chain.GENESIS and e2["prev_hash"] == e1["row_hash"] and e3["prev_hash"] == e2["row_hash"]
    assert e3["key"] == "look-1" and e2["key"] is None
    v = chain.verify(p)
    assert v["ok"] and v["rows"] == 3 and v["head"] == e3["row_hash"] and v["kinds"] == {"snapshot": 1, "record": 1, "look": 1}
    assert chain.head(p) == (3, e3["row_hash"])
    assert [e["kind"] for e in chain.entries(p)] == ["snapshot", "record", "look"]
    assert [e["seq"] for e in chain.entries(p, "record")] == [2]
    # the hash is the live log's formula over the entry fields
    assert e1["row_hash"] == db.row_hash(chain.GENESIS, e1, chain.ENTRY_FIELDS)
    # a new Chain object continues the same chain
    e4 = chain.append(p, "resolution", {"outcome": 1})
    assert e4["seq"] == 4 and e4["prev_hash"] == e3["row_hash"] and chain.verify(p)["ok"]
    assert not (tmp_path / "c" / "snapshots.jsonl.lock").exists()


def test_row_hash_default_fields_unchanged():
    row = {k: i for i, k in enumerate(db.ROW_FIELDS)}
    assert db.row_hash("x", row) == db.row_hash("x", row, db.ROW_FIELDS)
    assert db.row_hash("x", {**row, "extra": 1}) == db.row_hash("x", row)  # extra keys are not hashed


def test_unknown_kind_and_bad_payload_refused(tmp_path):
    c = chain.Chain(tmp_path / "c.jsonl")
    with pytest.raises(ValueError):
        c.append("forecast", {"a": 1})
    with pytest.raises(TypeError):
        c.append("record", [1, 2])
    with pytest.raises(ValueError):
        c.append("record", {"p": float("nan")})
    assert not (tmp_path / "c.jsonl").exists()  # nothing written on a refusal


def _rewrite(p, i, fn):
    lines = p.read_text(encoding="utf-8").splitlines()
    e = json.loads(lines[i])
    fn(e)
    lines[i] = json.dumps(e)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_verify_finds_an_edited_payload_and_append_refuses_a_bad_tail(tmp_path):
    p = tmp_path / "c.jsonl"
    for i in range(4):
        chain.append(p, "snapshot", {"i": i, "price": 0.1 * (i + 1)})
    _rewrite(p, 1, lambda e: e["payload"].__setitem__("price", 0.99))
    v = chain.verify(p)
    assert not v["ok"] and v["broken_at"] == 2 and "hash" in v["why"]
    # tamper with the LAST entry: head() and append() refuse
    q = tmp_path / "d.jsonl"
    for i in range(2):
        chain.append(q, "record", {"i": i})
    _rewrite(q, 1, lambda e: e["payload"].__setitem__("i", 7))
    with pytest.raises(chain.ChainError):
        chain.head(q)
    with pytest.raises(chain.ChainError):
        chain.append(q, "record", {"i": 2})


def test_verify_finds_dropped_and_reordered_lines(tmp_path):
    p = tmp_path / "c.jsonl"
    for i in range(3):
        chain.append(p, "change", {"i": i})
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    v = chain.verify(p)
    assert not v["ok"] and v["broken_at"] == 3 and "seq" in v["why"]
    p.write_text("\n".join([lines[1], lines[0]]) + "\n", encoding="utf-8")
    assert not chain.verify(p)["ok"]


def test_interrupted_write_is_detected(tmp_path):
    p = tmp_path / "c.jsonl"
    chain.append(p, "snapshot", {"i": 0})
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"seq": 2, "kind": "snap')  # no newline: a crash mid-line
    with pytest.raises(chain.ChainError):
        chain.head(p)
    v = chain.verify(p)
    assert not v["ok"] and v["broken_at"] == "line 2"


def test_lock_held_by_another_writer_times_out(tmp_path, monkeypatch):
    p = tmp_path / "c.jsonl"
    (tmp_path / "c.jsonl.lock").write_text("123 other\n")
    monkeypatch.setattr(chain, "LOCK_TIMEOUT_S", 0.1)
    c = chain.Chain(p)
    with pytest.raises(chain.ChainError):
        with c._locked(timeout=0.1):
            pass
    assert (tmp_path / "c.jsonl.lock").exists()  # someone else's lock is never removed


def test_cli_verify_and_head(tmp_path, capsys):
    p = tmp_path / "c.jsonl"
    e = chain.append(p, "snapshot", {"i": 0})
    assert chain.cli_main(["head", str(p)]) == 0
    assert json.loads(capsys.readouterr().out)["head"] == e["row_hash"]
    assert chain.cli_main(["verify", str(p)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    _rewrite(p, 0, lambda x: x["payload"].__setitem__("i", 1))
    assert chain.cli_main(["verify", str(p)]) == 1
    assert chain.cli_main(["head", str(p)]) == 1


# ------------------------------------------------------------------ the M2 review's cases (S6, S7)
_WRITER = """
import sys
from implied.method.chain import Chain
for i in range(int(sys.argv[3])):
    Chain(sys.argv[1]).append("record", {"w": sys.argv[2], "i": i}, f"{sys.argv[2]}-{i}")
"""


def test_several_processes_append_without_losing_an_entry(tmp_path):
    import subprocess
    import sys
    p = tmp_path / "c.jsonl"
    procs = [subprocess.Popen([sys.executable, "-c", _WRITER, str(p), f"w{k}", "25"], stderr=subprocess.PIPE)
             for k in range(5)]
    errs = [pr.communicate(timeout=180)[1] for pr in procs]
    assert all(pr.returncode == 0 for pr in procs), errs
    v = chain.verify(p)
    assert v["ok"] and v["rows"] == 125 and len({e["key"] for e in chain.entries(p)}) == 125
    assert not (tmp_path / "c.jsonl.lock").exists()


def test_access_denied_on_the_lock_file_is_waited_out(tmp_path, monkeypatch):
    real, calls = chain.os.open, []

    def denied_twice(path, *a, **k):
        if str(path).endswith(".lock") and len(calls) < 2:
            calls.append(path)
            raise PermissionError(13, "Access is denied", str(path))  # what Windows says while the lock is deleted
        return real(path, *a, **k)

    monkeypatch.setattr(chain.os, "open", denied_twice)
    assert chain.append(tmp_path / "c.jsonl", "record", {"a": 1})["seq"] == 1 and len(calls) == 2


def test_verify_against_a_pinned_head_finds_truncation_and_a_rebuilt_chain(tmp_path, capsys):
    p = tmp_path / "c.jsonl"
    chain.append_many(p, [("record", {"i": i}) for i in range(5)])
    head5 = chain.head(p)
    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    p.write_text("".join(lines[:3]), encoding="utf-8", newline="\n")
    assert chain.verify(p)["ok"]  # the chain alone cannot know
    r = chain.verify(p, head5)
    assert not r["ok"] and "ends at seq 3" in r["why"]
    chain.append_many(p, [("record", {"i": i, "other": True}) for i in (3, 4, 5)])
    assert chain.verify(p)["ok"] and "expected head" in chain.verify(p, head5)["why"]
    p.write_text("".join(lines), encoding="utf-8", newline="\n")
    chain.append(p, "record", {"i": 5})  # growing past the pinned head is fine
    assert chain.verify(p, head5)["ok"]
    assert chain.cli_main(["verify", str(p), "--expect-head", f"{head5[0]}:{head5[1]}"]) == 0
    assert chain.cli_main(["verify", str(p), "--expect-head", f"{head5[0]}:{'0' * 64}"]) == 1
    with pytest.raises(SystemExit):
        chain.cli_main(["verify", str(p), "--expect-head", head5[1][:8]])
    capsys.readouterr()


def test_verify_finds_an_unhashed_field_and_a_lost_final_newline(tmp_path):
    p = tmp_path / "c.jsonl"
    chain.append_many(p, [("record", {"i": i}) for i in range(2)])
    body = p.read_text(encoding="utf-8")
    p.write_text(body.rstrip("\n"), encoding="utf-8", newline="\n")
    assert not chain.verify(p)["ok"] and "newline" in chain.verify(p)["why"]
    p.write_text(body, encoding="utf-8", newline="\n")
    _rewrite(p, 1, lambda e: e.update(note="added later"))
    assert not chain.verify(p)["ok"] and "outside the hash" in chain.verify(p)["why"]
