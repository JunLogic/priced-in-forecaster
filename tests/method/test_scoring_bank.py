"""A real (fixture) bank through the whole stack, offline: fake agent -> leak-scan -> score; and no label without check_bank."""

import json

import pytest
from runner_helpers import fake_backend, make_bank

from implied.method import h1, leak, scoring
from implied.method.runners import prompts
from implied.method.runners.batch import BatchRunner


def batch(tmp_path, bank, monkeypatch):
    b = fake_backend(tmp_path / "home", ["ok"] * 4, monkeypatch)
    out = BatchRunner(b, "b1", root=tmp_path / "runs", sleep=lambda s: None, say=lambda s: None).run(prompts.load_tasks([bank]))
    assert out["outcomes"] == {"valid": 4}
    return tmp_path / "runs" / "b1"


def test_batch_scan_and_score_on_a_checked_bank(tmp_path, monkeypatch, capsys):
    bank = make_bank(tmp_path / "bank")
    run, lk, out = batch(tmp_path, bank, monkeypatch), tmp_path / "leaks.json", tmp_path / "s.json"
    assert leak.main([str(run), "--targets", str(bank), "--out", str(lk)]) in (0, 1)
    rep = json.loads(lk.read_text(encoding="utf-8"))
    assert rep["summary"]["n_records"] == 4 and not rep["summary"]["no_target"] and not rep["summary"]["not_scanned"]
    for mode, n in (("hidden_price", 2), ("stale_anchor", 1)):
        assert scoring.main(["--mode", mode, "--records", str(run / "records.jsonl"), "--targets", str(bank), "--leaks", str(lk),
                             "--out", str(out)]) == 0
        s = json.loads(out.read_text(encoding="utf-8"))
        (layers,) = s["arms"].values()
        assert layers[mode]["slices"]["all"]["n_records"] == n and not layers[mode]["left_out"]["no_target"]
        assert [b["labels_check"] for b in s["bank_checks"]] == ["skipped: the bank has no chain"]
        assert "check_bank passed" in capsys.readouterr().out


def test_no_label_is_read_from_a_bank_that_fails_the_check(tmp_path, monkeypatch, capsys):
    bank = make_bank(tmp_path / "bank")
    run = batch(tmp_path, bank, monkeypatch)
    p = bank / "targets" / "targets.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    label = next(x for x in rows[0]["targets"] if x["kind"] == "price_at_as_of")
    label["value"] = round(1 - label["value"], 4)  # a label edited by hand
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for target in (bank, p):  # the folder or the file: both are checked
        with pytest.raises(scoring.BankError, match="check_bank"):
            scoring.TargetIndex.load([target])
    args = ["--records", str(run / "records.jsonl"), "--targets", str(bank), "--mode", "hidden_price"]
    assert scoring.main([*args, "--allow-unscanned"]) == 2 and "is not the snapshot price" in capsys.readouterr().err
    assert leak.main([str(run), "--targets", str(bank)]) == 2
    assert h1.main(["fit", *args, "--cutoff", "2026-12-20T00:00:00Z", "--out", str(tmp_path / "h.json")]) in (1, 2)
    assert not (tmp_path / "h.json").exists()
    loose = tmp_path / "loose.jsonl"
    loose.write_bytes(p.read_bytes())
    with pytest.raises(scoring.BankError, match="cannot be checked"):
        scoring.TargetIndex.load([loose])
