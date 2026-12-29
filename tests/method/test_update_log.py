"""WS-4d: ``update-log`` computes what an update changed and writes it once to the hash chain."""

import copy
import json

import pytest
from runner_helpers import fake_backend, make_bank

from implied.method.bank import update_log as U
from implied.method.chain import Chain
from implied.method.runners import prompts
from implied.method.runners.batch import BatchRunner


def base():
    ev = [{"id": f"E{i}", "claim": f"c{i}", "log_lr": .1 * i, "enabled": True} for i in (1, 2, 3)]
    return {"record_id": "t|x", "as_of": "2026-12-12T00:00:00Z", "evidence": ev, "base_rate": {"p0": .4}, "q": .5, "change_log": [],
            "log": {"market_price_seen": .45}}


def updated():
    r = copy.deepcopy(base())
    r["evidence"][1]["log_lr"] = .9
    r["evidence"][2]["enabled"] = False
    r["evidence"].append({"id": "E4", "claim": "new", "log_lr": .3, "enabled": True})
    r.update(q=.6, change_log=[{"as_of": "x", "evidence_added": ["E4"], "evidence_removed": ["E3"], "evidence_changed": ["E2"],
                                "q_before": .5, "q_after": .6, "reason": "why"}])
    return r


def test_the_difference_is_computed_and_compared_with_the_models_own_entry():
    d = U.diff(base(), updated())
    assert (d["evidence_added"], d["evidence_removed"], d["evidence_changed"]) == (["E4"], ["E3"], ["E2"])
    assert (d["q_before"], d["q_after"], d["p0_before"], d["price_before"]) == (.5, .6, .4, .45)
    assert d["matches_change_log"] and d["reason"] == "why"
    for k, v in (("evidence_added", []), ("evidence_removed", ["E1"]), ("evidence_changed", []), ("q_before", .4), ("q_after", .7)):
        r = updated()
        r["change_log"][0][k] = v
        assert U.diff(base(), r)["mismatch"] == [k]
    r = updated()
    r["change_log"] = []
    assert U.diff(base(), r)["mismatch"] == ["not exactly one new change_log entry"]


@pytest.fixture
def batch(tmp_path, monkeypatch):
    bank = make_bank(tmp_path / "bank")
    b = BatchRunner(fake_backend(tmp_path / "home", ["ok"] * 4, monkeypatch), "b", root=tmp_path / "runs", sleep=lambda s: None, say=lambda s: None)
    b.run(prompts.load_tasks([bank]))
    f = bank / "tasks" / "forecast.jsonl"
    t = json.loads(f.read_text(encoding="utf-8"))
    rec = next(json.loads(x) for x in (tmp_path / "runs" / "b" / "records.jsonl").read_text(encoding="utf-8").split("\n")
               if x and json.loads(x)["record_id"].startswith(t["task_id"]))
    out = tmp_path / "upd"
    (out).mkdir()
    (out / "records.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    return bank, f, t, rec, out, tmp_path / "chain" / "c.jsonl"


def test_one_entry_per_update_and_none_twice(batch, capsys):
    bank, f, t, rec, out, chain = batch
    args = ["--bank", str(bank), "--batch", str(out), "--chain", str(chain)]
    assert U.cli_main(args) == 2 and "prior_record" in capsys.readouterr().out       # an as-of bank is no update bank
    prior = {**rec, "record_id": "old", "q": rec["q"] / 2, "as_of": "2026-12-10T00:00:00Z"}
    f.write_text(json.dumps({**t, "prior_record": prior}) + "\n", encoding="utf-8")
    assert U.cli_main([*args, "--dry-run"]) == 0 and not chain.exists()
    capsys.readouterr()
    for written in (1, 0):
        assert U.cli_main(args) == 0
        d = json.loads(capsys.readouterr().out)
        assert (d["written"], d["already_there"], d["no_record"]) == (written, 1 - written, 0)
    (e,) = Chain(chain).entries("change")
    assert Chain(chain).verify()["ok"] and e["key"] == rec["record_id"] and e["payload"]["prior_record_id"] == "old"
    assert e["payload"]["q_before"] == prior["q"] and e["payload"]["q_after"] == rec["q"] and not e["payload"]["matches_change_log"]


def test_a_record_made_again_or_a_prior_of_the_other_arm_is_refused(batch, capsys):
    bank, f, t, rec, out, chain = batch
    args = ["--bank", str(bank), "--batch", str(out), "--chain", str(chain)]
    f.write_text(json.dumps({**t, "prior_record": {**rec, "log": {**rec["log"], "runner_id": "local:x"}}}) + "\n", encoding="utf-8")
    assert U.cli_main(args) == 2 and "another arm" in capsys.readouterr().out and not chain.exists()
    prior = {**rec, "record_id": "old", "as_of": "2026-12-10T00:00:00Z"}
    f.write_text(json.dumps({**t, "prior_record": prior}) + "\n", encoding="utf-8")
    assert U.cli_main(args) == 0
    before = chain.read_bytes()
    f.write_text(json.dumps({**t, "prior_record": {**prior, "q": prior["q"] / 2}}) + "\n", encoding="utf-8")
    capsys.readouterr()
    assert U.cli_main(args) == 2 and "differ from their entry" in capsys.readouterr().out and chain.read_bytes() == before


def test_a_record_of_another_bank_is_refused(batch):
    bank, f, t, rec, out, chain = batch
    f.write_text(json.dumps({**t, "task_id": "forecast:kalshi:OTHER:x", "prior_record": rec}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a task of"):
        U.entries_for(bank, out)
