"""WS-7b: the sealed confirm stream and the looks log (seal.py). Synthetic registry in a temporary repo root."""

import json
import shutil
from pathlib import Path

import pytest

from implied.method import cli, scoring, seal, split
from implied.method.bank import tasks as tasks_mod
from implied.method.leak import load_run

REAL_ROOT = seal.REPO_ROOT


def _clusters(want: str, n: int) -> list:
    out, i = [], 0
    while len(out) < n:
        c = f"cluster:EVT-{i}"
        if split.split_of(c) == want:
            out.append(c)
        i += 1
    return out


@pytest.fixture
def reg(tmp_path, monkeypatch):
    """A repo root with one candidate file: 3 explore and 3 confirm clusters, one question each."""
    root = tmp_path / "repo"
    cdir = root / "eval" / "method_v1" / "pilot"
    cdir.mkdir(parents=True)
    cands = []
    for c in _clusters(split.EXPLORE, 3) + _clusters(split.CONFIRM, 3):
        ev = c.split(":", 1)[1]
        cands.append({"cluster_id": c, "event_ticker": ev, "ticker": f"{ev}-T", "market_id": f"kalshi:{ev}-T",
                      "task_id": f"forecast:kalshi:{ev}-T:20261213T000000Z", "split": split.split_of(c),
                      "cluster_links": [f"event:{ev}"], "twin_events": []})
    cf = cdir / "pilot_pull_1_X.json"
    cf.write_text(json.dumps({"split_version": split.SPLIT_VERSION, "candidates": cands}), encoding="utf-8")
    cfg = json.loads(seal.CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["pinned_candidates"] = {"eval/method_v1/pilot/pilot_pull_1_X.json": seal._sha_file(cf)}
    cfg["drop_files"] = {}  # the committed D-90.1 drop file is not in this temporary repo
    cfgp = tmp_path / "seal.json"
    cfgp.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(seal, "REPO_ROOT", root)
    monkeypatch.setattr(seal, "CONFIG_PATH", cfgp)
    seal._REG.clear()
    seal.end_look()
    yield {"root": root, "cfg": cfgp, "file": cf, "explore": [c for c in cands if c["split"] == "explore"],
           "confirm": [c for c in cands if c["split"] == "confirm"]}
    seal.end_look()
    seal._REG.clear()


def _rec(c: dict, q=0.4) -> dict:
    return {"record_id": c["task_id"] + "_r1", "q": q, "mode": "forecast",
            "question": {"question_id": c["task_id"], "market_ticker": c["ticker"], "event_ticker": c["event_ticker"]},
            "log": {"runner_id": "t", "model": "m"}}


def _jsonl(p: Path, rows) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def _set_cfg(reg, **kw):
    cfg = json.loads(reg["cfg"].read_text(encoding="utf-8"))
    cfg.update(kw)
    reg["cfg"].write_text(json.dumps(cfg), encoding="utf-8")
    seal._REG.clear()


def _look(name, fn, *a):
    seal.begin_look(name, ["test", name])
    try:
        return fn(*a)
    finally:
        seal.end_look()


def test_confirm_batch_keeps_aggregate_records_and_chain_in_sealed_store(reg, tmp_path, monkeypatch):
    from implied.method.runners import batch, prompts
    from tests.method.runner_helpers import fake_backend, make_bank

    task = prompts.load_tasks([make_bank(tmp_path / 'bank')])[0]
    monkeypatch.setattr(seal, 'is_confirm', lambda row: row['task_id'] == task['task_id'])
    base = tmp_path / 'ordinary-runs'
    backend = fake_backend(tmp_path / 'fake', ['ok'], monkeypatch)
    runner = batch.BatchRunner(backend, 'fixture-confirm', root=base, say=lambda msg: None)
    summary = runner.run([task])
    assert summary['sealed'] and 'rates' not in summary
    assert not base.exists()
    private = seal.sealed_root() / 'runs'
    assert (private / 'fixture-confirm' / 'records.jsonl').is_file()
    assert (private / 'chain' / 'records.jsonl').is_file()
    with pytest.raises(seal.SealedContentError):
        scoring.load_batches([private / 'fixture-confirm'])


def test_pinned_empty_store_cannot_be_replaced_by_a_missing_store(reg):
    _set_cfg(reg, looks_head_pin={'seq': 0, 'hash': seal.GENESIS})
    with pytest.raises(seal.LogBrokenError, match='holds no looks log'):
        seal.check_log()


# ------------------------------------------------------------------ the committed config and the real registry
def test_committed_config_matches_split_and_pins_pull_1(monkeypatch):
    monkeypatch.setattr(seal, "REPO_ROOT", REAL_ROOT)
    seal._REG.clear()
    cfg = seal.load_config()
    assert cfg["split_version"] == split.SPLIT_VERSION and cfg["max_looks_per_unit"] == 1
    r = seal.registry(cfg)
    live = [p for p in cfg["pinned_candidates"] if "/live/" in p]  # the pilot's own pulls add to both counts (D-93.4)
    n_live = sum(c["split"] == "confirm" for p in live for c in json.loads((REAL_ROOT / p).read_text(encoding="utf-8"))["candidates"])
    confirm_tasks = sum(key.startswith('task:') for key in r['keys'])
    assert confirm_tasks == 70 + n_live  # Pulls 1-3 minus the D-90.1 M5 drop
    assert len(cfg["pinned_candidates"]) == 3 + len(live) and cfg["looks_head_pin"] is None  # committed after the one named look (D-90)
    assert len(r["dropped_clusters"]) == 34
    seal._REG.clear()


def test_registry_reads_and_hashes_live_candidate_packets(reg):
    file = reg['file'].parent / 'live' / 'pilot_pull_1_Y.json'
    file.parent.mkdir()
    trial = reg['confirm'][0] | {'task_id': 'fixture-live-forecast'}
    file.write_text(json.dumps({'split_version': split.SPLIT_VERSION, 'candidates': [trial]}), encoding='utf-8')
    registry = seal.registry()
    assert 'fixture-live-forecast' in registry['tasks']
    assert registry['files']['eval/method_v1/pilot/live/pilot_pull_1_Y.json'] == seal._sha_file(file)


# ------------------------------------------------------------------ refused without a look (content keyed)
def test_explore_reads_pass_confirm_reads_refused(reg, tmp_path):
    ex = _jsonl(tmp_path / "explore.jsonl", [_rec(c) for c in reg["explore"]])
    assert len(scoring.load_records([ex])[1]) == 3  # parsed (invalid records), not refused
    co = _jsonl(tmp_path / "confirm.jsonl", [_rec(reg["confirm"][0])])
    with pytest.raises(seal.SealedContentError, match="SEALED"):
        scoring.load_records([co])


def test_renamed_and_copied_sealed_file_still_refused(reg, tmp_path):
    co = _jsonl(tmp_path / "sealed" / "records.jsonl", [_rec(c) for c in reg["confirm"]])
    renamed = tmp_path / "explore_records_final.jsonl"
    co.rename(renamed)
    copied = tmp_path / "elsewhere" / "x.txt"
    copied.parent.mkdir()
    shutil.copy(renamed, copied)
    for p in (renamed, copied):
        with pytest.raises(seal.SealedContentError):
            scoring.load_records([p])


def test_confirm_record_mixed_into_explore_file_refused(reg, tmp_path):
    rows = [_rec(c) for c in reg["explore"]] + [_rec(reg["confirm"][1])]
    with pytest.raises(seal.SealedContentError, match="1 of 4"):
        scoring.load_records([_jsonl(tmp_path / "explore.jsonl", rows)])


def test_targets_resolutions_record_json_and_chain_lines_refused(reg, tmp_path):
    c = reg["confirm"][0]
    tgt = {"task_id": c["task_id"], "ticker": c["ticker"], "event_ticker": c["event_ticker"], "cluster_id": c["cluster_id"],
           "targets": [{"kind": "outcome", "value": 1}], "snapshot": {"price": 0.3}}
    _jsonl(tmp_path / "bank" / "targets" / "targets.jsonl", [tgt])
    with pytest.raises(seal.SealedContentError):
        tasks_mod.read_targets(tmp_path / "bank")
    with pytest.raises(seal.SealedContentError):
        scoring.load_resolutions([_jsonl(tmp_path / "res.jsonl", [{"task_id": c["task_id"], "kind": "outcome", "value": 1}])])
    chain_line = {"seq": 1, "kind": "resolution", "key": "k", "written_utc": "x", "payload": {"task_id": c["task_id"]},
                  "prev_hash": "0", "row_hash": "1"}
    with pytest.raises(seal.SealedContentError):
        scoring.load_resolutions([_jsonl(tmp_path / "chain.jsonl", [chain_line])])
    run = tmp_path / "some_batch" / "renamed_folder"
    run.mkdir(parents=True)
    (run / "record.json").write_text(json.dumps(_rec(c)), encoding="utf-8")
    with pytest.raises(seal.SealedContentError):
        load_run(run)
    # a task view (what the agent sees) is not sealed
    assert seal.classify({"task_id": c["task_id"], "ticker": c["ticker"]}) is None


def test_split_confirm_field_alone_is_sealed(reg, tmp_path):
    row = {"record_id": "other:X", "q": 0.5, "question": {"question_id": "other:X"}, "split": "confirm"}
    with pytest.raises(seal.SealedContentError):
        scoring.load_records([_jsonl(tmp_path / "r.jsonl", [row])])


# ------------------------------------------------------------------ one look succeeds and is logged
def test_one_look_succeeds_and_is_logged(reg, tmp_path):
    co = _jsonl(tmp_path / "confirm.jsonl", [_rec(c) for c in reg["confirm"]])
    rc = cli.main(["--look", "confirm-final-1", "check", str(co)])
    assert rc in (0, 1)  # the records are synthetic and fail L1; the read itself was allowed
    st = seal.check_log()
    looks = [e for e in st["entries"] if e["payload"].get("event") == "look"]
    assert len(looks) == 1
    p = looks[0]["payload"]
    assert p["name"] == "confirm-final-1" and "@" in p["who"] and p["when_utc"]
    assert p["command"][:3] == ["implied.method", "--look", "confirm-final-1"]
    assert {"git_head", "dirty", "seal_py_sha256"} <= set(p["code"])
    assert p["sources"][str(co)] == seal._sha_file(co) and len(p["data_sha256"]) == 64
    assert p["units"] == sorted(c["cluster_id"] for c in reg["confirm"]) and p["n_rows"] == 3
    assert seal.main(["verify"]) == 0
    # after the process's look ends, the same file is sealed again
    with pytest.raises(seal.SealedContentError):
        scoring.load_records([co])


def test_look_run_subcommand(reg, tmp_path):
    co = _jsonl(tmp_path / "confirm.jsonl", [_rec(reg["confirm"][0])])
    assert seal.main(["run", "via-run-cmd", "--", "check", str(co)]) in (0, 1)
    assert [e["payload"]["name"] for e in seal.check_log()["entries"]] == ["via-run-cmd"]


# ------------------------------------------------------------------ refused looks
def test_same_name_refused(reg, tmp_path):
    a = _jsonl(tmp_path / "a.jsonl", [_rec(reg["confirm"][0])])
    b = _jsonl(tmp_path / "b.jsonl", [_rec(reg["confirm"][1])])
    _look("look-a", scoring.load_records, [a])
    with pytest.raises(seal.LookRefused, match="already exists"):
        _look("look-a", scoring.load_records, [b])


def test_second_look_new_name_same_data_refused_unless_registered(reg, tmp_path):
    co = _jsonl(tmp_path / "confirm.jsonl", [_rec(c) for c in reg["confirm"]])
    _look("first-look", scoring.load_records, [co])
    with pytest.raises(seal.LookRefused, match="already opened"):
        _look("second-name", scoring.load_records, [co])
    # a superset or a copy under another name is the same data
    sup = _jsonl(tmp_path / "copy" / "more.jsonl", [_rec(c, 0.9) for c in reg["confirm"]] + [_rec(reg["explore"][0])])
    with pytest.raises(seal.LookRefused):
        _look("third-name", scoring.load_records, [sup])
    assert cli.main(["--look", "fourth-name", "check", str(co)]) == 2
    _set_cfg(reg, max_looks_per_unit=2)
    _look("registered-second", scoring.load_records, [co])
    with pytest.raises(seal.LookRefused):
        _look("third-after-two", scoring.load_records, [co])


def test_one_look_spans_several_reads_in_one_process(reg, tmp_path):
    a = _jsonl(tmp_path / "a.jsonl", [_rec(reg["confirm"][0])])
    b = _jsonl(tmp_path / "b.jsonl", [_rec(reg["confirm"][0])])
    seal.begin_look("two-reads", ["t"])
    scoring.load_records([a])
    scoring.load_records([b])
    seal.end_look()
    parts = [e["payload"]["part"] for e in seal.check_log()["entries"]]
    assert parts == [1, 2]


def test_look_without_name_refused(reg, tmp_path):
    co = _jsonl(tmp_path / "confirm.jsonl", [_rec(reg["confirm"][0])])
    assert cli.main(["--look"]) == 2
    assert cli.main(["check", str(co), "--look"]) == 2
    assert cli.main(["--look", "--x", "check", str(co)]) == 2
    assert cli.main(["--look=", "check", str(co)]) == 2
    assert seal.main(["run", "--", "check", str(co)]) == 2
    with pytest.raises(seal.LookRefused):
        seal.begin_look("", [])
    assert cli.main(["check", str(co)]) == 2  # no look: refused, exit 2


# ------------------------------------------------------------------ a damaged log refuses everything
def _one_look(reg, tmp_path):
    co = _jsonl(tmp_path / "confirm.jsonl", [_rec(c) for c in reg["confirm"]])
    ex = _jsonl(tmp_path / "explore.jsonl", [_rec(c) for c in reg["explore"]])
    _look("the-look", scoring.load_records, [co])
    return co, ex, Path(seal.check_log()["log"])


def test_deleted_log_refuses_everything(reg, tmp_path):
    co, ex, log = _one_look(reg, tmp_path)
    log.rename(log.with_name("moved_away.jsonl"))
    with pytest.raises(seal.LogBrokenError):
        scoring.load_records([ex])  # even explore records
    with pytest.raises(seal.LogBrokenError):
        _look("new-look", scoring.load_records, [co])
    assert seal.main(["verify"]) == 1


def test_edited_log_entry_refused(reg, tmp_path):
    co, ex, log = _one_look(reg, tmp_path)
    lines = log.read_text(encoding="utf-8").splitlines()
    e = json.loads(lines[0])
    e["payload"]["units"] = []  # hide the clusters it opened
    log.write_text(json.dumps(e) + "\n", encoding="utf-8")
    with pytest.raises(seal.LogBrokenError, match="verify failed"):
        _look("sneaky", scoring.load_records, [co])


def test_truncated_log_and_missing_witness_refused(reg, tmp_path):
    co, ex, log = _one_look(reg, tmp_path)
    log.write_text("", encoding="utf-8")
    with pytest.raises(seal.LogBrokenError, match="witness"):
        scoring.load_records([ex])
    root = Path(seal.sealed_root())
    (root / seal.WITNESS_FILE).rename(root / "w.bak")
    with pytest.raises(seal.LogBrokenError):
        scoring.load_records([ex])


def test_whole_store_deleted_caught_by_committed_pin(reg, tmp_path, monkeypatch):
    co, ex, log = _one_look(reg, tmp_path)
    head = seal.check_log()["head"]
    _set_cfg(reg, looks_head_pin={"seq": head[0], "hash": head[1]})
    assert seal.check_log()["head"] == head
    monkeypatch.setattr(seal, "SEALED_ROOT", tmp_path / "fresh_empty_store")
    with pytest.raises(seal.LogBrokenError, match="pins"):
        scoring.load_records([ex])


def test_owner_recovery_carries_old_looks(reg, tmp_path):
    co, ex, log = _one_look(reg, tmp_path)
    log.rename(log.with_name("lost.jsonl"))
    with pytest.raises(seal.LogBrokenError):
        scoring.load_records([ex])
    with pytest.raises(SystemExit):
        seal.main(["recover", "--reason", "test"])  # --owner is required
    # a lost log cannot tell recovery its looks: the owner restores the file first when a copy exists (SEALING.md)
    out = seal.recover("log was moved; copy unavailable")
    assert Path(out["new_log"]).is_file() and log.with_name("lost.jsonl").is_file()  # nothing deleted
    assert len(scoring.load_records([ex])[1]) == 3  # reads work again


def test_recovery_from_edited_log_keeps_the_look_count(reg, tmp_path):
    co, ex, log = _one_look(reg, tmp_path)
    lines = log.read_text(encoding="utf-8").splitlines()
    e = json.loads(lines[0])
    e["payload"]["who"] = "someone-else"
    log.write_text(json.dumps(e) + "\n", encoding="utf-8")
    out = seal.recover("edited by mistake")
    assert out["carried_looks"] == {"the-look": sorted(c["cluster_id"] for c in reg["confirm"])}
    with pytest.raises(seal.LookRefused):
        _look("after-recovery", scoring.load_records, [co])
    with pytest.raises(seal.LookRefused, match="already exists"):
        _look("the-look", scoring.load_records, [_jsonl(tmp_path / "x.jsonl", [_rec(reg["confirm"][0])])])


# ------------------------------------------------------------------ the registry itself
def test_edited_candidate_split_refuses(reg, tmp_path):
    d = json.loads(reg["file"].read_text(encoding="utf-8"))
    d["candidates"][-1]["split"] = "explore"  # try to unseal a confirm cluster
    (reg["file"].parent / "pilot_pull_2_Y.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(seal.SealError, match="split_of"):
        scoring.load_records([_jsonl(tmp_path / "r.jsonl", [_rec(reg["explore"][0])])])


def test_pinned_candidate_file_changed_or_missing_refuses(reg, tmp_path):
    ex = _jsonl(tmp_path / "r.jsonl", [_rec(reg["explore"][0])])
    reg["file"].rename(reg["file"].with_name("hidden.json.bak"))
    with pytest.raises(seal.SealError, match="missing"):
        scoring.load_records([ex])


def test_split_version_drift_refuses(reg, tmp_path):
    _set_cfg(reg, split_version="split-v1:another-seed:0.7")
    with pytest.raises(seal.SealError, match="split_version"):
        scoring.load_records([_jsonl(tmp_path / "r.jsonl", [_rec(reg["explore"][0])])])


# ------------------------------------------------------------------ writers
def test_run_folder_routes_confirm_tasks_to_sealed_store(reg, tmp_path):
    batch = tmp_path / "runs" / "b1"
    assert seal.run_folder(batch, {"task_id": reg["explore"][0]["task_id"]}) == batch
    got = seal.run_folder(batch, {"task_id": reg["confirm"][0]["task_id"], "ticker": reg["confirm"][0]["ticker"]})
    assert got == seal.sealed_root() / "runs" / "b1"
    from implied.method.runners.batch import RunDir
    assert RunDir(batch, {"task_id": reg["confirm"][0]["task_id"]}).path.parent == got


def test_unrelated_content_is_untouched(reg, tmp_path):
    rows = [{"record_id": "hidden_price:kalshi:FOO", "q": 0.2, "question": {"question_id": "x", "market_ticker": "FOO"}}]
    assert len(scoring.load_records([_jsonl(tmp_path / "r.jsonl", rows)])[1]) == 1
    assert not Path(seal.sealed_root()).exists() or not (Path(seal.sealed_root()) / seal.LOOKS_FILE).exists()
