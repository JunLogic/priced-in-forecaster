"""WS-8d: ``eval-local`` end to end on a fixture bank: a fake B batch, a stub model server on 127.0.0.1, no model, no network."""

import json
from pathlib import Path

import pytest
from runner_helpers import fake_backend, make_bank
from test_runner_local_tools import call, record_from_tools, stub  # noqa: F401 - stub is a fixture

from implied.method import eval_local as E, seal
from implied.method.runners import arms, local, prompts
from implied.method.runners.batch import BatchRunner

SNAP = {"id": "refresh-test", "sha256": "ab" * 32}
URL = "https://news.example.com/bill"


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    bank = make_bank(tmp_path / "bank")
    b = BatchRunner(fake_backend(tmp_path / "home", ["ok"] * 4, monkeypatch), "b", root=tmp_path / "runs", sleep=lambda s: None,
                    say=lambda s: None)
    assert b.run(prompts.load_tasks([bank]))["outcomes"] == {"valid": 4}
    f = tmp_path / "runs" / "b" / "batch.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["config"].update(arm="comparison", news_snapshot=SNAP)
    f.write_text(json.dumps(d), encoding="utf-8")
    out = tmp_path / "set.json"
    assert E.main(["freeze", "--name", "s1", "--bank", str(bank), "--b", str(f.parent), "--mode", "hidden_price", "--out", str(out)]) == 0
    return tmp_path, bank, f.parent, out


def run_args(tmp, out, url, *more, cutoff="2025-04-30"):
    return ["run", "--set", str(out), "--endpoint", url, "--model", "tiny", "--model-cutoff", cutoff, "--batch", "loc",
            "--root", str(tmp / "runs"), *more]


def test_freeze_names_the_tasks_and_hashes_and_holds_no_price_or_q(frozen):
    tmp, bank, b, out = frozen
    d = json.loads(out.read_text(encoding="utf-8"))
    assert len(d["task_ids"]) == 2 and all(x.startswith("hidden_price:") for x in d["task_ids"])
    assert d["news_snapshot"] == SNAP and set(d["bank"]["files"]) >= {"targets/targets.jsonl", "tasks/hidden_price.jsonl"}
    assert '"q"' not in out.read_text(encoding="utf-8") and "price\":" not in out.read_text(encoding="utf-8")
    assert E.main(["freeze", "--name", "s1", "--bank", str(bank), "--b", str(b), "--mode", "hidden_price", "--out", str(out)]) == 2


def test_run_scores_a_local_model_against_b(frozen, stub, monkeypatch, capsys):
    tmp, bank, b, out = frozen
    index = tmp / "index.sqlite"
    index.write_bytes(b"fixture")
    monkeypatch.setattr(arms, "registered_news", lambda sid: (str(Path(local.__file__).parents[3]), str(index), dict(SNAP)))
    monkeypatch.setattr(local.NewsSearch, "__call__",
                        lambda self, q, as_of=None: [{"url": URL, "title": "Committee passes bill", "snippet": "first seen 2026-11-20"}])
    one = [{"tool_calls": [call("base_rate", question="Will the bill pass?", horizon_days=30, category="politics")]},
           {"tool_calls": [call("news_search", query="bill committee")]}, record_from_tools(URL)]
    s = stub(one * 2)
    assert E.main(run_args(tmp, out, s.url)) == 0, capsys.readouterr().err
    rep = json.loads((tmp / "runs" / "loc" / "eval_report.json").read_text(encoding="utf-8"))
    p = rep["paired"]["hidden_price"]
    assert p["n_common_tasks"] == 2 and p["ci95"] is None and "SMOKE" in p["label"]
    assert rep["local_arm"] != rep["b_arm"] and set(rep["arms"]) == {rep["local_arm"], rep["b_arm"]}
    rows = {a: {r["task_id"]: r["loss"]["kl"]["agent"] for r in rep["score"]["arms"][a]["hidden_price"]["rows"]} for a in rep["arms"]}
    want = sum(rows[rep["local_arm"]][t] - rows[rep["b_arm"]][t] for t in rows[rep["b_arm"]]) / 2
    assert p["diff"] == pytest.approx(want) and want != 0        # the sign is local minus B
    md = (tmp / "runs" / "loc" / "eval_report.md").read_text(encoding="utf-8")
    assert "not a pass/fail" in md and "0.03" in md
    n = len(s.requests)
    assert E.main(run_args(tmp, out, s.url, "--score-only")) == 0 and len(s.requests) == n


def test_run_refuses_a_changed_set_and_a_model_that_could_know_the_answers(frozen, capsys):
    tmp, bank, b, out = frozen
    assert E.main(run_args(tmp, out, "http://127.0.0.1:9", cutoff="2026-12-12")) == 2
    assert "could know the answers" in capsys.readouterr().err
    rec = b / "records.jsonl"
    old = rec.read_bytes()
    rec.write_bytes(old + b"\n")
    assert E.main(run_args(tmp, out, "http://127.0.0.1:9")) == 2 and "records" in capsys.readouterr().err
    rec.write_bytes(old)
    t = bank / "targets" / "targets.jsonl"
    t.write_bytes(t.read_bytes() + b"\n")
    assert E.main(run_args(tmp, out, "http://127.0.0.1:9")) == 2 and "bank" in capsys.readouterr().err


def test_sealed_folders_and_unequal_tools_are_refused(frozen, capsys):
    tmp, bank, b, out = frozen
    sealed = make_bank(seal.sealed_root() / "banks" / "x")
    with pytest.raises(E.SetError, match="sealed store"):
        E.freeze("s", sealed, b, "hidden_price")
    f = b / "batch.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["config"]["arm"] = "live"
    f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(E.SetError, match="comparison arm"):
        E.freeze("s", bank, b, "hidden_price")
    with pytest.raises(E.SetError, match="cannot be scored"):
        E.freeze("s", bank, b, "forecast")


# ---- review of PR #49
@pytest.fixture
def news(frozen, monkeypatch):
    index = frozen[0] / "index.sqlite"
    index.write_bytes(b"fixture")
    monkeypatch.setattr(arms, "registered_news", lambda sid: (str(Path(local.__file__).parents[3]), str(index), dict(SNAP)))
    monkeypatch.setattr(local.NewsSearch, "__call__",
                        lambda self, q, as_of=None: [{"url": URL, "title": "Committee passes bill", "snippet": "first seen 2026-11-20"}])


GOOD = [{"tool_calls": [call("base_rate", question="Will the bill pass?", horizon_days=30, category="politics")]},
        {"tool_calls": [call("news_search", query="bill committee")]}, record_from_tools(URL)]


def test_a_batch_with_other_tools_or_another_model_is_not_scored(frozen, stub, news, capsys):
    tmp, bank, b, out = frozen
    s = stub(GOOD * 2)
    assert E.main(run_args(tmp, out, s.url)) == 0, capsys.readouterr().err
    f = tmp / "runs" / "loc" / "batch.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    assert d["config"]["arm"] == "comparison"
    for k, v in (("arm", "live"), ("model", "big"), ("method_version", "method-v0.1"), ("skill_sha256", "x"), ("denylist_version", "x"),
                 ("news_snapshot", {"sha256": "x"})):
        f.write_text(json.dumps({**d, "config": {**d["config"], k: v}}), encoding="utf-8")
        assert E.main(run_args(tmp, out, s.url, "--score-only")) == 2, k
        assert "B" in capsys.readouterr().err
    own = ["b" if x == "loc" else x for x in run_args(tmp, out, s.url, "--score-only")]
    assert E.main(own) == 2 and "own batch" in capsys.readouterr().err
    assert E.main(run_args(tmp, out, s.url, "--max-runs", "0")) == 2


def test_the_default_cap_leaves_a_spare_run_and_the_report_shows_coverage(frozen, stub, news, monkeypatch, capsys):
    tmp, bank, b, out = frozen
    seen, real = [], local.main
    monkeypatch.setattr(local, "main", lambda argv: seen.append(argv) or real(argv))
    s = stub(GOOD * 2)
    assert E.main(run_args(tmp, out, s.url)) == 0, capsys.readouterr().err
    assert seen[0][seen[0].index("--max-runs") + 1] == "4"
    md = (tmp / "runs" / "loc" / "eval_report.md").read_text(encoding="utf-8")
    # asked, valid, L1 failures, scored. All fail L1 here for one reason: the fake B batch logged no news snapshot
    assert md.count("| 2 | 2 | 2 | 2 | hidden_price |") == 2


def test_l1_reads_each_arms_own_tool_outputs(frozen, stub, news, monkeypatch, capsys):
    """Both arms use one folder name per task: the recheck once gave every record the LAST batch's outputs."""
    from implied.method import l1, scoring as sc
    tmp, bank, b, out = frozen
    assert E.main(run_args(tmp, out, stub(GOOD * 2).url)) == 0, capsys.readouterr().err
    loc, seen = tmp / "runs" / "loc", {}
    recs = sc.load_records([b / "records.jsonl", loc / "records.jsonl"])[0]
    monkeypatch.setattr(l1, "check_records", lambda items, outputs: seen.update(outputs) or {"records": []})
    for order in ([b, loc], [loc, b]):
        sc.l1_failures(recs, sc.load_batches(order))
        for r in recs:
            own = loc if r.log.model == "tiny" else b
            assert seen[r.record_id] == l1.outputs_for_batch(own, [r.model_dump(mode="json")])[r.record_id]


def test_a_model_without_a_valid_record_is_reported_as_0_of_n(frozen, stub, news, capsys):
    tmp, bank, b, out = frozen
    s = stub([{"content": "no"}] * 40)
    assert E.main(run_args(tmp, out, s.url)) == 1, capsys.readouterr().err
    assert "0 of 2" in capsys.readouterr().out and (tmp / "runs" / "loc" / "eval_report.json").exists()


def test_b_with_two_models_and_a_changed_transcript_are_refused(frozen, capsys):
    tmp, bank, b, out = frozen
    t = sorted(p for p in b.glob("*/*.jsonl"))[0]
    old = t.read_bytes()
    t.write_bytes(old + b"\n")
    assert E.main(run_args(tmp, out, "http://127.0.0.1:9")) == 2 and "transcripts" in capsys.readouterr().err
    t.write_bytes(old)
    p = b / "records.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x]
    next(r for r in rows if r["record_id"].startswith("hidden_price"))["log"]["model"] = "fallback"
    for r in rows:
        r.pop("chain", None)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(E.SetError, match="not one arm"):
        E.freeze("s2", bank, b, "hidden_price")


@pytest.mark.parametrize("first", [True, False])
def test_the_difference_is_local_minus_b_whatever_the_name_order(frozen, monkeypatch, first):
    from implied.method import scoring as sc
    tmp, bank, b, out = frozen
    s = json.loads(out.read_text(encoding="utf-8"))
    real, loc = sc.score, tmp / "loc"
    loc.mkdir()
    rows = [json.loads(x) for x in (b / "records.jsonl").read_text(encoding="utf-8").split("\n") if x]
    for r in rows:
        r["log"].update(runner_id="local:tiny", model="tiny")
        r.pop("chain", None)
    (loc / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (loc / "l.json").write_text(json.dumps({"records": []}), encoding="utf-8")

    def score(records, *a, **k):
        rep = real(records, *a, **k)
        arm = {sc.arm_of(r) for r in records}
        assert all(r.record_id.split("|")[0] in s["task_ids"] for r in records)
        bs = next(iter(arm - {"local:tiny"}))
        key = f"local:tiny vs {bs}" if first else f"{bs} vs local:tiny"
        rep["paired"] = {"hidden_price": {key: {"diff": 1.0 if first else -1.0, "ci95": [.5, 2.0] if first else [-2.0, -.5], "loss": "kl",
                                                "n_common_tasks": 2, "n_clusters": 1, "label": ""}}}
        return rep
    monkeypatch.setattr(sc, "score", score)
    p = E.compare(s, loc, loc / "l.json", loc / "l.json")["paired"]["hidden_price"]
    assert p["diff"] == 1.0 and p["ci95"] == [.5, 2.0]


def test_the_report_says_when_the_runner_versions_differ_and_counts_invalid_lines(frozen, stub, news, capsys):
    tmp, bank, b, out = frozen
    s = stub(GOOD * 2)
    assert E.main(run_args(tmp, out, s.url)) == 0, capsys.readouterr().err
    loc = tmp / "runs" / "loc"
    assert "runner versions differ" not in (loc / "eval_report.md").read_text(encoding="utf-8")
    d = json.loads((loc / "batch.json").read_text(encoding="utf-8"))
    d["config"]["runner_version"] = "runner-v9"
    (loc / "batch.json").write_text(json.dumps(d), encoding="utf-8")
    with open(loc / "records.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write('{"record_id": "x"}\n')
    assert E.main(run_args(tmp, out, s.url, "--score-only")) == 0
    md = (loc / "eval_report.md").read_text(encoding="utf-8")
    assert "runner versions differ" in md and "runner-v9" in md and "no valid record: 1." in md


def test_freeze_refuses_a_task_that_is_not_in_the_bank(frozen, monkeypatch):
    tmp, bank, b, out = frozen
    gone = json.loads(out.read_text(encoding="utf-8"))["task_ids"][0]
    real = prompts.load_tasks
    monkeypatch.setattr(prompts, "load_tasks", lambda banks: [t for t in real(banks) if t["task_id"] != gone])
    with pytest.raises(E.SetError, match="1 of them are not in the bank"):
        E.freeze("s", bank, b, "hidden_price")
