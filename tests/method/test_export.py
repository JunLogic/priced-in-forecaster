"""WS-8a: the exporter writes only market, resolver and rule targets, and refuses evaluation data and frontier output."""

import json
from collections import Counter
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest
from runner_helpers import fake_backend, make_bank

from implied.forecaster.exclusions import ExcludedEventError, load_exclusions
from implied.method import export as X, leak, seal, trainable
from implied.method.runners import prompts
from implied.method.runners.batch import BatchRunner


@pytest.fixture
def bank(tmp_path):
    return make_bank(tmp_path / "bank")


@pytest.fixture
def as_if_train(monkeypatch):
    """The fixture bank is live-dated, so every real export of it is refused; this lets the rest of the path run."""
    monkeypatch.setattr(trainable, "assert_trainable", lambda rows, where="": len(list(rows)))


@pytest.fixture
def local_batch(bank, tmp_path, monkeypatch):
    b = BatchRunner(fake_backend(tmp_path / "home", ["ok"] * 4, monkeypatch), "b", root=tmp_path / "runs", sleep=lambda s: None,
                    say=lambda s: None)
    b.run(prompts.load_tasks([bank]))
    d = tmp_path / "runs" / "b"
    lk = d / "leaks.json"
    leak.main([str(d), "--targets", str(bank), "--out", str(lk)])
    rep = json.loads(lk.read_text(encoding="utf-8"))
    for r in rep["records"]:
        r.update(flag=False, reasons=[], record_hash=None)
    lk.write_text(json.dumps(rep), encoding="utf-8")
    rows = [json.loads(x) for x in (d / "records.jsonl").read_text(encoding="utf-8").split("\n") if x]
    for r in rows:
        r["log"].update(model="qwen3:8b", runner_id="local:qwen3:8b")
        r["chain"] = {}
    p = tmp_path / "local.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return d / "records.jsonl", p, lk


def test_todays_banks_are_evaluation_only_and_refused(bank, tmp_path, capsys):
    assert X.main(["--bank", str(bank), "--train-before", "2027-01-01", "--out", str(tmp_path / "o")]) == 2
    assert "EvaluationOnlyError" in capsys.readouterr().err and not (tmp_path / "o").exists()


@pytest.mark.parametrize("kind, value, source", [
    ("price_at_as_of", 0.4, "model"), ("q", 0.4, "market_snapshot"), ("text", "a record", "frontier"),
    ("price_at_as_of", "0.4", "market_snapshot"), ("outcome", 2, "resolver"), ("violates", 1, "rule"),
    ("price_at_as_of", True, "market_snapshot")])
def test_a_target_is_a_number_or_yes_no_from_the_market_the_resolver_or_the_rule(kind, value, source):
    with pytest.raises(X.ExportError):
        X.Target(kind, value, source)


def test_frontier_records_are_refused_even_as_input(bank, local_batch, as_if_train):
    frontier, _, lk = local_batch
    with pytest.raises(X.ExportError, match="only a local model"):
        X.build([bank], "2027-01-01", [frontier], [lk])
    for m in ("claude-opus-5-5", "gpt-x", None, "openai/not-qwen", "qwen3-max", "qwen/qwen-max", "mistral-large-latest"):
        assert not X.is_local_model(m, "local:x")
    assert X.is_local_model("qwen3:8b", "local:qwen3:8b") and not X.is_local_model("ollama:qwen3:8b", "frontier:sonnet")


def test_rows_hold_no_model_number_and_the_label_is_the_market_price(bank, local_batch, as_if_train):
    _, local, lk = local_batch
    rows, n = X.build([bank], "2027-01-01", [local], [lk])
    agg = [r for r in rows if r["role"] == "aggregate"]
    assert len(agg) == 2 and n["train:aggregate"] == 2
    tg = {json.loads(x)["task_id"]: json.loads(x) for x in (bank / "targets" / "targets.jsonl").read_text(encoding="utf-8").split("\n") if x}
    for r in agg:
        want = next(s["value"] for s in tg[r["task_id"]]["targets"] if s["kind"] == "price_at_as_of")
        assert r["target"] == {"kind": "price_at_as_of", "value": want, "source": "market_snapshot"}
        assert not {"q", "q_raw", "log_lr"} & set(json.dumps(r["input"]).replace('"', " ").split())
        assert r["input"]["evidence"] and set(r["input"]["evidence"][0]) == {"claim", "source_url", "published_at"}
    assert all(r["target"] is None for r in rows if r["role"] == "write_record")
    assert not any(r["task_id"].startswith("stale_anchor") for r in rows)


def test_an_unscanned_or_flagged_record_gives_no_evidence(bank, local_batch, as_if_train):
    _, local, lk = local_batch
    rows, n = X.build([bank], "2027-01-01", [local])
    assert n["record_not_clean"] == 4 and not any(r["role"] == "aggregate" for r in rows)
    rep = json.loads(lk.read_text(encoding="utf-8"))
    next(r for r in rep["records"] if r["record_id"].startswith("hidden_price"))["flag"] = True
    lk.write_text(json.dumps(rep), encoding="utf-8")
    assert X.build([bank], "2027-01-01", [local], [lk])[1]["record_not_clean"] == 1


def test_confirm_rows_are_refused(bank, monkeypatch, as_if_train):
    monkeypatch.setattr(seal, "guard", lambda rows, *a, **k: rows)
    monkeypatch.setattr(seal, "is_confirm", lambda r: r.get("ticker") == "KXPOLW-28")
    with pytest.raises(X.ExportError, match="confirm-stream"):
        X.build([bank], "2027-01-01")


def test_the_split_is_chronological_and_a_cluster_is_never_in_both(bank, as_if_train, monkeypatch):
    assert {r["split"] for r in X.build([bank], "2026-12-12")[0]} == {"val"}
    assert {r["split"] for r in X.build([bank], "2026-12-13")[0]} == {"train"}
    from implied.method.bank import tasks
    real = tasks.read_tasks

    def two_dates(b, mode=None):
        ts = real(b, mode)
        ts[0] = {**ts[0], "as_of": "2026-12-01T00:00:00Z"}       # one task of the event is early: the rest leaves val
        return ts
    monkeypatch.setattr(tasks, "read_tasks", two_dates)
    rows, n = X.build([bank], "2026-12-05")
    train, val = ({r["cluster"] for r in rows if r["split"] == s} for s in ("train", "val"))
    assert train and not train & val and n["val_rows_dropped_cluster_in_train"] > 0


@pytest.mark.parametrize("relation, prices, bad", [
    ("ladder_above", [0.5, 0.515, 0.53], True), ("ladder_above", [0.07, 0.09], False), ("ladder_below", [0.09, 0.07], False),
    ("ladder_above", [0.6, 0.3, 0.1], False), ("ladder_above", [0.3, 0.31], False), ("ladder_above", [0.3, 0.4], True),
    ("ladder_below", [0.1, 0.5], False), ("ladder_below", [0.5, 0.1], True), ("mutually_exclusive", [0.5, 0.5], False),
    ("mutually_exclusive", [0.6, 0.5], True), ("other", [0.6, 0.5], None)])
def test_the_coherence_rule(relation, prices, bad):
    assert X.family_verdict(relation, prices) is bad


def test_main_writes_files_with_hashes_once(bank, tmp_path, as_if_train, capsys):
    out = tmp_path / "o"
    args = ["--bank", str(bank), "--train-before", "2027-01-01", "--out", str(out)]
    assert X.main(args) == 0
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert set(man["files"]) == {p.name for p in out.glob("*.jsonl")} and "train_write_record.jsonl" in man["files"]
    assert X.main(args) == 2 and "exists" in capsys.readouterr().err
    assert len(man["code_commit"]) == 40 and any(k.endswith("targets/targets.jsonl") for k in man["inputs"])


# ---- review of PR #49
def rows_of(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x]


def write(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def forecast_task(bank):
    return rows_of(bank / "tasks" / "forecast.jsonl")[0]["task_id"]


@pytest.mark.parametrize("resolved, cut, now, count", [
    ("2026-11-20T00:00:00Z", "2026-11-21", "2027-01-01", None), ("2026-11-20T00:00:00Z", "2026-11-20", "2027-01-01", "outcome_known_too_late"),
    ("2026-12-01T00:00:00Z", "2027-01-01", "2027-01-01", "outcome_known_too_late"),
    ("2026-11-20T00:00:00Z", "2026-11-21", "2026-11-19", "outcome_known_too_late"), (None, "2026-11-21", "2027-01-01", "outcome_without_a_date")])
def test_an_outcome_is_a_label_only_if_it_was_known_in_time(resolved, cut, now, count):
    got = {"value": 1, **({"resolved_at": resolved} if resolved else {})}
    y, why = X._outcome(got, True, date.fromisoformat(cut), datetime.fromisoformat(now).replace(tzinfo=timezone.utc))
    assert (y, why) == ((1.0, "") if count is None else (None, count))


def test_the_outcome_label_comes_from_the_resolver_not_from_the_model(bank, local_batch, as_if_train, tmp_path):
    _, local, lk = local_batch
    tid = forecast_task(bank)
    for at, want in (("2026-11-20T00:00:00Z", 1), ("2026-12-10T00:00:00Z", 0)):
        res = write(tmp_path / f"r{want}.jsonl", [{"task_id": tid, "kind": "outcome", "value": 1, "resolved_at": at}])
        rows, n = X.build([bank], "2027-01-01", [local], [lk], [res], now=datetime(2027, 1, 1, tzinfo=timezone.utc))
        got = [r for r in rows if r["task_id"] == tid and r["role"] == "aggregate"]
        assert len(got) == want and (want or n["outcome_known_too_late"] == 1)
        assert all(r["target"] == {"kind": "outcome", "value": 1.0, "source": "resolver"} for r in got)


def test_clusters_are_joint_over_banks(bank, as_if_train, tmp_path, monkeypatch):
    """The same event under another cluster name in a second bank (both happen weekly) must not be in both splits."""
    import runner_helpers as H
    from implied.method.bank import tasks
    monkeypatch.setattr(H, "BANK", "20261219T060000Z")
    other = H.make_bank(tmp_path / "bank2")
    p = other / "targets" / "targets.jsonl"
    write(p, [{**r, "cluster_id": "cluster:OTHER" + r["mode"]} for r in rows_of(p)])
    real = tasks.read_tasks
    monkeypatch.setattr(tasks, "read_tasks", lambda b, mode=None: [
        {**t, "as_of": "2026-12-19T00:00:00Z"} if t["bank_id"] == "20261219T060000Z" else t for t in real(b, mode)])
    monkeypatch.setattr("implied.method.scoring.check_banks", lambda ps: [])
    rows, n = X.build([bank, other], "2026-12-15")
    assert {r["split"] for r in rows} == {"train"} and n["val_rows_dropped_cluster_in_train"] > 0
    with pytest.raises(X.ExportError, match="already in another bank"):
        X.build([bank, bank], "2026-12-15")


def test_a_forecast_record_needs_a_clean_scan_and_dates_before_as_of_too(bank, local_batch, as_if_train):
    _, local, lk = local_batch
    tid = forecast_task(bank)
    evidence = lambda rows: next(r for r in rows if r["task_id"] == tid)["input"]["evidence"]  # noqa: E731
    assert evidence(X.build([bank], "2027-01-01", [local], [lk])[0])
    recs = rows_of(local)
    r = next(r for r in recs if r["record_id"].startswith(tid))
    old, r["evidence"][0]["published_at"] = r["evidence"][0]["published_at"], "2026-12-30T00:00:00Z"
    write(local, recs)
    rows, n = X.build([bank], "2027-01-01", [local], [lk])
    assert n["record_source_after_as_of"] == 1 and evidence(rows) is None
    r["evidence"][0]["published_at"] = old
    write(local, recs)
    rep = json.loads(lk.read_text(encoding="utf-8"))
    e = next(x for x in rep["records"] if x["record_id"].startswith(tid))
    for change in ({"flag": True}, {"flag": False, "scanned": False}):
        e.update(change)
        lk.write_text(json.dumps(rep), encoding="utf-8")
        rows, n = X.build([bank], "2027-01-01", [local], [lk])
        assert n["record_not_clean"] == 1 and evidence(rows) is None


@pytest.mark.parametrize("claim", ["Traders put this at {p:.2f}", "It stands at {c:.0f}% now", "Kalshi has it as likely", "Bettors on Polymarket agree"])
def test_evidence_that_states_the_price_is_dropped(bank, local_batch, as_if_train, claim):
    _, local, lk = local_batch
    recs = rows_of(local)
    r = next(r for r in recs if r["record_id"].startswith("hidden_price"))
    tid = r["record_id"].split("|")[0]
    p = next(g for g in rows_of(bank / "targets" / "targets.jsonl") if g["task_id"] == tid)["snapshot"]["price"]
    text = claim.format(p=p, c=100 * p)
    n_on = sum(e["enabled"] for e in r["evidence"])
    r["evidence"][0]["claim"] = r["base_rate"]["reference_class"] = text
    write(local, recs)
    rows, n = X.build([bank], "2027-01-01", [local], [lk])
    mine = [x for x in rows if x["task_id"] == tid]
    assert len(mine) == 2 and n["evidence_dropped_states_a_price"] == 1 and text not in json.dumps(mine)
    assert all(len(x["input"]["evidence"]) == n_on - 1 for x in mine)
    assert next(x for x in mine if x["role"] == "aggregate")["input"]["base_rate"]["reference_class"] is None


def test_disabled_evidence_and_invalid_or_double_records(bank, local_batch, as_if_train, tmp_path):
    _, local, lk = local_batch
    recs = rows_of(local)
    with pytest.raises(X.ExportError, match="invalid record"):
        X.build([bank], "2027-01-01", [write(tmp_path / "bad.jsonl", [{"record_id": "x"}])], [lk])
    other = write(tmp_path / "again.jsonl", [{**recs[0], "record_id": recs[0]["record_id"].split("|")[0] + "|again"}])
    with pytest.raises(X.ExportError, match="two records"):
        X.build([bank], "2027-01-01", [local, other], [lk])
    on, off = (SimpleNamespace(enabled=e, claim=c, source_url="https://e.org", published_at="2026-01-01") for e, c in ((True, "a"), (False, "b")))
    assert [e["claim"] for e in X._evidence(SimpleNamespace(evidence=[on, off]), [], Counter())] == ["a"]


def test_no_target_is_opened_before_every_task_row_is_checked(bank, monkeypatch, as_if_train):
    from implied.method.bank import tasks
    monkeypatch.setattr(seal, "is_confirm", lambda r: r.get("ticker") == "KXPOLW-28")
    monkeypatch.setattr(tasks, "read_targets", lambda b: pytest.fail("a target was opened"))
    with pytest.raises(X.ExportError, match="confirm-stream"):
        X.build([bank], "2027-01-01")


def test_listed_events_are_refused_as_row_twin_member_or_text(bank, local_batch, as_if_train):
    ev = sorted(load_exclusions().kalshi_events)[0]
    for row in ({"task_id": "t", "event_ticker": ev}, {"task_id": "t", "twin_snapshot": {f"{ev}-X": .5}}, {"task_id": "t", "denied_tickers": [ev]}):
        with pytest.raises(ExcludedEventError):
            X._check_rows([row], "x")
    _, local, lk = local_batch
    recs = rows_of(local)
    next(r for r in recs if r["record_id"].startswith("forecast"))["evidence"][0]["claim"] = f"see polymarket:{ev} and kalshi:{ev}"
    write(local, recs)
    with pytest.raises(ExcludedEventError):
        X.check_finished([{"x": f"kalshi:{ev}"}])
    rows, n = X.build([bank], "2027-01-01", [local], [lk])
    assert n["evidence_dropped_states_a_price"] == 1 and ev not in json.dumps(rows)      # a claim that names a venue is dropped before that


def test_a_bank_that_fails_its_check_is_refused(bank, as_if_train):
    p = bank / "targets" / "targets.jsonl"
    write(p, rows_of(p)[1:])
    with pytest.raises(ValueError, match="fails check_bank"):
        X.build([bank], "2027-01-01")


def test_an_input_with_a_price_field_stops_the_export():
    with pytest.raises(X.ExportError, match="holds"):
        X._no_prices({"a": [{"price": .4}]}, "x")


def test_a_bank_may_say_it_is_training_data_only_before_the_d49_date(bank):
    from implied.method.bank.tasks import Task
    t = rows_of(bank / "tasks" / "hidden_price.jsonl")[0]
    full = {"visible_price": None, "anchor": None, "family": None, "horizon_days": None, **t, "evaluation_only": False}
    with pytest.raises(ValueError, match="D-49"):
        Task(**full)
    early = {**full, "as_of": "2026-11-30T23:59:59Z"}
    with pytest.raises(ValueError, match="D-49"):
        Task(**early)                                            # as_of_ts still says December
    ok = Task(**{**early, "as_of_ts": 1796083199})
    assert trainable.assert_trainable([ok]) == 1 and Task(**{**early, "evaluation_only": True}).evaluation_only


@pytest.mark.parametrize("text, hit", [
    ("about 63 in 100", True), ("a 63 out of 100 chance", True), ("now 63pc", True), ("No trades at 37%", True), ("Manifold has it level", True),
    ("the Metaculus median is close", True), ("bookmakers make it favourite", True), ("The bill has 63 sponsors", False),
    ("163 in 100 districts", False), ("a manifest of 37 pages", False)])
def test_other_wordings_of_a_price_count_too(text, hit):
    assert X._says_price(text, [0.63]) is hit


def test_every_guard_is_wired_into_the_export(bank, as_if_train, monkeypatch):
    X.build([bank], "2027-01-01")
    for name in ("_no_prices", "check_finished", "_check_rows"):
        with monkeypatch.context() as m:
            m.setattr(X, name, lambda *a: (_ for _ in ()).throw(X.ExportError("stopped by the guard")))
            with pytest.raises(X.ExportError, match="stopped by the guard"):
                X.build([bank], "2027-01-01")
    ev = sorted(load_exclusions().kalshi_events)[0]
    with pytest.raises(ExcludedEventError):                      # an id in a text, not in a ticker field
        X._check_rows([{"task_id": "t", "question": f"see kalshi:{ev}"}], "x")
