"""Re-review of the TUNE eval (8 Dec), MUST 2 and MUST 3: the TUNE truth is written once with a record, evaluate
refuses a truth file without a matching record, an existing report is refused, and every truth read and evaluate run
is in an append-only, hash-chained log. No torch needed."""
import json
import types

import pytest

from implied.distill import tunetruth as TT
from implied.distill.manifest import sha256_file
from implied.forecaster import exclusions


@pytest.fixture
def case(tune_case):
    """Files as the three subcommands see them: freeze (format 2), predictions, OOF, contexts, dataset; no truth yet.
    (Prompt 52: built by the shared ``tune_case`` fixture, so the freeze is a real format-2 freeze.)"""
    return tune_case()


def _record(f, kalshi_db_sha256=TT.KALSHI_DB_SHA256):
    """The logged truth read (evaluate refuses a truth read that is not in the log, review_qwen_select B1)."""
    return f.read_truth(db_sha=kalshi_db_sha256)


def _evaluate(f, **over):
    return f.evaluate(**over)


def _events(f):
    return [e["event"] for e in TT.log_read(f.log)]


# ------------------------------------------------------------------ MUST 2: the truth record
def test_truth_record_holds_the_hashes_and_is_written_once(case, tmp_path):
    f = case
    rec = _record(f)
    assert rec["truth_sha256"] == sha256_file(f.truth) and rec["freeze_sha256"] == sha256_file(f.freeze)
    assert rec["contexts_sha256"] == sha256_file(f.contexts) and rec["tune_data_sha256"] == sha256_file(f.data)
    assert rec["kalshi_db_sha256"] == TT.KALSHI_DB_SHA256 and rec["n"] == 30 and rec["window"] == list(TT.TUNE_WINDOW)
    assert json.loads(f.record.read_text()) == rec
    before = f.truth.read_bytes()
    with pytest.raises(FileExistsError):
        _record(f)
    assert f.truth.read_bytes() == before


def test_evaluate_scores_recorded_truth_and_names_the_record(case, tmp_path):
    f = case
    _record(f)
    res = _evaluate(f)
    assert res["label"] == TT.LABEL and res["tune"]["n"] == 30
    assert res["truth_record"]["truth_sha256"] == sha256_file(f.truth)
    assert res["truth_record"]["record_sha256"] == sha256_file(f.record)
    assert json.loads(f.report.read_text()) == res


def test_evaluate_refuses_a_truth_file_without_a_record(case, tmp_path):
    f = case
    f.truth.write_text(json.dumps(f.truth_values))  # a hand-made truth file
    with pytest.raises(TT.TruthRefused, match="no record"):
        _evaluate(f)
    assert not f.report.exists()
    assert _events(f) == ["evaluate_refused"]  # refused on the hashes, before any truth value is parsed


@pytest.mark.parametrize("bad, field", [("truth", "truth_sha256"), ("freeze", "freeze_sha256"),
                                        ("contexts", "contexts_sha256"), ("data", "tune_data_sha256"),
                                        ("db", "kalshi_db_sha256"), ("tasks", "task_ids_sha256")])
def test_evaluate_refuses_a_record_that_does_not_match(case, tmp_path, bad, field):
    f = case
    _record(f, kalshi_db_sha256=None if bad == "db" else TT.KALSHI_DB_SHA256)
    if bad == "truth":  # one truth value edited after the read
        t = dict(f.truth_values, tu00=0.999)
        f.truth.write_text(json.dumps(t, indent=0, sort_keys=True))
    if bad == "freeze":
        f.freeze.write_text(f.freeze.read_text() + "\n")
    if bad == "contexts":
        f.contexts.write_text(f.contexts.read_text() + "\n")
    if bad == "data":
        f.data.write_text(f.data.read_text() + "\n")
    if bad == "tasks":
        f.tune = f.tune[:-1]
    with pytest.raises(TT.TruthRefused, match=field):
        _evaluate(f)
    assert not f.report.exists()


class _World:
    def __init__(self, prices):
        self.markets = {m: object() for m in prices}
        self.cache = types.SimpleNamespace(at=lambda m, ts, max_age: prices.get(m))


class _Scorer:
    def record(self, target):
        return object()


def _read(f, monkeypatch, prices=None):
    monkeypatch.setattr(exclusions, "load_exclusions",
                        lambda path=None: exclusions.Exclusions(frozenset(), frozenset(), frozenset()))
    if prices is None:
        prices = {r["target_id"]: 0.3 for r in f.ctx.values()}
    meta = {"split": "tune", "window": list(TT.TUNE_WINDOW)}
    return TT.record_tune_truth(f.ctx, meta, f.tune, "db", freeze_path=f.freeze, contexts_path=f.contexts,
                                tune_data_path=f.data, truth_path=f.truth, record_path=f.record, log_path=f.log,
                                tune_pred_path=f.pred, oof_paths=f.oof, data_path=f.data,
                                world=_World(prices), scorer=_Scorer())


def test_truth_read_is_logged_before_it_starts_and_runs_once(case, tmp_path, monkeypatch):
    f = case
    rec = _read(f, monkeypatch)
    assert json.loads(f.truth.read_text()) == {t: 0.3 for t in f.ctx}
    log = TT.log_read(f.log)
    assert [e["event"] for e in log] == ["truth_read_started", "truth_written"]
    assert log[0]["freeze_sha256"] == sha256_file(f.freeze) and log[1]["truth_sha256"] == rec["truth_sha256"]
    with pytest.raises(FileExistsError):
        _read(f, monkeypatch)
    assert _events(f)[-1] == "truth_read_refused"


def test_a_failed_truth_read_is_logged_and_leaves_no_truth_file(case, tmp_path, monkeypatch):
    f = case
    prices = {r["target_id"]: 0.3 for r in list(f.ctx.values())[:-1]}  # one target is not in the world
    with pytest.raises(TT.TruthRefused):
        _read(f, monkeypatch, prices)
    assert _events(f) == ["truth_read_started", "truth_read_failed"]
    assert not f.truth.exists() and not f.record.exists()


def test_a_truth_read_on_an_injected_world_cannot_be_scored(case, tmp_path, monkeypatch):
    f = case
    assert _read(f, monkeypatch)["kalshi_db_sha256"] is None
    with pytest.raises(TT.TruthRefused, match="kalshi_db_sha256"):
        _evaluate(f)


def test_truth_read_refuses_a_file_that_is_not_a_freeze(case, tmp_path, monkeypatch):
    f = case
    f.freeze.write_text("{}")
    with pytest.raises(TT.TruthRefused, match="not a freeze_inputs record"):
        _read(f, monkeypatch)


# ------------------------------------------------------------------ MUST 3: the log and the report
def test_evaluate_refuses_an_existing_report_and_logs_every_run(case, tmp_path):
    f = case
    _record(f)
    _evaluate(f)
    first = f.report.read_bytes()
    with pytest.raises(FileExistsError):
        _evaluate(f)
    assert f.report.read_bytes() == first
    log = TT.log_read(f.log)
    assert [e["event"] for e in log] == ["truth_read_started", "truth_written", "evaluate_started", "report_written",
                                         "evaluate_refused"]
    assert log[2]["truth_sha256"] == sha256_file(f.truth) and log[2]["tune_pred_sha256"] == sha256_file(f.pred)
    assert log[3]["report_sha256"] == sha256_file(f.report)
    assert [e["seq"] for e in log] == [0, 1, 2, 3, 4]


def test_a_second_report_under_another_name_is_refused_and_logged(case, tmp_path):
    f = case
    _record(f)
    _evaluate(f)
    with pytest.raises(TT.LookRefused, match="one look per candidate"):
        _evaluate(f, report_path=tmp_path / "again.json")
    assert not (tmp_path / "again.json").exists()
    assert _events(f) == ["truth_read_started", "truth_written", "evaluate_started", "report_written", "evaluate_refused"]


def test_the_log_is_only_appended_to_and_an_edit_is_detected(case, tmp_path):
    log = tmp_path / "x.log"
    TT.log_append(log, "a", n=1)
    one = log.read_text()
    TT.log_append(log, "b")
    TT.log_append(log, "c")
    assert log.read_text().startswith(one) and len(TT.log_read(log)) == 3
    lines = log.read_text().splitlines()
    log.write_text("\n".join([lines[0].replace('"n": 1', '"n": 2')] + lines[1:]) + "\n")
    with pytest.raises(ValueError, match="chain is broken"):
        TT.log_read(log)
    with pytest.raises(ValueError, match="chain is broken"):
        TT.log_append(log, "d")
    log.write_text("\n".join(lines[1:]) + "\n")  # the first line removed
    with pytest.raises(ValueError, match="chain is broken"):
        TT.log_read(log)


def test_evaluate_still_refuses_predictions_changed_after_the_freeze(case, tmp_path):
    f = case
    _record(f)
    f.pred.write_text(f.pred.read_text().replace('"p": 0.6', '"p": 0.7', 1))
    with pytest.raises(ValueError, match="changed after the freeze"):
        _evaluate(f)
    assert not f.report.exists() and _events(f) == ["truth_read_started", "truth_written", "evaluate_refused"]
