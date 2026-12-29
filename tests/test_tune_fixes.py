"""Prompt 52 (tune_fixes): rereview_tune MUST 1-3 and Manko's PR 2 findings 1-5, before any TUNE truth is read.
Each test fails on 7977490 + 0167635 (the code before this prompt). Synthetic data, no torch, no kalshi.db; the only
real file read is the TUNE contexts (inputs: tickers and labels, no truth), and only if present on this machine."""
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from implied.distill import d74, data as D, tunetruth as TT
from implied.distill.manifest import sha256_file
from implied.qwen_test import select as S

ROOT = Path(__file__).resolve().parents[1]
NOTES_RULE = Path(r"E:\priced-in-pc\qwen_train1_notes\d74_rule.py")
REAL_CONTEXTS = ROOT / "runs" / "distill_data" / "contexts_tune.json"


# ------------------------------------------------------------------ item 1: D-74 = the frozen rule, pinned
def test_d74_period_token_is_the_frozen_regex():
    assert d74.quantities("kalshi:KXLOSEREELECTIONDSEN-2026-0") == {("losses_sen_d", "20")}
    assert d74.quantities("kalshi:KXMEGATSUNAMICOMBO-27FEB-240H54S") == {("senate_seats", "27"), ("house_seats", "27")}
    assert d74.d74_pair("kalshi:KXLOSEREELECTIONDSEN-2026-0", "kalshi:KXLOSEPRIMARYSENATED-26NOV03-1") == ""


def test_d74_rule_is_the_committed_frozen_file_and_its_hash_is_pinned():
    from implied.distill import d74_rule_frozen as F

    assert d74.RULE_SHA256.startswith("79f048bfe9fd")
    assert d74.sha256_lf(d74.RULE_FILE) == d74.RULE_SHA256
    assert d74.quantities is F.quantities and d74.d74_pair is F.d74_pair and d74.excluded is F.excluded
    if NOTES_RULE.exists():  # the original frozen file on Arjun's PC
        assert NOTES_RULE.read_bytes() == d74.RULE_FILE.read_bytes()


def test_committed_d74_list_and_contexts_hash_are_pinned():
    assert d74.CONTEXTS_TUNE_SHA256.startswith("6ecdc4c4")
    assert d74.sha256_lf(d74.EXCLUDED_FILE) == d74.EXCLUDED_SHA256
    body = json.loads(d74.EXCLUDED_FILE.read_text(encoding="utf-8"))
    assert body["contexts_tune_sha256"].lower() == d74.CONTEXTS_TUNE_SHA256
    vals = list(body["excluded"].values())
    assert len(vals) == 14 and vals.count("fed") == 10 and vals.count("count") == 4


@pytest.mark.skipif(not REAL_CONTEXTS.exists(), reason="the TUNE contexts are gitignored (runs/)")
def test_real_tune_contexts_give_the_committed_14_on_shown_and_all_clues():
    from implied.distill.build import load_context_rows

    rows = load_context_rows(REAL_CONTEXTS)
    info = d74.pinned_excluded(rows, REAL_CONTEXTS)
    assert info["n"] == 14 and info["by"] == {"fed": 10, "count": 4} and d74.expected_counts_ok(info)
    assert info["max_clues_in_tune"] <= D.MAX_CLUES


def _fed_row(n_other, fed_strength):
    clues = [{"id": f"kalshi:KXIPO-26-{i}", "strength": 0.9, "question": "q", "price": 0.5} for i in range(n_other)]
    clues.append({"id": "kalshi:KXFEDDECISION-26SEP-H0", "strength": fed_strength, "question": "q", "price": 0.5})
    return {"target_id": "kalshi:KXFED-26OCT-T4.00", "clues": clues}


def test_d74_is_applied_to_the_shown_clues_only():
    """Manko finding 1: 41 clues, the Fed clue the weakest -> cap_context does not show it, so it is not a D-74 task."""
    row = _fed_row(D.MAX_CLUES, 0.1)
    assert len(D.cap_context(dict(row, question="t"))["clues"]) == D.MAX_CLUES
    assert d74.excluded_tasks({"t": row}) == {}
    assert d74.excluded_tasks_all_clues({"t": row}) == {"t": "fed"}
    assert d74.excluded_tasks({"t": _fed_row(D.MAX_CLUES, 0.95)}) == {"t": "fed"}  # strongest: shown


def test_shown_clue_order_is_the_order_cap_context_uses():
    row = {"question": "t", "clues": [{"id": f"c{i}", "strength": s, "question": f"q{i}", "price": 0.5}
                                      for i, s in enumerate([0.2, 0.9, 0.5, 0.9])]}
    assert d74.shown_clue_ids(row) == ["c1", "c3", "c2", "c0"]
    assert [c["question"] for c in D.cap_context(row)["clues"]] == ["q1", "q3", "q2", "q0"]


def test_pinned_set_refuses_more_than_max_clues_and_any_mismatch(tune_case, monkeypatch):
    f = tune_case(n_tune=3, freeze=False)
    assert d74.pinned_excluded(f.ctx, f.contexts)["n"] == 0
    over = {t: dict(r, clues=_fed_row(D.MAX_CLUES, 0.1)["clues"]) for t, r in f.ctx.items()}
    with pytest.raises(d74.D74Mismatch, match="MAX_CLUES"):
        d74.pinned_excluded(over, f.contexts)
    with pytest.raises(d74.D74Mismatch, match="TUNE contexts"):
        d74.pinned_excluded(f.ctx, f.data)  # another file
    fed = {t: dict(r, target_id="kalshi:KXFED-26OCT-T4.00",
                   clues=[{"id": "kalshi:KXFED-26SEP-T2.75", "strength": 1.0}]) for t, r in f.ctx.items()}
    with pytest.raises(d74.D74Mismatch, match="STOP"):  # computed 3, committed 0: never pick one
        d74.pinned_excluded(fed, f.contexts)
    f.excluded_file.write_text(f.excluded_file.read_text() + " ")
    with pytest.raises(d74.D74Mismatch, match="committed D-74 list"):
        d74.pinned_excluded(f.ctx, f.contexts)
    monkeypatch.setattr(d74, "RULE_SHA256", "0" * 64)
    with pytest.raises(d74.D74Mismatch, match="frozen D-74 rule"):
        d74.pinned_excluded(f.ctx, f.contexts)


def test_freeze_v2_holds_the_d74_set_and_the_input_hashes(tune_case):
    f = tune_case(ctx_fn=lambda i, t: {"target_id": "kalshi:KXFED-26OCT-T4.00" if i < 2 else f"kalshi:KXIPO-26-{i}",
                                       "as_of": 1_790_000_000, "event": f"KXE-{i}",
                                       "clues": [{"id": "kalshi:KXFED-26SEP-T2.75", "strength": 0.5}]})
    frz = json.loads(f.freeze.read_text())
    assert frz["format"] == 2 and frz["d74"]["excluded"] == {"tu00": "fed", "tu01": "fed"}
    assert frz["d74"]["rule_sha256"] == d74.RULE_SHA256 and frz["d74"]["applied_to"].startswith("shown")
    assert frz["inputs"]["contexts_sha256"] == sha256_file(f.contexts)
    assert frz["inputs"]["data_sha256"] == frz["inputs"]["tune_data_sha256"] == sha256_file(f.data)


def test_new_freeze_from_the_same_inputs_records_identical_hashes_or_refuses(tune_case):
    f = tune_case()
    old = json.loads(f.freeze.read_text())
    v1 = f.dir / "freeze_v1.json"
    v1.write_text(json.dumps({k: old[k] for k in ("written_before_truth", "data_sha256", "tune_pred", "oof")}))
    rec = TT.freeze_inputs(f.manifest, f.pred, f.oof, f.train, f.tune, f.dir / "v2.json", ctx_rows=f.ctx,
                           previous_freeze=v1, **f.inputs)
    assert rec["previous_freeze"]["identical"] == ["data_sha256", "oof_sha256", "tune_pred_sha256"]
    bad = json.loads(v1.read_text())
    bad["tune_pred"]["sha256"] = "0" * 64
    v1.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="tune_pred_sha256"):
        TT.freeze_inputs(f.manifest, f.pred, f.oof, f.train, f.tune, f.dir / "v3.json", ctx_rows=f.ctx,
                         previous_freeze=v1, **f.inputs)


# ------------------------------------------------------------------ item 4: freeze verified before the DB is opened
class _World:
    def __init__(self, prices):
        self.markets = {m: object() for m in prices}
        self.cache = types.SimpleNamespace(at=lambda m, ts, max_age: prices.get(m))


class _Scorer:
    def record(self, target):
        return object()


def _read_real_db_path(f, **over):
    """world=None: the real path, which would hash and open kalshi.db; the db path does not exist, so any refusal
    must come from the freeze checks that run first."""
    kw = dict(freeze_path=f.freeze, tune_pred_path=f.pred, oof_paths=f.oof, **f.inputs)
    kw.update(over)
    meta = {"split": "tune", "window": list(TT.TUNE_WINDOW)}
    return TT.read_tune_truth(f.ctx, meta, f.tune, f.dir / "no_such_kalshi.db", **kw)


@pytest.mark.parametrize("bad, match", [("pred", "predictions changed"), ("oof", "OOF files changed"),
                                        ("contexts", "inputs changed"), ("data", "inputs changed"),
                                        ("v1", "format"), ("empty", "not a freeze_inputs record")])
def test_truth_read_checks_the_freeze_before_opening_the_db(tune_case, bad, match):
    f = tune_case()
    if bad == "pred":
        f.pred.write_text(f.pred.read_text().replace('"p": 0.6', '"p": 0.61', 1))
    if bad == "oof":
        f.oof[1].write_text(f.oof[1].read_text().replace('"p": 0.5', '"p": 0.51', 1))
    if bad == "contexts":
        f.contexts.write_text(f.contexts.read_text() + "\n")
    if bad == "data":
        f.data.write_text(f.data.read_text() + "\n")
    if bad == "v1":
        frz = json.loads(f.freeze.read_text())
        frz.pop("format")
        f.freeze.write_text(json.dumps(frz))
    if bad == "empty":
        f.freeze.write_text("{}")
    with pytest.raises(TT.FreezeRefused, match=match):
        _read_real_db_path(f)


def test_the_unchanged_freeze_passes_and_only_then_the_db_is_hashed(tune_case):
    f = tune_case()
    with pytest.raises((FileNotFoundError, OSError)):  # all freeze checks passed; the next step hashes kalshi.db
        _read_real_db_path(f)


# ------------------------------------------------------------------ item 2: truth record; five inputs re-checked
def _record(f, kalshi_db_sha256_after=None):
    """The logged truth read (evaluate refuses a truth read that is not in the log, review_qwen_select B1)."""
    return f.read_truth(db_after=kalshi_db_sha256_after)


def _evaluate(f, **over):
    return f.evaluate(**over)


def test_truth_record_holds_kalshi_db_before_and_after_and_the_read_times(tune_case, monkeypatch):
    f = tune_case()
    from implied.forecaster import exclusions

    monkeypatch.setattr(exclusions, "load_exclusions",
                        lambda path=None: exclusions.Exclusions(frozenset(), frozenset(), frozenset()))
    meta = {"split": "tune", "window": list(TT.TUNE_WINDOW)}
    rec = TT.record_tune_truth(f.ctx, meta, f.tune, "db", freeze_path=f.freeze, contexts_path=f.contexts,
                               tune_data_path=f.data, truth_path=f.truth, record_path=f.record, log_path=f.log,
                               tune_pred_path=f.pred, oof_paths=f.oof, data_path=f.data,
                               world=_World({r["target_id"]: 0.3 for r in f.ctx.values()}), scorer=_Scorer())
    for k in ("kalshi_db_sha256_before", "kalshi_db_sha256_after", "read_started_utc", "read_at_utc",
              "truth_sha256", "freeze_sha256"):
        assert k in rec
    log = TT.log_read(f.log)
    assert log[0]["tune_pred_sha256"] == sha256_file(f.pred) and log[0]["data_sha256"] == sha256_file(f.data)


def test_evaluate_refuses_a_record_whose_db_changed_during_the_read(tune_case):
    f = tune_case()
    _record(f, kalshi_db_sha256_after="f" * 64)
    with pytest.raises(TT.TruthRefused, match="kalshi_db_sha256_after"):
        _evaluate(f)


def test_report_carries_the_hashes_of_all_five_inputs(tune_case):
    f = tune_case()
    _record(f)
    res = _evaluate(f)
    h = res["input_hashes"]
    assert h["tune_pred_sha256"] == sha256_file(f.pred) and h["truth_sha256"] == sha256_file(f.truth)
    assert h["oof_sha256"] == sorted(sha256_file(p) for p in f.oof)
    assert h["contexts_sha256"] == sha256_file(f.contexts) and h["data_sha256"] == sha256_file(f.data)
    assert h["freeze_sha256"] == sha256_file(f.freeze) and h["truth_record_sha256"] == sha256_file(f.record)
    assert res["sensitivity (D-74)"]["pins"]["rule_sha256"] == d74.RULE_SHA256
    assert res["truth_record"]["kalshi_db_sha256_before"] == TT.KALSHI_DB_SHA256


def test_evaluate_refuses_a_train_dataset_changed_after_the_freeze(tune_case):
    f = tune_case()
    _record(f)
    other = f.dir / "other.jsonl"
    other.write_text(f.data.read_text() + "\n")
    with pytest.raises(TT.FreezeRefused, match="data_sha256"):
        _evaluate(f, data_path=other)


# ------------------------------------------------------------------ item 3: the looks log
def test_the_looks_log_is_the_committed_eval_file():
    assert TT.LOOKS_LOG == ROOT / "eval" / "qwen_train1" / "tune_looks.log"


def _script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("distill_train_cli", ROOT / "scripts" / "distill" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_refuses_another_looks_log_and_requires_tune_pred_and_oof_for_tune_truth(tmp_path):
    mod = _script()
    common = ["--data", "d", "--tune-data", "d", "--contexts-tune", "c", "--freeze", "f", "--tune-truth", "t",
              "--truth-record", "r", "--tune-pred", "p", "--oof", "o0", "o1", "o2"]
    args = mod.parser().parse_args(["tune-truth", *common])
    assert Path(args.eval_log).resolve() == TT.LOOKS_LOG.resolve()
    args = mod.parser().parse_args(["evaluate", *common, "--report", "x", "--eval-log", str(tmp_path / "other.log")])
    with pytest.raises(SystemExit, match="tune_looks.log"):
        mod.cmd_evaluate(args)
    with pytest.raises(SystemExit):  # --tune-pred / --oof are required by tune-truth (freeze checked before the DB)
        mod.parser().parse_args(["tune-truth", *common[:-6]])


def test_require_committed_refuses_untracked_and_modified_files(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    log = repo / "tune_looks.log"
    log.write_text("a\n")
    with pytest.raises(TT.TruthRefused, match="not committed"):
        TT.require_committed([log], repo=repo)
    git("add", "tune_looks.log")
    git("commit", "-q", "-m", "look 1")
    TT.require_committed([log], repo=repo)
    log.write_text("a\nb\n")  # a look appended and not committed
    with pytest.raises(TT.TruthRefused, match="uncommitted"):
        TT.require_committed([log], repo=repo)


# ------------------------------------------------------------------ item 5: select reads the D-74 sensitivity
def _cands():
    caps = {"max_clues": 40, "question_chars": 160, "target_chars": 300}
    return {"status": "registered", "max_configs": 6, "tie_margin": 0.005, "candidates": [
        {"id": "C1", "model": "Qwen/Qwen3-1.7B", "params_b": 1.7, "target_mode": "soft", "polymarket_train": False,
         "caps": caps}]}


def _entry(gain=0.01, v12=0.01, sens=(0.01, 0.01), with_sens=True):
    rep = {"lambda_fit": {"lam": 0.5}, "tune": {"n": 20, "events": 2, "vs_B": {"mean": gain}, "vs_v1.2": {"mean": v12}}}
    if with_sens:
        rep["sensitivity (D-74)"] = {"rule": "frozen", "excluded_tasks": 3, "excluded_by": {"fed": 2, "count": 1},
                                     "result": {"n": 17, "events": 2, "vs_B": {"mean": sens[0]},
                                                "vs_v1.2": {"mean": sens[1]}}}
    return {"candidate_id": "C1", "status": "evaluated", "lambda_source": "train_oof", "tune_rows_sha256": "t" * 64,
            "tune_events": ["KXTUNEA-1", "KXTUNEB-1"],
            "run_manifest": {"adapter_sha256": "a" * 64, "head_sha256": "h" * 64,
                             "config": {"model_path": "E:/hf/models--Qwen--Qwen3-1.7B/x", "target_mode": "soft",
                                        "target_source": "realised_t7", "fold": -1}},
            "report": rep}


def test_select_records_futility_clearing_only_with_the_d74_tasks():
    res = S.select(_cands(), [_entry(sens=(0.01, -0.002))])
    d = res["sensitivity (D-74)"]
    assert res["spend_cohort_look_recommended"] is True
    assert d["futility_clears_without_d74_tasks"] is False and d["futility_clears_only_with_d74_tasks"] is True
    assert "only with" in d["text"] and d["excluded_tasks"] == 3
    d = S.select(_cands(), [_entry()])["sensitivity (D-74)"]
    assert d["futility_clears_without_d74_tasks"] is True and d["futility_clears_only_with_d74_tasks"] is False


def test_select_refuses_a_report_without_the_d74_sensitivity_or_v12():
    with pytest.raises(S.SelectionRefused, match="D-74"):
        S.select(_cands(), [_entry(with_sens=False)])
    e = _entry()
    del e["report"]["tune"]["vs_v1.2"]
    with pytest.raises(S.SelectionRefused, match="v1.2"):
        S.select(_cands(), [e])


# ------------------------------------------------------------------ item 6: missing v12_p is refused
def test_missing_v12_is_refused_not_dropped(tune_case):
    f = tune_case()
    tune = [dict(r) for r in f.tune]
    del tune[4]["v12_p"]
    with pytest.raises(TT.TruthRefused, match="v12_p"):
        TT.report(f.train, tune, {r["task_id"]: 0.5 for r in f.train}, {r["task_id"]: 0.6 for r in tune},
                  f.truth_values, {})
    with pytest.raises(TT.TruthRefused, match="v12_p"):
        TT.freeze_inputs(f.manifest, f.pred, f.oof, f.train, tune, f.dir / "v2.json", ctx_rows=f.ctx, **f.inputs)


# ------------------------------------------------------------------ item 7: no torch needed
def test_freeze_truth_and_d74_code_runs_without_torch(tune_case, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # "import torch" now raises ImportError
    monkeypatch.delitem(sys.modules, "implied.distill.trainer", raising=False)
    f = tune_case()  # freeze_inputs runs the OOF provenance check (TrainConfig, select_rows)
    _record(f)
    assert _evaluate(f)["tune"]["n"] == 30
    assert "implied.distill.trainer" not in sys.modules


def test_trainer_reexports_the_moved_names():
    pytest.importorskip("torch")
    from implied.distill import config as CF, trainer

    assert trainer.TrainConfig is CF.TrainConfig and trainer.select_rows is CF.select_rows


# ------------------------------------------------------------------ the committed format-2 freeze of C1
QT1 = ROOT / "eval" / "qwen_train1"


def test_committed_v2_freeze_has_the_v1_prediction_oof_and_data_hashes_and_the_14():
    old = json.loads((QT1 / "c1_tune_inputs_freeze.json").read_text(encoding="utf-8"))
    new = json.loads((QT1 / "c1_tune_inputs_freeze_v2.json").read_text(encoding="utf-8"))
    assert new["format"] == 2 and new["tune_pred"] == old["tune_pred"] and new["oof"] == old["oof"]
    assert new["data_sha256"] == old["data_sha256"] == new["inputs"]["data_sha256"] == new["inputs"]["tune_data_sha256"]
    assert new["tune_pred"]["sha256"].startswith("b44c98de") and new["inputs"]["contexts_sha256"] == d74.CONTEXTS_TUNE_SHA256
    committed = json.loads(d74.EXCLUDED_FILE.read_text(encoding="utf-8"))["excluded"]
    assert new["d74"]["excluded"] == committed and new["d74"]["by"] == {"fed": 10, "count": 4}
    assert new["d74"]["rule_sha256"] == d74.RULE_SHA256 and new["d74"]["max_clues_in_tune"] <= D.MAX_CLUES
    assert new["previous_freeze"]["sha256"] == "8f308b014788a3c68641167209470a4a62e5b0b7dc3c9b4252a2a478c72f6245"


_REAL = {"data": ROOT / "runs" / "distill_data" / "dataset.jsonl", "pred": ROOT / "runs" / "qwen_train1" / "c1_tune_pred.jsonl",
         "oof": [ROOT / "runs" / "distill_data" / f"v1_17b_soft_realised_oof{k}" / f"oof_fold{k}.jsonl" for k in range(3)]}


@pytest.mark.skipif(not all(p.exists() for p in [_REAL["data"], _REAL["pred"], REAL_CONTEXTS, *_REAL["oof"]]),
                    reason="C1's TUNE inputs are gitignored: present only on the machine that ran Prompt 31")
def test_committed_v2_freeze_matches_the_real_inputs():
    """The check tune-truth runs before it opens kalshi.db, on the real files (inputs only, no truth)."""
    from implied.distill.build import load_context_rows

    train, tune = TT.split_rows(D.load_rows(_REAL["data"]))
    frz = TT.check_freeze(QT1 / "c1_tune_inputs_freeze_v2.json", tune_rows=tune,
                          ctx_rows=load_context_rows(REAL_CONTEXTS), tune_pred_path=_REAL["pred"],
                          oof_paths=_REAL["oof"], data_path=_REAL["data"], tune_data_path=_REAL["data"],
                          contexts_path=REAL_CONTEXTS)
    assert frz["inputs"]["n_tune"] == 604 and len(train) == 3621
