"""Prompt 31 (qwen_train1): trainer device placement fix, the D-74 sensitivity rule, the TUNE truth reader and the
TUNE report (review_qwen items 1, 2, 5, 9). Prompt 52: only the device test needs torch (the rest run without it)."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from implied.distill import config as TR, d74, tunetruth as TT  # TrainConfig / select_rows without torch
from implied.distill.manifest import sha256_file
from implied.forecaster import exclusions


def test_build_moves_the_lora_model_to_the_training_device(monkeypatch):
    """Regression (7 Dec, first GPU run): _build left the bf16 model on the CPU while batches went to cuda:0."""
    pytest.importorskip("torch")
    from implied.distill import trainer as TR

    moved = []

    class Fake:
        config = types.SimpleNamespace(hidden_size=8)

        def __init__(self, name):
            self.name = name

        def to(self, device):
            moved.append((self.name, device))
            return self

    monkeypatch.setattr(TR, "load_model", lambda path, device, quant4=False: (Fake("model"), object()))
    fake_peft = types.SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=lambda lm, lora: lm)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(TR, "ValueHead", lambda *a, **k: Fake("head"))
    cfg = types.SimpleNamespace(model_path="m", quant4=False, grad_checkpointing=False, lora_r=4, lora_alpha=8,
                                lora_dropout=0.0, anchor_b=True)
    TR._build(cfg, "cuda")
    assert moved == [("model", "cuda"), ("head", "cuda")]
    moved.clear()
    cfg.quant4 = True  # an NF4 base is placed by device_map and must not be moved
    TR._build(cfg, "cuda")
    assert moved == [("head", "cuda")]
    moved.clear()
    cfg.quant4 = False
    TR._build(cfg, "cpu")  # CPU runs go through the same path and name the device they were asked for
    assert moved == [("model", "cpu"), ("head", "cpu")]


def test_d74_fed_pairs():
    assert d74.d74_pair("kalshi:KXFEDDECISION-26JUN-H0", "kalshi:KXFED-26DEC-T4.25") == "fed"
    assert d74.d74_pair("kalshi:KXRATEHIKE-26-1", "kalshi:KXFEDCHGCOUNT-27-8") == "fed"
    assert d74.d74_pair("kalshi:KXCBRATEHIKE-27-FED", "kalshi:KXFEDCUT-26") == "fed"
    assert d74.d74_pair("kalshi:KXCBRATEHIKE-27-ECB", "kalshi:KXFEDCUT-26") == ""
    assert d74.d74_pair("kalshi:KXFEDDECISION-26JUN-H0", "kalshi:KXFEDDISSENTYEAR-26-7") == ""
    assert d74.d74_pair("kalshi:KXNEXTATLFED-26", "kalshi:KXFEDGOVNOM-27-KHAS") == ""


def test_d74_count_pairs_need_the_same_quantity_and_period():
    assert d74.d74_pair("kalshi:KXSENATESEATSD-27-54", "kalshi:KXSENATESEATSR-27-47") == "count"
    assert d74.d74_pair("kalshi:KXMEGATSUNAMICOMBO-27FEB-240H54S", "kalshi:KXSENATESEATSD-27-54") == "count"
    assert d74.d74_pair("kalshi:KXSENATESEATSD-27-54", "kalshi:KXSENATESEATSD-29-54") == ""  # another election
    assert d74.d74_pair("kalshi:KXHOUSESEATSD-29-235", "kalshi:KXSENATESEATSD-29-50") == ""  # another chamber
    # the frozen rule (qwen_train1_notes/d74_rule.py, Prompt 52 MUST 1) reads the period as the first two digits:
    # "2026" -> "20", so this pair is NOT a same-period count pair (Prompt 31's rewrite read "26" and said "count")
    assert d74.d74_pair("kalshi:KXLOSEREELECTIONDSEN-2026-0", "kalshi:KXLOSEPRIMARYSENATED-26NOV03-1") == ""
    assert d74.d74_pair("kalshi:KXLOSEREELECTIONDSEN-2026-0", "kalshi:KXLOSEPRIMARYSENATED-2026-1") == "count"
    assert d74.d74_pair("kalshi:KXSPAINANYSEAT-26-POD", "kalshi:KXSPAINANYSEAT-26-ADA") == ""
    assert d74.excluded("kalshi:KXFED-26OCT-T4.00", ["kalshi:KXIPO-26-X", "kalshi:KXFED-26SEP-T2.75"]) == "fed"
    assert d74.excluded("kalshi:KXFED-26OCT-T4.00", []) == ""


def test_d74_flags_tasks_from_context_clues():
    ctx = {"a": {"target_id": "kalshi:KXFED-26OCT-T4.00",
                 "clues": [{"id": "kalshi:KXFEDDECISION-26SEP-H0", "strength": 0.5}]},
           "b": {"target_id": "kalshi:KXFED-26OCT-T4.00", "clues": [{"id": "kalshi:KXIPO-26-X", "strength": 0.5}]},
           "c": {"target_id": "kalshi:KXIPO-26-X", "clues": []}}
    assert d74.excluded_tasks(ctx) == {"a": "fed"}


def _rows(rng):
    train = [{"task_id": f"tr{i:02d}", "event_id": f"e{i % 7}", "b": 0.4, "split": "train", "target_source": "realised_t7",
              "target_p": float(rng.uniform(.05, .95))} for i in range(42)]
    tune = [{"task_id": f"tu{i:02d}", "event_id": f"f{i % 9}", "b": 0.4, "split": "tune", "v12_p": 0.45}
            for i in range(30)]
    return train, tune


def test_report_has_the_d74_sensitivity_with_the_same_lambda_and_bootstrap():
    rng = np.random.default_rng(0)
    train, tune = _rows(rng)
    oof = {r["task_id"]: 0.5 for r in train}
    preds = {r["task_id"]: 0.6 for r in tune}
    truth = {r["task_id"]: float(rng.uniform(.05, .95)) for r in tune}
    res = TT.report(train, tune, oof, preds, truth, {"tu00": "fed", "tu01": "count", "tu02": "fed", "zz": "fed"})
    sens = res["sensitivity (D-74)"]
    assert res["label"] == "TUNE, model selection, not a test"
    assert sens["excluded_tasks"] == 3 and sens["excluded_by"] == {"fed": 2, "count": 1}
    assert sens["result"]["n"] == 27 and res["tune"]["n"] == 30
    assert sens["result"]["lam"] == res["tune"]["lam"] == res["lambda_fit"]["lam"]
    assert "vs_v1.2" in sens["result"] and "vs_B" in sens["result"]


# ------------------------------------------------------------------ freeze + OOF provenance
def _fold_runs(tmp_path, train, cfg_over=None, data_sha="d" * 64, folds=3):
    base = dict(model_path="m", data="x.jsonl", out="o", target_mode="soft", target_source="realised_t7", seed=0,
                lora_r=16, lr=1e-4, head_lr=1e-3, epochs=2, max_steps=0, micro_batch=1, grad_accum=16,
                max_prompt_tokens=4096, skip_overlong=False, save_every=50, warmup_steps=10, fold=-1, folds=0,
                fold_seed=0, device="auto", quant4=False, limit_rows=0, grad_checkpointing=True)
    main = tmp_path / "main"
    main.mkdir()
    (main / "run_manifest.json").write_text(json.dumps({"config": base, "data_sha256": "d" * 64,
                                                        "adapter_sha256": "a" * 64, "head_sha256": "h" * 64}))
    paths = []
    for k in range(folds):
        cfg = dict(base, fold=k, folds=3, fold_seed=0, out=f"o{k}", **(cfg_over or {}))
        d = tmp_path / f"oof{k}"
        d.mkdir()
        (d / "run_manifest.json").write_text(json.dumps({"config": cfg, "data_sha256": data_sha, "adapter_sha256": str(k)}))
        c = TR.TrainConfig(**{kk: v for kk, v in cfg.items() if kk in TR.TrainConfig.__dataclass_fields__})
        _, held = TR.select_rows(c, train)
        p = d / f"oof_fold{k}.jsonl"
        p.write_text("".join(json.dumps({"task_id": r["task_id"], "p": 0.5, "fallback": False}) + "\n" for r in held))
        paths.append(p)
    return main / "run_manifest.json", paths


def _preds(tmp_path, tune):
    p = tmp_path / "tune_pred.jsonl"
    p.write_text("".join(json.dumps({"task_id": r["task_id"], "p": 0.6, "fallback": i < 3}) + "\n"
                         for i, r in enumerate(tune)))
    return p


def _freeze_kw(tune_case, tune):
    """The contexts / dataset arguments of a format-2 freeze (Prompt 52), with the D-74 pins on synthetic contexts."""
    f = tune_case(n_tune=len(tune), freeze=False, sub="inputs")
    return dict(ctx_rows=f.ctx, **f.inputs)


def test_freeze_checks_oof_provenance_and_is_written_once(tmp_path, tune_case):
    train, tune = _rows(np.random.default_rng(1))
    man, oofs = _fold_runs(tmp_path, train)
    pred = _preds(tmp_path, tune)
    kw = _freeze_kw(tune_case, tune)
    rec = TT.freeze_inputs(man, pred, oofs, train, tune, tmp_path / "freeze.json", **kw)
    assert rec["written_before_truth"] and len(rec["oof"]) == 3 and rec["format"] == 2
    assert rec["tune_pred"]["sha256"] == sha256_file(pred) and rec["tune_pred"]["fallback_rate"] == pytest.approx(0.1)
    with pytest.raises(FileExistsError):
        TT.freeze_inputs(man, pred, oofs, train, tune, tmp_path / "freeze.json", **kw)


@pytest.mark.parametrize("bad", ["epochs", "data", "missing_fold", "in_sample"])
def test_freeze_refuses_oof_files_that_are_not_the_registered_folds(tmp_path, tune_case, bad):
    train, tune = _rows(np.random.default_rng(2))
    over = {"epochs": 3} if bad == "epochs" else None
    man, oofs = _fold_runs(tmp_path, train, cfg_over=over, data_sha="e" * 64 if bad == "data" else "d" * 64)
    if bad == "missing_fold":
        oofs = oofs[:2]
    if bad == "in_sample":  # predictions of every TRAIN task in one file: not a held-out fold
        oofs[0].write_text("".join(json.dumps({"task_id": r["task_id"], "p": 0.5}) + "\n" for r in train))
    with pytest.raises(ValueError):
        TT.freeze_inputs(man, _preds(tmp_path, tune), oofs, train, tune, tmp_path / "freeze.json",
                         **_freeze_kw(tune_case, tune))


def test_tune_report_refuses_predictions_changed_after_the_freeze(tune_case):
    f = tune_case()
    paths = dict(truth_path=f.truth, record_path=f.record, contexts_path=f.contexts, tune_data_path=f.data,
                 data_path=f.data)
    with pytest.raises(TT.TruthRefused, match="no record"):  # re-review MUST 2: unrecorded truth is refused
        TT.tune_report(f.train, f.tune, f.ctx, f.freeze, f.pred, f.oof, **paths)
    TT.write_truth_record({r["task_id"]: 0.3 for r in f.tune}, freeze_path=f.freeze,
                          kalshi_db_sha256=TT.KALSHI_DB_SHA256,
                          **{k: v for k, v in paths.items() if k != "data_path"})
    res = TT.tune_report(f.train, f.tune, f.ctx, f.freeze, f.pred, f.oof, **paths)
    assert res["inputs_freeze"]["tune_pred_sha256"] == sha256_file(f.pred)
    assert res["sensitivity (D-74)"]["excluded_tasks"] == 0
    f.pred.write_text(f.pred.read_text().replace('"p": 0.6', '"p": 0.7', 1))
    with pytest.raises(ValueError, match="changed after the freeze"):
        TT.tune_report(f.train, f.tune, f.ctx, f.freeze, f.pred, f.oof, **paths)


# ------------------------------------------------------------------ truth reader
class _World:
    def __init__(self, prices):
        self.markets = {m: object() for m in prices}
        self.cache = types.SimpleNamespace(at=lambda m, ts, max_age: prices.get(m))


class _Scorer:
    def record(self, target):
        return object()


def _truth_case(tune_case, monkeypatch, excluded_event=None):
    monkeypatch.setattr(exclusions, "load_exclusions",
                        lambda path=None: exclusions.Exclusions(frozenset({excluded_event} - {None}), frozenset(), frozenset()))
    names = ["A", "B"]
    f = tune_case(n_tune=2, ctx_fn=lambda i, t: {"target_id": f"kalshi:KX{names[i]}-26-{'XY'[i]}",
                                                 "as_of": 1_790_000_000, "event": f"KX{names[i]}-26", "clues": []})
    meta = {"split": "tune", "window": list(TT.TUNE_WINDOW)}
    return f, meta


def _read(f, meta, world, **over):
    kw = dict(freeze_path=f.freeze, tune_pred_path=f.pred, oof_paths=f.oof, world=world, scorer=_Scorer(), **f.inputs)
    kw.update(over)
    return TT.read_tune_truth(f.ctx, meta, f.tune, "db", **kw)


def test_truth_reader_reads_through_the_scorer_and_load_truths(tune_case, monkeypatch):
    f, meta = _truth_case(tune_case, monkeypatch)
    w = _World({"kalshi:KXA-26-X": 0.2, "kalshi:KXB-26-Y": 0.9})
    assert _read(f, meta, w) == {"tu00": 0.2, "tu01": 0.9}


def test_truth_reader_refusals(tune_case, monkeypatch):
    f, meta = _truth_case(tune_case, monkeypatch)
    w = _World({"kalshi:KXA-26-X": 0.2, "kalshi:KXB-26-Y": 0.9})
    with pytest.raises(TT.TruthRefused, match="freeze"):
        _read(f, meta, w, freeze_path=f.dir / "none.json")
    with pytest.raises(TT.TruthRefused, match="not the TUNE contexts"):
        _read(f, {"split": "train", "window": ["2025-07-01", "2026-08-24"]}, w)
    with pytest.raises(TT.TruthRefused, match="not in the TUNE window world"):
        _read(f, meta, _World({"kalshi:KXA-26-X": 0.2}))
    from implied.confirm.scoring import ScoringRefused
    with pytest.raises(ScoringRefused):  # a task without a price refuses the whole read
        _read(f, meta, _World({"kalshi:KXA-26-X": 0.2, "kalshi:KXB-26-Y": None}))


def test_truth_reader_refuses_a_d54_event(tune_case, monkeypatch):
    f, meta = _truth_case(tune_case, monkeypatch, excluded_event="KXB-26")
    with pytest.raises(exclusions.ExcludedEventError):
        _read(f, meta, _World({"kalshi:KXA-26-X": 0.2, "kalshi:KXB-26-Y": 0.9}))


def test_split_rows_takes_a_combined_dataset_and_refuses_bad_ones():
    train, tune = _rows(np.random.default_rng(4))
    tr, tu = TT.split_rows(train + tune)
    assert len(tr) == 42 and len(tu) == 30
    with pytest.raises(ValueError):
        TT.split_rows(train)  # no TUNE rows
    with pytest.raises(ValueError):
        TT.split_rows([dict(train[0], target_p=None)] + tune)


QT1 = Path(__file__).resolve().parents[1] / "eval" / "qwen_train1"


@pytest.mark.parametrize("name", ["c1_tune_inputs_freeze.json", "c1_tune_inputs_freeze_v2.json", "d74_excluded_tune.json", "c1_adapter_manifest.json",
                                  "c1_run_summary.json", "c1_tune_pred.jsonl", "c1_oof_fold0.jsonl",
                                  "c1_oof_fold1.jsonl", "c1_oof_fold2.jsonl"])
def test_qwen_train1_outputs_pass_the_d54_guard(name):
    """Every market id or excluded event written in this prompt's outputs passes the D-54 training guard."""
    p = QT1 / name
    if not p.exists():  # the .jsonl files are gitignored: present only on the machine that ran Prompt 31
        pytest.skip(f"{p} not present")
    text = p.read_text(encoding="utf-8")
    exclusions.check_rows(text.splitlines(), name)
    if p.suffix == ".jsonl":
        exclusions.check_rows([json.loads(x) for x in text.splitlines() if x.strip()], name)
