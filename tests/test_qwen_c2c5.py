"""Prompt 43 (qwen_c2c5): the Q0 form and lambda_Q0 from the same fold adapters (STEP 1), and what candidates C2-C5 need
to train (STEP 2): C2 text mode through the fold/OOF/freeze path, C3/C5 Kalshi + Polymarket concatenation through the
loader guards, C4/C5 NF4 (bitsandbytes on this venv, CPU only), and the queue plan (STEP 3). CPU only, tiny model."""

import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

from implied.distill import build, data as D
from implied.forecaster import exclusions

ROOT = Path(__file__).resolve().parents[1]
HUB = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub")
B = {"ladder": 0.25, "siblings": 0.25, "isolated": 0.16, "hidden-event": 0.25}
PM_B = {"ladder": 0.254768, "siblings": 0.249139, "isolated": 0.163064, "hidden-event": 0.254601}
DDATA = Path(r"E:\priced-in-pc\priced-in-ddata\runs\distill_data")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bd = _load("distill_build_script_c25", "scripts/distill/build_dataset.py")
qp = _load("distill_queue_plan_c25", "scripts/distill/queue_plan.py")
kpm = _load("distill_build_kpm_c25", "scripts/distill/build_dataset_kpm.py")


def snapshot(name):
    snaps = sorted((HUB / f"models--{name.replace('/', '--')}" / "snapshots").glob("*"))
    return str(snaps[-1]) if snaps else None


TINY = snapshot("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
needs_tiny = pytest.mark.skipif(TINY is None, reason="tiny model not in the offline hf-cache")


def kalshi_rows(n_train=24, n_tune=6):
    tr, tu, truth = bd.synthetic(n_train=n_train, n_tune=n_tune)
    return build.build_dataset(tr, tu, B, truth_fn=lambda rs: {t: truth[t] for t in rs}), {**tr, **tu}


def pm_rows(n=12):
    tr, _, truth = bd.synthetic(n_train=n, n_tune=2, seed=1)
    ren = {t: t.replace("synthetic", "polymarket") for t in tr}
    ctx = {ren[t]: dict(r, task_id=ren[t], target_id=r["target_id"].replace("synthetic", "pm"), event="pm-" + r["event"])
           for t, r in tr.items()}
    rows = build.build_dataset(ctx, {}, PM_B, truth_fn=lambda rs: {t: truth[t.replace("polymarket", "synthetic")] for t in rs})
    return [dict(r, venue="polymarket") for r in rows], ctx


# ------------------------------------------------------------------ STEP 1: the Q0 form
def _payload(prompt):
    block, _, payload = prompt.rpartition("\n\n")
    return block, json.loads(payload)


def test_q0_prompt_differs_from_q_only_in_the_clues_field():
    from implied.qwen_test import cohort

    rows, ctx = kalshi_rows()
    with_clues = 0
    for r in rows:
        c = ctx[r["task_id"]]
        q0 = D.q0_prompt(r["prompt"])
        assert q0 == cohort.q0_message(c, r["b"]) == D.make_prompt(dict(c, clues=[]), r["b"])  # the cohort's Q0
        (bq, pq), (b0, p0) = _payload(r["prompt"]), _payload(q0)
        assert bq == b0 and p0["clues"] == [] and list(p0) == list(pq)
        assert {k: v for k, v in pq.items() if k != "clues"} == {k: v for k, v in p0.items() if k != "clues"}
        if pq["clues"]:
            with_clues += 1
            assert q0 != r["prompt"]
        else:
            assert q0 == r["prompt"]  # no-clue rows: Q and Q0 are the same message
    assert with_clues > 0 and D.q0_prompt(D.q0_prompt(rows[0]["prompt"])) == D.q0_prompt(rows[0]["prompt"])


def test_q0_prompt_keeps_unicode_and_quotes_and_refuses_other_formats():
    ctx = {"question": 'Will "Ünïcode" — a\\b happen?', "as_of_date": "2026-01-02",
           "clues": [{"question": "c “1”", "price": 0.42, "strength": 0.7}]}
    q0 = D.q0_prompt(D.make_prompt(ctx, 0.3))
    assert q0 == D.make_prompt(dict(ctx, clues=[]), 0.3)
    from implied.confirm import frozen
    with pytest.raises(D.RowError):
        D.q0_prompt(frozen.task_message("HP0", ctx, 0.3))  # HP0 has no clues key: not the registered Q0 (D-73)
    for bad in ("plain text", "x\n\n[1, 2]", "x\n\n{not json"):
        with pytest.raises(D.RowError):
            D.q0_prompt(bad)
    rows = D.q0_rows([{"task_id": "t", "prompt": D.make_prompt(ctx, 0.3), "b": 0.3}])
    assert rows[0]["task_id"] == "t" and rows[0]["b"] == 0.3 and _payload(rows[0]["prompt"])[1]["clues"] == []


@pytest.mark.skipif(not (DDATA / "dataset.jsonl").exists(), reason="Prompt 30's dataset is not on this machine")
def test_q0_of_every_real_train_row_equals_the_cohort_construction_from_its_context():
    ctx = build.load_context_rows(ROOT / "eval" / "distill_data" / "contexts_train.json")
    rows = [r for r in D.load_rows(DDATA / "dataset.jsonl", require_targets=False) if r["split"] == "train"]
    assert len(rows) == 3621
    for r in rows:
        assert D.make_prompt(ctx[r["task_id"]], r["b"]) == r["prompt"]
        assert D.q0_prompt(r["prompt"]) == D.make_prompt(dict(ctx[r["task_id"]], clues=[]), r["b"])


# ------------------------------------------------------------------ fold runs on the tiny model
@pytest.fixture(scope="module")
def soft_runs(tmp_path_factory):
    pytest.importorskip("peft")
    if TINY is None:
        pytest.skip("tiny model not cached")
    from implied.distill import trainer as TR

    tmp = tmp_path_factory.mktemp("c25soft")
    rows, _ = kalshi_rows()
    data = tmp / "data.jsonl"
    D.write_rows(rows, data)
    base = dict(model_path=TINY, data=str(data), device="cpu", max_steps=2, grad_accum=2, warmup_steps=1, save_every=0,
                max_prompt_tokens=2048, epochs=1.0)
    TR.train(TR.TrainConfig(out=str(tmp / "main"), **base), log=lambda *_: None)
    for k in range(3):
        TR.train(TR.TrainConfig(out=str(tmp / f"oof{k}"), fold=k, folds=3, fold_seed=0, **base), log=lambda *_: None)
    return tmp, data, rows


@needs_tiny
def test_q0_oof_never_predicts_a_row_with_the_adapter_trained_on_its_fold(soft_runs):
    from implied.distill import trainer as TR

    tmp, data, rows = soft_runs
    seen = set()
    for k in range(3):
        cfg, man = TR.fold_run_config(tmp / f"oof{k}", "cpu")
        trained, held = TR.select_rows(cfg, D.load_rows(data))
        preds, _ = TR.predict_oof(tmp / f"oof{k}", "Q0", "cpu")
        ids = {p["task_id"] for p in preds}
        assert ids == {r["task_id"] for r in held} and not ids & {r["task_id"] for r in trained}
        assert not {r["event_id"] for r in held} & {r["event_id"] for r in trained}
        assert man["rows_used"] == len(trained) and not ids & seen
        seen |= ids
        q = {p["task_id"]: p["p"] for p in TR.predict(cfg, tmp / f"oof{k}" / "final", held)}
        for r, p in zip(held, preds):  # identical message (no clues) -> identical prediction; otherwise the Q0 message
            if _payload(r["prompt"])[1]["clues"] == []:
                assert p["p"] == pytest.approx(q[r["task_id"]], abs=1e-6)
    assert seen == {r["task_id"] for r in rows if r["split"] == "train"}
    with pytest.raises(ValueError, match="not an out-of-fold run"):
        TR.predict_oof(tmp / "main", "Q0", "cpu")  # the full-TRAIN adapter is in-sample for every TRAIN row
    with pytest.raises(ValueError):
        TR.predict_oof(tmp / "oof0", "HP0", "cpu")


@needs_tiny
def test_q0_oof_refuses_a_changed_data_file_or_adapter(soft_runs, tmp_path):
    import shutil
    from implied.distill import trainer as TR

    tmp, data, _ = soft_runs
    run = tmp_path / "oof0"
    shutil.copytree(tmp / "oof0", run)
    (run / "final" / "adapter_model.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError, match="not the adapter"):
        TR.fold_run_config(run, "cpu")
    man = json.loads((tmp / "oof0" / "run_manifest.json").read_text(encoding="utf-8"))
    d2 = tmp_path / "data2.jsonl"
    d2.write_bytes(Path(data).read_bytes() + b"\n")
    man["config"]["data"] = str(d2)
    shutil.copytree(tmp / "oof0" / "final", tmp_path / "r2" / "final")
    (tmp_path / "r2" / "run_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError, match="changed since"):
        TR.fold_run_config(tmp_path / "r2", "cpu")


@needs_tiny
def test_predict_oof_cli_and_lambda_q0_from_the_same_fold_adapters(soft_runs, monkeypatch):
    from implied.distill import evalhook as E, tunetruth as TT

    tmp, data, rows = soft_runs
    tr = _load("distill_train_script_c25", "scripts/distill/train.py")
    for k in range(3):
        monkeypatch.setattr("sys.argv", ["train.py", "predict-oof", "--fold-run", str(tmp / f"oof{k}"), "--form", "Q0",
                                         "--device", "cpu"])
        assert tr.main() == 0
        assert (tmp / f"oof{k}" / f"oof_q0_fold{k}.jsonl").exists()
    with pytest.raises(SystemExit, match="written once"):
        monkeypatch.setattr("sys.argv", ["train.py", "predict-oof", "--fold-run", str(tmp / "oof0"), "--device", "cpu"])
        tr.main()
    files = [tmp / f"oof{k}" / f"oof_q0_fold{k}.jsonl" for k in range(3)]
    res = TT.lambda_q0(tmp / "main" / "run_manifest.json", files, rows)
    assert res["lambda_fit"]["lam"] in E.LAMBDA_GRID and res["lambda_fit"]["n"] == 24
    assert "D-73" in res["note"] and res["q0_construction"] == "hp_message_empty_clues" and len(res["oof_q0"]) == 3
    with pytest.raises(ValueError):
        TT.lambda_q0(tmp / "main" / "run_manifest.json", files[:2], rows)  # a partial set
    q_files = [tmp / f"oof{k}" / f"oof_fold{k}.jsonl" for k in range(3)]
    for k, f in enumerate(q_files):  # Q-form files of the same folds have another name: not accepted as Q0
        f.write_text(files[k].read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="not an oof file"):
        TT.lambda_q0(tmp / "main" / "run_manifest.json", q_files, rows)
    out = tmp / "lambda_q0.json"
    monkeypatch.setattr("sys.argv", ["train.py", "lambda-q0", "--data", str(data), "--main-manifest",
                                     str(tmp / "main" / "run_manifest.json"), "--oof-q0", *map(str, files),
                                     "--report", str(out)])
    assert tr.main() == 0 and json.loads(out.read_text(encoding="utf-8"))["lambda_fit"] == res["lambda_fit"]


# ------------------------------------------------------------------ C2: text mode through the fold / OOF / freeze path
@needs_tiny
def test_c2_text_mode_folds_write_oof_files_that_pass_the_freeze(tmp_path, monkeypatch):
    pytest.importorskip("peft")
    from implied.distill import trainer as TR, tunetruth as TT

    rows, _ = kalshi_rows()
    data = tmp_path / "data.jsonl"
    D.write_rows(rows, data)
    tr = _load("distill_train_script_c25t", "scripts/distill/train.py")
    common = ["--model", TINY, "--data", str(data), "--target-mode", "text", "--device", "cpu", "--max-steps", "1",
              "--grad-accum", "2", "--warmup-steps", "1", "--save-every", "0", "--max-prompt-tokens", "2048", "--epochs", "1"]
    for name, extra in [("main", [])] + [(f"oof{k}", ["--fold", str(k), "--folds", "3", "--fold-seed", "0"]) for k in range(3)]:
        monkeypatch.setattr("sys.argv", ["train.py", "train", "--out", str(tmp_path / name), *common, *extra])
        assert tr.main() == 0
    train_rows = [r for r in rows if r["split"] == "train"]
    tune_rows = [r for r in rows if r["split"] == "tune"]
    cfg, _ = TR.fold_run_config(tmp_path / "oof1", "cpu")
    assert cfg.target_mode == "text"
    main_cfg = TR.TrainConfig(**{k: v for k, v in json.loads((tmp_path / "main" / "run_manifest.json").read_text(
        encoding="utf-8"))["config"].items() if k in TR.TrainConfig.__dataclass_fields__})
    tune = TR.predict(main_cfg, tmp_path / "main" / "final", tune_rows)
    assert all(0 < p["p"] < 1 for p in tune) and all(isinstance(p["fallback"], bool) for p in tune)
    pred = tmp_path / "tune_pred.jsonl"
    tr.write_jsonl(pred, tune)
    # the D-74 pins name the real TUNE contexts (tests/test_tune_fixes.py covers them); this test is about the text-mode folds
    monkeypatch.setattr(TT.d74, "pinned_excluded", lambda ctx, path: {"excluded": {}, "rule_sha256": "synthetic"})
    monkeypatch.setattr(TT, "require_v12", lambda rows: None)
    rec = TT.freeze_inputs(tmp_path / "main" / "run_manifest.json", pred,
                           [tmp_path / f"oof{k}" / f"oof_fold{k}.jsonl" for k in range(3)], train_rows, tune_rows,
                           tmp_path / "freeze.json", data_path=data, tune_data_path=data, contexts_path=data,
                           ctx_rows={r["task_id"]: {} for r in tune_rows})
    assert len(rec["oof"]) == 3 and 0.0 <= rec["tune_pred"]["fallback_rate"] <= 1.0


# ------------------------------------------------------------------ C3 / C5: Kalshi + Polymarket TRAIN rows
def test_concat_passes_the_loader_guards_and_keeps_each_rows_b():
    k, _ = kalshi_rows()
    p, _ = pm_rows()
    rows = D.concat_rows(k, p)
    assert len(rows) == len(k) + len(p) and {D.venue(r) for r in rows} == {"kalshi", "polymarket"}
    assert all(r["b"] == PM_B[r["stratum"]] for r in rows if D.venue(r) == "polymarket")
    assert all(r["b"] == B[r["stratum"]] for r in rows if D.venue(r) == "kalshi")
    exclusions.check_rows([dict(r, event=r["event_id"]) for r in rows], "test")  # the D-54 training guard


def test_concat_refusals():
    k, _ = kalshi_rows()
    p, _ = pm_rows()
    tune_event = next(r["event_id"] for r in k if r["split"] == "tune")
    x = exclusions.load_exclusions()
    cases = [
        (D.RowError, [dict(p[0], venue=None)] + p[1:]),  # not marked as Polymarket
        (D.RowError, [dict(p[0], split="tune", target_source=None, target_p=None)] + p[1:]),  # Polymarket TUNE row
        (D.RowError, [dict(p[0], event_id=k[0]["event_id"])] + p[1:]),  # one event in both venues
        (D.RowError, [dict(p[0], event_id=tune_event)] + p[1:]),  # a TUNE event as Polymarket TRAIN (event-disjoint)
        (D.RowError, [dict(p[0], as_of="2026-08-28")] + p[1:]),  # truth date after the TRAIN window
        (D.RowError, [dict(p[0], as_of="2026-12-02")] + p[1:]),  # D-49 seal
        (D.RowError, [dict(p[0], task_id=k[0]["task_id"])] + p[1:]),  # duplicate task id
        (exclusions.ExcludedEventError, [dict(p[0], event_id=sorted(x.polymarket_events)[0])] + p[1:]),  # D-54 event
        (exclusions.ExcludedEventError, [dict(p[0], prompt=p[0]["prompt"] + " " + sorted(x.market_ids)[0])] + p[1:]),
    ]
    for err, bad in cases:
        with pytest.raises(err):
            D.concat_rows(k, bad)
    with pytest.raises(D.RowError):
        D.concat_rows(p, p)  # Polymarket rows in the Kalshi slot


def test_build_dataset_kpm_checks_input_hashes_and_writes_once(tmp_path):
    k, _ = kalshi_rows()
    p, _ = pm_rows()
    D.write_rows(k, tmp_path / "k.jsonl")
    D.write_rows(p, tmp_path / "p.jsonl")
    with pytest.raises(SystemExit, match="not the expected"):
        kpm.build(tmp_path / "k.jsonl", tmp_path / "p.jsonl", tmp_path / "o.jsonl")  # Prompt 30's hashes are pinned
    rep = kpm.build(tmp_path / "k.jsonl", tmp_path / "p.jsonl", tmp_path / "o.jsonl", kalshi_sha=None, pm_sha=None)
    assert rep["rows"] == len(k) + len(p) and rep["by_split_venue"]["train/polymarket"] == len(p)
    assert len(D.load_rows(tmp_path / "o.jsonl")) == rep["rows"]
    with pytest.raises(SystemExit, match="written once"):
        kpm.build(tmp_path / "k.jsonl", tmp_path / "p.jsonl", tmp_path / "o.jsonl", kalshi_sha=None, pm_sha=None)


@pytest.mark.skipif(not (DDATA / "dataset_pm.jsonl").exists(), reason="Prompt 30's datasets are not on this machine")
def test_real_concat_rebuilds_to_the_recorded_hash_and_passes_the_d54_guard(tmp_path):
    rep = kpm.build(DDATA / "dataset.jsonl", DDATA / "dataset_pm.jsonl", tmp_path / "kpm.jsonl")
    want = json.loads((ROOT / "eval" / "qwen_c2c5" / "dataset_kpm.report.json").read_text(encoding="utf-8"))
    assert rep["sha256"] == want["sha256"] and rep["rows"] == 4759
    assert rep["by_split_venue"] == {"train/kalshi": 3621, "train/polymarket": 534, "tune/kalshi": 604}
    rows = D.load_rows(tmp_path / "kpm.jsonl")
    exclusions.check_rows([dict(r, event=r["event_id"]) for r in rows], "C3/C5 data")


@needs_tiny
def test_polymarket_rows_anchor_the_value_head_at_their_own_b(tmp_path):
    pytest.importorskip("peft")
    from implied.distill import trainer as TR

    k, _ = kalshi_rows()
    p, _ = pm_rows()
    data = tmp_path / "kpm.jsonl"
    D.write_rows(D.concat_rows(k, p), data)
    c = TR.TrainConfig(model_path=TINY, data=str(data), out=str(tmp_path / "r"), device="cpu", max_steps=1, grad_accum=2,
                       warmup_steps=1, save_every=0, max_prompt_tokens=2048, epochs=1.0, lr=0.0, head_lr=0.0)
    man = TR.train(c, log=lambda *_: None)
    assert man["rows_used"] == 24 + len(p)  # the trainer uses the Polymarket TRAIN rows
    preds = TR.predict(c, tmp_path / "r" / "final", p[:4] + [r for r in k if r["split"] == "train"][:4])
    for pr, r in zip(preds, p[:4] + [r for r in k if r["split"] == "train"][:4]):
        assert pr["p"] == pytest.approx(r["b"], abs=1e-4)  # step 0: the head adds nothing to logit(row b)


# ------------------------------------------------------------------ C4 / C5: NF4 on this venv (CPU-only checks)
def test_quant4_config_is_nf4_double_quant():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from implied.distill import trainer as TR

    q = TR.quant4_config(torch.bfloat16)
    assert q.load_in_4bit and q.bnb_4bit_quant_type == "nf4" and q.bnb_4bit_use_double_quant
    assert q.bnb_4bit_compute_dtype == torch.bfloat16


@needs_tiny
def test_bitsandbytes_nf4_load_and_lora_backward_on_the_tiny_model_cpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from implied.distill import trainer as TR
    from implied.distill.losses import ValueHead, soft_label_loss

    lm = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.bfloat16, local_files_only=True,
                                              quantization_config=TR.quant4_config(torch.bfloat16), device_map={"": "cpu"})
    assert type(lm.model.layers[0].self_attn.q_proj).__name__ == "Linear4bit"
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                          target_modules="all-linear"))
    head = ValueHead(lm.config.hidden_size)
    ids = torch.randint(0, 100, (1, 12))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = TR._hidden(model, ids, torch.ones_like(ids))
    loss = soft_label_loss(head(h[:, -1], torch.tensor([0.3])), torch.tensor([0.6]))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and bool(torch.isfinite(g).all()) for g in grads)


def test_bitsandbytes_has_a_cuda_library_for_this_torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("bitsandbytes")
    if not torch.version.cuda:
        pytest.skip("CPU-only torch build")
    from bitsandbytes import cextension as C
    from bitsandbytes.cuda_specs import CUDASpecs

    major, minor = (int(x) for x in torch.version.cuda.split(".")[:2])
    path = C.get_cuda_bnb_library_path(CUDASpecs((8, 6), f"{major}{minor}", (major, minor)))
    assert path.exists(), f"bitsandbytes has no CUDA {major}.x library for torch {torch.__version__}"


def test_qwen3_4b_instruct_template_has_no_think_block_and_digits_tokenise_singly():
    snap = snapshot("Qwen/Qwen3-4B-Instruct-2507")
    if snap is None:
        pytest.skip("Qwen3-4B-Instruct-2507 tokenizer not cached")
    pytest.importorskip("torch")
    from transformers import AutoTokenizer
    from implied.distill import trainer as TR

    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    text = TR.render_prompt(tok, "hi")
    assert text.endswith("<|im_start|>assistant\n") and "<think>" not in text and D.SYSTEM in text
    e = TR.encode_row(tok, {"task_id": "x", "prompt": "hi", "b": 0.2, "target_p": 0.372}, "text")
    assert tok.decode(e["ids"][e["prompt_len"]:-1]) == "0.37"


# ------------------------------------------------------------------ STEP 3: the queue plan
def _ps1_flags(text):
    block = re.search(r"\$Cmd = @\((.*?)\)\s*\n", text, re.S).group(1)
    toks = [a or b for a, b in re.findall(r'"([^"]*)"|(\$\w+)', block)]
    return {toks[i]: toks[i + 1] for i in range(len(toks) - 1) if toks[i].startswith("--")}


def test_queue_runs_use_c1s_hyperparameters_and_the_registered_seeds(tmp_path):
    reg = qp.load_candidates()
    assert (reg["seed"], reg["fold_seed"], reg["k"]) == (0, 0, 3)
    c1 = _ps1_flags((ROOT / "scripts" / "distill" / "train.ps1").read_text(encoding="utf-8"))
    skip = {"--model", "--data", "--out", "--min-free-gib", "--target-mode"}
    for cid, c in reg["candidates"].items():
        a = qp.run_args(c, "d.jsonl", "o", reg["seed"])
        flags = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--") and not a[i + 1].startswith("--")}
        assert {k: v for k, v in flags.items() if k not in skip} == {k: v for k, v in c1.items() if k not in skip}
        assert flags["--model"] == c["model"] and flags["--target-mode"] == c["target_mode"]
        assert ("--quant4" in a) == bool(c.get("quant4")) and "--fold" not in a
        f = qp.run_args(c, "d.jsonl", "o", reg["seed"], 2, reg["k"], reg["fold_seed"])
        assert f[-6:] == ["--fold", "2", "--folds", "3", "--fold-seed", "0"]
    assert c1["--target-mode"] == "soft" and c1["--seed"] == "0"


def test_queue_plan_order_data_and_no_tune_step(tmp_path):
    k, _ = kalshi_rows()
    kd = tmp_path / "k.jsonl"
    D.write_rows(k, kd)
    p, _ = pm_rows()
    pd = tmp_path / "kpm.jsonl"
    D.write_rows(D.concat_rows(k, p), pd)
    from implied.distill.manifest import sha256_file
    rep = tmp_path / "rep.json"
    rep.write_text(json.dumps({"sha256": sha256_file(pd)}), encoding="utf-8")
    plan = qp.plan(str(kd), str(pd), str(tmp_path / "runs"), None, kpm_report=rep, kalshi_sha=sha256_file(kd))
    assert [c["id"] for c in plan["candidates"]] == ["C2", "C3", "C4", "C5"]
    by = {c["id"]: c for c in plan["candidates"]}
    assert by["C2"]["target_mode"] == "text" and by["C3"]["data"] == str(pd) and by["C4"]["data"] == str(kd)
    assert by["C5"]["after"] == ["C3", "C4"] and by["C4"]["watch_spill"] and not by["C3"]["watch_spill"]
    for c in plan["candidates"]:
        assert [r["name"] for r in c["runs"]] == ["main", "oof0", "oof1", "oof2"]
        assert len({r["out"] for r in c["runs"]}) == 4 and all(Path(r["out"]).parent.name == c["id"] for r in c["runs"])
        for r in c["runs"]:
            qp.check_no_tune(r["args"])
            assert r["args"][2] == "supervise"
    for bad in (["train.py", "evaluate"], ["x", "--split", "tune"], ["tune-truth"], ["freeze-tune"], ["predict"]):
        with pytest.raises(qp.PlanError):
            qp.check_no_tune(bad)
    wrong = qp.plan(str(kd), str(pd), str(tmp_path / "runs"), None, kpm_report=rep, kalshi_sha="0" * 64)
    assert not {c["id"]: c for c in wrong["candidates"]}["C2"]["ready"]


def test_queue_plan_steps_match_the_trainer():
    torch = pytest.importorskip("torch")  # noqa: F841
    from implied.distill import trainer as TR

    rows, _ = kalshi_rows()
    sizes = qp.fold_sizes(rows, 3, 0)
    for k in range(3):
        c = TR.TrainConfig(model_path="m", data="d", out="o", fold=k, folds=3, fold_seed=0)
        assert sizes[f"oof{k}"] == len(TR.select_rows(c, rows)[0])
        assert qp.steps(sizes[f"oof{k}"]) == TR.plan_steps(c, sizes[f"oof{k}"])
    assert sizes["main"] == 24 and qp.steps(3621) == 453 and qp.steps(4155) == 520


def test_candidates_file_is_pinned(tmp_path):
    f = tmp_path / "c.json"
    f.write_text((ROOT / "eval" / "qwen_test" / "candidates.json").read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(qp.PlanError, match="registered"):
        qp.load_candidates(f)


def test_queue_script_never_runs_a_tune_step():
    text = (ROOT / "scripts" / "distill" / "queue_c2c5.ps1").read_text(encoding="utf-8")
    code = re.sub(r"<#.*?#>", "", text, flags=re.S)
    code = "\n".join(line for line in code.splitlines() if not line.lstrip().startswith("#"))
    for word in (r"\bevaluate\b", r"tune-truth", r"freeze-tune", r"--split", r"train\.py\s+predict", r"tune_truth",
                 r"--tune-"):
        assert not re.search(word, code), word
    assert "queue_plan.py" in code and "Stop-Tree" in code and "qwen_queue_status.json" in code
