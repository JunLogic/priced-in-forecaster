"""Distillation trainer on the tiny random Qwen2 in the offline hf-cache (CPU only): determinism, resume, manifest."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from implied.distill import build, data as D, trainer as TR  # noqa: E402
from implied.distill.manifest import read_manifest, sha256_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HUB = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub")


def snapshot(name):
    snaps = sorted((HUB / f"models--{name.replace('/', '--')}" / "snapshots").glob("*"))
    return str(snaps[-1]) if snaps else None


TINY = snapshot("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
pytestmark = pytest.mark.skipif(TINY is None, reason="tiny model not in the offline hf-cache")
spec = importlib.util.spec_from_file_location("distill_build_script", ROOT / "scripts" / "distill" / "build_dataset.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)
B = {"ladder": 0.25, "siblings": 0.25, "isolated": 0.16, "hidden-event": 0.25}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tr, tu, truth = script.synthetic(n_train=24, n_tune=6)
    rows = build.build_dataset(tr, tu, B, truth_fn=lambda rs: {t: truth[t] for t in rs})
    path = tmp_path_factory.mktemp("distill") / "data.jsonl"
    D.write_rows(rows, path)
    return path


def cfg(dataset, out, **kw):
    base = dict(model_path=TINY, data=str(dataset), out=str(out), device="cpu", max_steps=4, grad_accum=2, warmup_steps=1,
                save_every=2, max_prompt_tokens=2048, epochs=1.0)
    return TR.TrainConfig(**{**base, **kw})


def test_two_runs_with_the_same_seed_give_the_same_adapter(dataset, tmp_path):
    a = TR.train(cfg(dataset, tmp_path / "a"), log=lambda *_: None)
    b = TR.train(cfg(dataset, tmp_path / "b"), log=lambda *_: None)
    assert a["adapter_sha256"] == b["adapter_sha256"] and a["head_sha256"] == b["head_sha256"]
    c = TR.train(cfg(dataset, tmp_path / "c", seed=1), log=lambda *_: None)
    assert c["adapter_sha256"] != a["adapter_sha256"]


def test_resume_after_an_interrupt_matches_an_uninterrupted_run(dataset, tmp_path):
    full = TR.train(cfg(dataset, tmp_path / "full"), log=lambda *_: None)

    class Boom(Exception):
        pass

    def die(info):
        if info["step"] == 3:  # checkpoints exist at step 2; step 3 is lost
            raise Boom

    with pytest.raises(Boom):
        TR.train(cfg(dataset, tmp_path / "cut"), on_step=die, log=lambda *_: None)
    assert TR.latest_checkpoint(tmp_path / "cut").name == "ckpt-00002"
    logs = []
    resumed = TR.train(cfg(dataset, tmp_path / "cut"), log=logs.append)
    assert any("resumed from ckpt-00002 at step 2" in str(x) for x in logs)
    assert resumed["adapter_sha256"] == full["adapter_sha256"] and resumed["head_sha256"] == full["head_sha256"]


def test_resume_refuses_another_config_or_data(dataset, tmp_path):
    TR.train(cfg(dataset, tmp_path / "r", max_steps=3), log=lambda *_: None)
    (tmp_path / "r" / "done.json").unlink()
    with pytest.raises(SystemExit, match="another config"):
        TR.train(cfg(dataset, tmp_path / "r", max_steps=3, lr=3e-4), log=lambda *_: None)


def test_manifest_records_config_data_code_and_adapter_hashes(dataset, tmp_path):
    man = TR.train(cfg(dataset, tmp_path / "m"), log=lambda *_: None)
    on_disk = read_manifest(tmp_path / "m" / "run_manifest.json")
    assert on_disk["data_sha256"] == sha256_file(dataset) and on_disk["seed"] == 0
    assert on_disk["adapter_sha256"] == sha256_file(tmp_path / "m" / "final" / "adapter_model.safetensors")
    assert on_disk["head_sha256"] == sha256_file(tmp_path / "m" / "final" / "head.pt")
    assert on_disk["config"]["target_mode"] == "soft" and len(on_disk["config_sha256"]) == 64
    assert on_disk["code_commit"] and on_disk["steps"] == 4 and on_disk["rows_used"] == 24
    assert json.loads((tmp_path / "m" / "done.json").read_text())["adapter_sha256"] == man["adapter_sha256"]


def test_training_uses_train_rows_only_and_folds_hold_out_whole_events(dataset):
    rows = D.load_rows(dataset)
    c = cfg(dataset, "unused", fold=1, folds=3, fold_seed=5)
    train, held = TR.select_rows(c, rows)
    assert train and held and all(r["split"] == "train" for r in train + held)
    assert not {r["event_id"] for r in train} & {r["event_id"] for r in held}
    assert len(train) + len(held) == sum(r["split"] == "train" for r in rows)
    everything, none = TR.select_rows(cfg(dataset, "unused"), rows)
    assert len(everything) == 24 and none == []
    teacher_only, _ = TR.select_rows(cfg(dataset, "unused", target_source="teacher:x"), rows)
    assert teacher_only == []


def test_trainer_refuses_a_dataset_that_breaks_a_guard(dataset, tmp_path):
    rows = D.load_rows(dataset)
    next(r for r in rows if r["split"] == "tune").update(target_source="realised_t7", target_p=0.3)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(D.RowError):
        TR.train(cfg(bad, tmp_path / "o"), log=lambda *_: None)


def test_overlong_rows_are_refused_unless_skipping_is_asked(dataset, tmp_path):
    with pytest.raises(SystemExit, match="exceed max_prompt_tokens"):
        TR.train(cfg(dataset, tmp_path / "o1", max_prompt_tokens=50), log=lambda *_: None)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TINY, local_files_only=True)
    train = [r for r in D.load_rows(dataset) if r["split"] == "train"]
    lengths = sorted(len(TR.encode_row(tok, r, "soft")["ids"]) for r in train)
    assert lengths[0] < lengths[-1]
    cut = lengths[len(lengths) // 2]
    man = TR.train(cfg(dataset, tmp_path / "o2", max_prompt_tokens=cut, skip_overlong=True), log=lambda *_: None)
    assert man["rows_overlong_skipped"] == sum(n > cut for n in lengths) > 0
    assert man["rows_used"] == sum(n <= cut for n in lengths)
    with pytest.raises(ValueError, match="exceed max_prompt_tokens"):  # prediction never skips or truncates
        TR.predict(cfg(dataset, tmp_path / "o2", max_prompt_tokens=cut), tmp_path / "o2" / "final", train)


def test_soft_prediction_is_a_probability_and_starts_at_b_after_zero_updates(dataset, tmp_path):
    rows = [r for r in D.load_rows(dataset) if r["split"] == "tune"]
    c = cfg(dataset, tmp_path / "p", max_steps=1, lr=0.0, head_lr=0.0)  # nothing can move: the head stays at zero
    TR.train(c, log=lambda *_: None)
    preds = TR.predict(c, tmp_path / "p" / "final", rows)
    assert [p["task_id"] for p in preds] == [r["task_id"] for r in rows]
    for p, r in zip(preds, rows):
        assert p["p"] == pytest.approx(r["b"], abs=1e-4) and not p["fallback"]


def test_text_mode_trains_and_predicts_with_fallback_to_b(dataset, tmp_path):
    c = cfg(dataset, tmp_path / "t", target_mode="text", max_steps=2)
    TR.train(c, log=lambda *_: None)
    rows = [r for r in D.load_rows(dataset) if r["split"] == "tune"][:2]
    preds = TR.predict(c, tmp_path / "t" / "final", rows)
    for p, r in zip(preds, rows):  # a random tiny model cannot follow the format: the fallback is b, and it says so
        assert 0.0 < p["p"] < 1.0 and (p["p"] == r["b"] or not p["fallback"])


def test_text_encoding_masks_the_prompt_and_ends_with_im_end():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TINY, local_files_only=True)
    row = {"task_id": "x", "prompt": "hello", "b": 0.2, "target_p": 0.372}
    e = TR.encode_row(tok, row, "text")
    n = e["prompt_len"]
    assert all(x == -100 for x in e["labels"][:n]) and e["labels"][n:] == e["ids"][n:]
    assert tok.decode(e["ids"][n:-1]) == "0.37" and e["ids"][-1] == tok.convert_tokens_to_ids("<|im_end|>")
    soft = TR.encode_row(tok, row, "soft")
    assert "labels" not in soft and soft["ids"] == e["ids"][:n]


def test_lr_schedule_and_step_plan():
    assert TR.lr_factor(0, 10, 100) == pytest.approx(0.1) and TR.lr_factor(9, 10, 100) == pytest.approx(1.0)
    assert TR.lr_factor(100, 10, 100) == pytest.approx(0.1) and 0.1 < TR.lr_factor(55, 10, 100) < 1.0
    c = TR.TrainConfig(model_path="m", data="d", out="o", epochs=2.0, micro_batch=1, grad_accum=16)
    assert TR.plan_steps(c, 1000) == 125 and TR.plan_steps(TR.TrainConfig("m", "d", "o", max_steps=7), 1000) == 7
    assert [TR.row_index(c, 5, i) for i in range(10)] == [TR.row_index(c, 5, i) for i in range(10)]
    assert sorted(TR.row_index(c, 5, i) for i in range(5)) == list(range(5))  # one epoch visits each row once


def test_qwen3_template_disables_thinking_when_the_tokenizer_is_cached():
    snap = snapshot("Qwen/Qwen3-1.7B")
    if snap is None:
        pytest.skip("Qwen3-1.7B tokenizer not cached")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    text = TR.render_prompt(tok, "hi")
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and D.SYSTEM in text
    row = {"task_id": "x", "prompt": "hi", "b": 0.2, "target_p": 0.372}
    e = TR.encode_row(tok, row, "text")
    assert tok.decode(e["ids"][e["prompt_len"]:-1]) == "0.37"  # digits tokenise singly: no merge across the boundary


def test_quant4_needs_cuda(dataset):
    with pytest.raises(ValueError, match="quant4 needs CUDA"):
        cfg(dataset, "unused", quant4=True)
    with pytest.raises(SystemExit, match="quant4 needs CUDA"):
        TR.load_model(TINY, "cpu", quant4=True)
    with pytest.raises(ValueError):
        TR.TrainConfig(model_path="m", data="d", out="o", target_mode="both")
    with pytest.raises(ValueError):
        TR.TrainConfig(model_path="m", data="d", out="o", fold=0, folds=0)


def test_vram_precheck_passes_on_cpu_and_refuses_when_the_card_is_too_full(monkeypatch):
    assert TR.vram_precheck(8.5, "cpu") == {"device": "cpu"}
    monkeypatch.setattr(TR.torch.cuda, "mem_get_info", lambda i: (3 * 2**30, 10 * 2**30))
    monkeypatch.setattr(TR.torch.cuda, "get_device_name", lambda i: "fake")
    with pytest.raises(SystemExit, match="only 3.00 GiB"):
        TR.vram_precheck(8.5, "cuda")
    assert TR.vram_precheck(2.0, "cuda")["free_gib"] == 3.0
