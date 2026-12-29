"""Training presets, and end-to-end SFT then GRPO smoke tests on the tiny-cpu preset.

The two training tests need the ``train`` extra (torch, transformers, trl, peft, datasets) and download a
tiny random model from the Hugging Face hub the first time. They are skipped when torch is absent (the Mac
dev environment), and are meant for the Windows PC: ``pytest tests/test_train_presets.py -v``.
"""

import json
import os

import pytest

from implied.forecaster.presets import PRESETS, get_preset


def test_rtx3080_1_7b_preset():
    p = get_preset("rtx3080-1.7b")
    assert p.hf_model == "Qwen/Qwen3-1.7B" and p.ollama_tag == "qwen3:1.7b"
    assert p.bf16 and not p.load_in_4bit  # bf16 LoRA: no bitsandbytes needed
    assert p.lora_r > 0 and p.num_generations >= 2
    assert (p.per_device_batch * p.grad_accum) % p.num_generations == 0
    assert "2026 markets are post-cutoff" in p.knowledge_cutoff_hint


def test_every_training_preset_has_a_valid_grpo_batch():
    for p in PRESETS.values():
        if p.num_generations:  # inference-only presets have 0
            assert (p.per_device_batch * p.grad_accum) % p.num_generations == 0, p.name


def _train_deps():
    for mod in ("torch", "transformers", "trl", "peft", "datasets"):
        pytest.importorskip(mod)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    from implied.forecaster import HeuristicPolicy, RandomPolicy, TaskBuilder, World
    from implied.forecaster.rl import build_sft_rows, write_dataset
    from implied.forecaster.synthetic import make_event_universe
    from implied.forecaster.tasks import save_tasks

    d = tmp_path_factory.mktemp("train")
    db = str(d / "synthetic.db")
    store = make_event_universe(seed=0, path=db)
    store.conn.commit()
    w = World(store)
    tasks = TaskBuilder(w, seed=0).build(8, modes=("masked",), horizon_days=7)
    assert len(tasks) == 8
    tasks_path = str(d / "tasks.jsonl")
    save_tasks(tasks, tasks_path)
    sft = build_sft_rows(w, TaskBuilder(w, seed=1).build(24, modes=("masked",), horizon_days=7),
                         [HeuristicPolicy(), RandomPolicy(seed=0)], n=4, k=10, balance=0)
    assert sft
    sft_path = str(d / "sft.jsonl")
    write_dataset(sft, sft_path)
    return {"dir": d, "db": db, "tasks": tasks_path, "sft": sft_path}


@pytest.fixture(scope="module")
def sft_adapter(synthetic):
    _train_deps()
    from implied.forecaster.train import train_sft

    out = str(synthetic["dir"] / "sft")
    train_sft(synthetic["sft"], preset="tiny-cpu", out=out, max_steps=2, seed=0)
    return out


def test_sft_on_tiny_cpu_writes_an_adapter(sft_adapter):
    assert os.path.exists(os.path.join(sft_adapter, "adapter_config.json"))


def test_grpo_on_8_tasks_from_the_sft_adapter(synthetic, sft_adapter):
    _train_deps()
    from implied.forecaster.train import train

    out = str(synthetic["dir"] / "grpo")
    train(synthetic["db"], synthetic["tasks"], preset="tiny-cpu", out=out, max_steps=2, seed=0,
          init_adapter=sft_adapter, logging_steps=1, save_steps=2)
    assert os.path.exists(os.path.join(out, "adapter_config.json"))
    with open(os.path.join(out, "adapter_config.json"), encoding="utf-8") as f:
        assert json.load(f).get("peft_type") == "LORA"
