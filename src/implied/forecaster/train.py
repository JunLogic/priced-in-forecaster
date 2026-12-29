"""GRPO fine-tuning of the parent model (requires the ``train`` extra).

    pip install -e ".[train]"      # torch, transformers, trl, peft, datasets (+ bitsandbytes on CUDA)
    implied forecaster train --db markets.db --tasks train_tasks.jsonl --preset rtx3080 --out runs/qwen3-8b

The script:
1. loads tasks, builds chat prompts (``rl.build_rows``);
2. loads the preset's model, in 4-bit when the preset says so (QLoRA), with LoRA adapters;
3. runs TRL's ``GRPOTrainer`` with :func:`implied.forecaster.rl.make_reward_fn`;
4. saves the LoRA adapter. Serve it with transformers or merge it and convert for Ollama.

The ``tiny-cpu`` preset covers the CPU smoke test. The train-v1 GPU smoke tests
cover ``rtx3080-1.7b`` and ``rtx3080-safe`` at group size 8. See TRAINING_v1.md
for the measured settings and runtimes.
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Optional

from .exclusions import check_rows, check_tasks
from .gates import refuse_reserved_dev
from .presets import get_preset
from .rl import build_rows, make_reward_fn
from .tasks import load_tasks
from .world import World

__all__ = ["train", "train_sft"]


def _filter_kwargs(cls, kwargs: dict) -> dict:
    """Keep only arguments this TRL version's config accepts (field names drift across releases)."""
    params = set(inspect.signature(cls.__init__).parameters)
    return {k: v for k, v in kwargs.items() if k in params}


def _load(model_id: str, p, torch):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    model_kwargs: dict = {}
    if p.load_in_4bit and cuda:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if p.bf16 else torch.float16)
        model_kwargs["device_map"] = "auto"
    elif p.load_in_4bit:
        print("note: 4-bit loading needs CUDA; loading in full precision instead")
    if p.bf16 and (cuda or torch.backends.mps.is_available()):
        model_kwargs["dtype"] = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        lm = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    except TypeError:  # older transformers spell it torch_dtype
        if "dtype" in model_kwargs:
            model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
        lm = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    return lm, tok, cuda


def train_sft(sft_path: str, preset: str = "rtx3080", out: str = "runs/forecaster-sft", max_steps: int = 200,
              model: Optional[str] = None, seed: int = 0, *, config_overrides: Optional[dict] = None,
              callbacks: Optional[list] = None, allow_dev: bool = False) -> str:
    """Warm start: supervised fine-tuning on expert-iteration rows from ``rl.build_sft_rows``."""
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:  # pragma: no cover - optional dependency
        raise SystemExit(f"training needs the train extra: pip install -e '.[train]'  ({e})")
    p = get_preset(preset)
    with open(sft_path, encoding="utf-8") as f:
        sft_rows = [json.loads(line) for line in f if line.strip()]
    check_rows(sft_rows, "train_sft")
    refuse_reserved_dev(allow_dev=allow_dev, task_ids=[r.get("task_id", "") for r in sft_rows])
    lm, tok, cuda = _load(model or p.hf_model, p, torch)
    ds = load_dataset("json", data_files=sft_path, split="train")
    columns = ["prompt", "completion"]
    if "chat_template_kwargs" in ds.column_names:
        columns.append("chat_template_kwargs")
    ds = ds.select_columns(columns)
    lora = LoraConfig(r=max(p.lora_r, 8), lora_alpha=2 * max(p.lora_r, 8), lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules="all-linear")
    config = _filter_kwargs(SFTConfig, dict(
        output_dir=out, max_steps=max_steps, learning_rate=max(p.learning_rate, 1e-5) * 4,
        per_device_train_batch_size=max(1, p.per_device_batch // 2), gradient_accumulation_steps=max(1, p.grad_accum),
        logging_steps=5, save_steps=max_steps, seed=seed, bf16=bool(p.bf16 and cuda), gradient_checkpointing=True,
        report_to=[], completion_only_loss=True, max_length=p.max_prompt_length + p.max_completion_length,
        use_cpu=not cuda and not torch.backends.mps.is_available()))
    cfg = SFTConfig(**(config | (config_overrides or {})))
    trainer = SFTTrainer(model=lm, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora,
                         callbacks=callbacks)
    trainer.train()
    os.makedirs(out, exist_ok=True)
    trainer.save_model(out)
    return out


def train(db: str, tasks_path: str, preset: str = "rtx3080", out: str = "runs/forecaster", max_steps: int = 200,
          model: Optional[str] = None, beta: float = 0.02, temperature: float = 0.9, seed: int = 0,
          logging_steps: int = 5, save_steps: int = 100, init_adapter: Optional[str] = None, *,
          config_overrides: Optional[dict] = None, callbacks: Optional[list] = None,
          reward_format_bonus: float = 0.05, allow_dev: bool = False) -> str:
    """GRPO. ``init_adapter`` continues from an SFT warm-start adapter directory."""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as e:  # pragma: no cover - optional dependency
        raise SystemExit(f"training needs the train extra: pip install -e '.[train]'  ({e})")
    from ..data import MarketStore

    p = get_preset(preset)
    model_id = model or p.hf_model
    world = World(MarketStore(db, readonly=True))
    tasks = load_tasks(tasks_path)
    check_tasks(tasks, "train", world)
    refuse_reserved_dev(tasks, allow_dev=allow_dev)
    rows = build_rows(world, tasks, k=p.context_k)
    ds = Dataset.from_list(rows)
    lm, tok, cuda = _load(model_id, p, torch)
    peft_config = None
    if init_adapter:
        lm = PeftModel.from_pretrained(lm, init_adapter, is_trainable=True)
    else:
        peft_config = LoraConfig(r=p.lora_r, lora_alpha=2 * p.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                 target_modules="all-linear")
    config = _filter_kwargs(GRPOConfig, dict(
        output_dir=out, max_steps=max_steps, learning_rate=p.learning_rate,
        per_device_train_batch_size=p.per_device_batch, gradient_accumulation_steps=p.grad_accum,
        num_generations=p.num_generations, max_prompt_length=p.max_prompt_length,
        max_completion_length=p.max_completion_length, temperature=temperature, beta=beta,
        logging_steps=logging_steps, save_steps=save_steps, seed=seed, bf16=bool(p.bf16 and cuda),
        gradient_checkpointing=True, report_to=[], remove_unused_columns=False,
        use_cpu=not cuda and not torch.backends.mps.is_available()))
    cfg = GRPOConfig(**(config | (config_overrides or {})))
    reward = make_reward_fn(world, k=p.context_k, format_bonus=reward_format_bonus)
    trainer = GRPOTrainer(model=lm, reward_funcs=[reward], args=cfg, train_dataset=ds,
                          processing_class=tok, peft_config=peft_config, callbacks=callbacks)
    trainer.train()
    os.makedirs(out, exist_ok=True)
    trainer.save_model(out)
    return out
