"""GRPO on real outcomes with TRL 1.19 (plan, rung 5): four reasoned answers a question, rewarded by the Brier score.

The setting that decides whether this works is ``scale_rewards="none"``. TRL's own default divides by the standard deviation
within each question, and with that the published study collapsed to answers of exactly 0 or 1.

One thing the plan leaves open was fixed here before any run: ``loss_type="dr_grpo"``. The plan's two closest studies used
Dr. GRPO, and TRL 1.19 would otherwise use "dapo".
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from . import data as D
from .messages import REASONED, chat, parse_probability
from .models import (MAX_PROMPT_TOKENS, MODELS, append_jsonl, code_commit, encode, gpu_stats, load, now, progress, read_jsonl, should_stop,
                     stop_now, write_json)
from .infer import most_common_share
from .trainer import SelfStop

__all__ = ["Config", "reward", "pick_rows", "trl_arguments", "collapse_reason", "make_trainer", "train"]

READABLE_BONUS, UNREADABLE = 0.5, -1.0


@dataclass
class Config:
    size: str
    field: str = "prompt"
    seed: int = 0
    lr: float = 1e-5
    samples: int = 4
    questions_per_step: int = 4
    temperature: float = 1.0
    top_p: float = 1.0
    max_new_tokens: int = 200
    lora_r: int = 16
    lora_alpha: int = 32
    max_questions: int = 0  # 0: one pass over every training event; otherwise the first in hash order
    max_prompt_tokens: int = MAX_PROMPT_TOKENS

    def __post_init__(self):
        if self.size not in MODELS or self.field not in D.PROMPT_FIELDS:
            raise ValueError(f"unknown setting in {self}")


def reward(text: str, outcome: float) -> float:
    """1 - (p - y)^2 + 0.5 for a readable answer, -1 for an unreadable one."""
    p = parse_probability(text)
    return UNREADABLE if p is None else 1.0 - (p - float(outcome)) ** 2 + READABLE_BONUS


def pick_rows(cfg: Config, rows: Sequence[dict]) -> list:
    """One row per training event, picked by hash, in hash order; a whole number of steps."""
    if any(r["split"] != "train" for r in rows):
        raise D.DataError("only training rows may be trained on")
    best: dict = {}
    for r in rows:
        k = (D.hash_int("grpo", r["row_id"]), r["row_id"])
        if r["event_id"] not in best or k < best[r["event_id"]][0]:
            best[r["event_id"]] = (k, r)
    out = [r for _, r in sorted(best.values(), key=lambda x: x[0])]
    n = min(len(out), cfg.max_questions or len(out))
    return out[:n - n % cfg.questions_per_step]


def trl_arguments(cfg: Config, out, device: str, save_every: int = 10) -> dict:
    """The arguments for ``trl.GRPOConfig``. All of them must exist in this TRL version: nothing is filtered away silently."""
    kwargs = dict(
        output_dir=str(out), seed=cfg.seed, learning_rate=cfg.lr, lr_scheduler_type="cosine", warmup_steps=0.1, num_train_epochs=1,
        per_device_train_batch_size=cfg.samples, gradient_accumulation_steps=cfg.questions_per_step, num_generations=cfg.samples,
        max_completion_length=cfg.max_new_tokens, temperature=cfg.temperature, top_p=cfg.top_p, top_k=0,
        scale_rewards="none", beta=0.0, loss_type="dr_grpo", weight_decay=0.0, max_grad_norm=1.0,
        chat_template_kwargs={"enable_thinking": False}, remove_unused_columns=False, report_to=[], logging_steps=5,
        save_strategy="steps", save_steps=save_every, save_total_limit=1, disable_tqdm=True,
        gradient_checkpointing=device == "cuda", bf16=device == "cuda", use_cpu=device != "cuda")
    if device == "cuda":
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return kwargs


def collapse_reason(answers: Sequence[dict]) -> Optional[str]:
    """The plan's three stop signs on the last 160 answers, or None. ``answers``: {"row_id", "p" (None = unreadable)}."""
    last = list(answers)[-160:]
    p = [a["p"] for a in last if a["p"] is not None]
    if len(p) < 0.8 * len(last):
        return f"only {len(p)} of the last {len(last)} answers are readable"
    if sum(x < 0.02 or x > 0.98 for x in p) > 0.5 * len(last):
        return "more than half of the last answers are below 0.02 or above 0.98"
    by: dict = {}
    for a in last:
        if a["p"] is not None:
            by.setdefault(a["row_id"], []).append(a["p"])
    spread = float(np.std([np.mean(v) for v in by.values()]))
    if spread < 0.03:
        return f"the answers differ by only {spread:.3f} between questions"
    return None


def make_trainer(cfg: Config, rows: Sequence[dict], labels: Mapping[str, dict], out, *, device: str = "cuda", save_every: int = 10,
                 label: str = "grpo", check_every: int = 20):
    """(trainer, state). ``state`` tells afterwards why the run ended: {"stop": bool, "failed": reason or None}."""
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lm, tok = load(cfg.size, device)
    for r in rows:
        encode(tok, r[cfg.field], REASONED, cfg.max_prompt_tokens)  # raises on a prompt that is too long
    ds = Dataset.from_list([{"prompt": chat(r[cfg.field], REASONED), "y": float(labels[r["row_id"]]["outcome"]),
                             "row_id": r["row_id"]} for r in rows])
    state = {"stop": False, "failed": None, "last": now()}
    log = out / "answers.jsonl"

    def outcome_reward(completions, y, row_id, trainer_state=None, **_):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        rs = [reward(t, v) for t, v in zip(texts, y)]
        step = int(trainer_state.global_step) + 1 if trainer_state is not None else 0
        append_jsonl(log, [{"step": step, "row_id": i, "p": parse_probability(t), "y": v, "reward": r, "text": t}
                           for i, t, v, r in zip(row_id, texts, y, rs)])
        return rs

    class Watch(TrainerCallback):
        def on_step_end(self, args, st, control, **kw):
            t, state["last"] = now() - state["last"], now()
            append_jsonl(out / "steps.jsonl", [{"step": st.global_step, "seconds": round(t, 2)}])
            if st.global_step % 5 == 0:
                last = read_jsonl(log)[-160:]
                c = most_common_share([a["p"] for a in last])
                if c["warning"]:
                    progress(f"WARNING {label}: {c['share']:.0%} of the last {len(last)} answers are {c['value']}")
                progress(f"{label}: step {st.global_step}/{st.max_steps}, reward {np.mean([a['reward'] for a in last]):.3f}, "
                         f"readable {np.mean([a['p'] is not None for a in last]):.0%}, {t:.0f} s a step")
            if st.global_step % check_every == 0:
                state["failed"] = collapse_reason(read_jsonl(log))
                if state["failed"]:
                    control.should_save = control.should_training_stop = True
            if should_stop() and st.global_step < st.max_steps:
                state["stop"] = control.should_save = control.should_training_stop = True

        def on_log(self, args, st, control, logs=None, **kw):
            if logs and any(isinstance(v, float) and not math.isfinite(v) for k, v in logs.items() if k in ("loss", "grad_norm")):
                state["failed"] = f"step {st.global_step}: loss {logs.get('loss')}, gradient {logs.get('grad_norm')}"
                control.should_training_stop = True

    trainer = GRPOTrainer(
        model=lm, reward_funcs=[outcome_reward], args=GRPOConfig(**trl_arguments(cfg, out / "hf", device, save_every)),
        train_dataset=ds, processing_class=tok, callbacks=[Watch()],
        peft_config=LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                               target_modules="all-linear"))
    if trainer.scale_rewards != "none" or trainer.beta != 0.0:
        raise SystemExit(f"TRL runs with scale_rewards={trainer.scale_rewards!r}, beta={trainer.beta}: not the plan's setting")
    return trainer, state


def train(cfg: Config, rows: Sequence[dict], labels: Mapping[str, dict], out, *, device: str = "cuda", save_every: int = 10,
          label: str = "grpo", data_key: str = "") -> dict:
    """One pass of GRPO; leaves ``out/final``. ``rows``: training rows (one per event is picked here)."""
    from transformers.trainer_utils import get_last_checkpoint

    from implied.distill.manifest import sha256_file, sha256_json

    out = Path(out)
    if (out / "train.json").exists():
        return json.loads((out / "train.json").read_text(encoding="utf-8"))
    use = pick_rows(cfg, rows)
    key = sha256_json({"cfg": asdict(cfg), "data": data_key, "ids": [r["row_id"] for r in use]})
    out.mkdir(parents=True, exist_ok=True)
    if (out / "key.json").exists():
        if json.loads((out / "key.json").read_text(encoding="utf-8"))["key"] != key:
            raise SystemExit(f"{out} belongs to another configuration or dataset; use a new folder")
    else:
        write_json(out / "key.json", {"key": key})
    ck = get_last_checkpoint(str(out / "hf")) if (out / "hf").is_dir() else None
    at = int(Path(ck).name.split("-")[1]) if ck else 0
    for name in ("answers.jsonl", "steps.jsonl"):  # what came after the checkpoint is done again
        keep = [x for x in read_jsonl(out / name) if x["step"] <= at]
        (out / name).write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in keep), encoding="utf-8", newline="\n")
    trainer, state = make_trainer(cfg, use, labels, out, device=device, save_every=save_every, label=label)
    state["last"] = now()
    trainer.train(resume_from_checkpoint=ck)
    if state["stop"]:
        stop_now(f"{label}: saved at step {trainer.state.global_step} of {trainer.state.max_steps}")
    if state["failed"]:
        raise SelfStop(state["failed"])
    trainer.save_model(str(out / "final"))
    steps = [x["seconds"] for x in read_jsonl(out / "steps.jsonl")]
    facts = {"config": asdict(cfg), "key": key, "questions": len(use), "steps": trainer.state.global_step,
             "median_step_s": float(np.median(steps)), "sum_step_s": float(sum(steps)), "scale_rewards": trainer.scale_rewards,
             "most_common_answer_last_160": most_common_share([a["p"] for a in read_jsonl(out / "answers.jsonl")[-160:]]),
             "adapter_sha256": sha256_file(out / "final" / "adapter_model.safetensors"),
             "code_commit": code_commit(), "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **gpu_stats()}
    write_json(out / "train.json", facts)
    return facts
