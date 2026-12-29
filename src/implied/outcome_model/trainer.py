"""Outcome training (plan, rung 4): LoRA plus a probability head, log loss against what really happened.

    logit q = w . h + c                      (anchor "none": the first answer is 0.5)
    logit q = logit(baseline) + w . h + c    (anchor "baseline": the first answer is the formula's answer)

h is the model's state after the last token of the direct message. The loss of a row counts 1 / (rows of its event).
A stop request is looked at after every step: the run saves everything (weights, optimiser, random states) and exits with
code 75. Started again, it goes on and ends with the same weights as a run that was never stopped (exactly so on the CPU).
"""

from __future__ import annotations

import json
import math
import random
import shutil
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

from . import data as D
from .messages import DIRECT, clip
from .models import (MAX_PROMPT_TOKENS, MODELS, append_jsonl, autocast, code_commit, encode, gpu_stats, load, now, progress, read_jsonl,
                     seed_all, should_stop, stop_now, write_json)

__all__ = ["Config", "SelfStop", "targets", "shuffled_outcomes", "SlowSteps", "train", "predict", "order_of", "lr_factor"]


@dataclass
class Config:
    size: str  # "1.7b" | "4b" | "tiny"
    anchor: str = "none"  # "none" | "baseline"
    target: str = "outcome"  # "outcome" | "mixed" (half outcome, half price a week later, where stored) | "shuffled"
    field: str = "prompt"  # "prompt" | "prompt_nonews"
    lr: float = 1e-4
    head_lr: float = 1e-3
    seed: int = 0
    epochs: int = 2
    rows_per_step: int = 16
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    warmup_steps: int = 10
    lr_floor: float = 0.1  # the cosine ends at this share of the learning rate
    max_prompt_tokens: int = MAX_PROMPT_TOKENS
    micro_tokens: int = 3600  # one forward pass holds at most this many tokens, padding included
    max_steps: int = 0  # speed tests only

    def __post_init__(self):
        if self.size not in MODELS or self.anchor not in ("none", "baseline") or self.field not in D.PROMPT_FIELDS:
            raise ValueError(f"unknown setting in {self}")
        if self.target not in ("outcome", "mixed", "shuffled"):
            raise ValueError(f"target {self.target!r}")


class SelfStop(Exception):
    """The run ends itself (plan, section 9). It counts as failed and the queue goes on."""


class SlowSteps:
    """True once ``run`` steps in a row took more than 3 times the median time per token of this start. The first steps after
    a start are left out, because they load and compile."""

    def __init__(self, factor: float = 3.0, run: int = 5, first: int = 20):
        self.factor, self.run, self.first, self.t = factor, run, first, []

    def add(self, seconds: float, tokens: int) -> bool:
        self.t.append(seconds / max(tokens, 1))
        if len(self.t) < self.first + self.run:
            return False
        limit = self.factor * statistics.median(self.t[2:-self.run])
        return all(x > limit for x in self.t[-self.run:])


# ------------------------------------------------------------------ targets and order
def shuffled_outcomes(rows: Sequence[dict], labels: Mapping[str, dict], seed: int = 0) -> dict:
    """The control: every event gets the answers of another event, so any real link between text and answer is gone while the
    share of YES stays about the same. Events stand in a fixed random circle and take the answers of their neighbour."""
    of: dict = {}
    for r in sorted(rows, key=lambda r: r["row_id"]):
        of.setdefault(r["event_id"], []).append(r["row_id"])
    ring = sorted(of, key=lambda e: (D.hash_int(f"shuffle|{seed}", str(e)), str(e)))
    if len(ring) < 2:
        raise ValueError("shuffling needs at least two events")
    out = {}
    for i, e in enumerate(ring):
        other = of[ring[(i + 1) % len(ring)]]
        for j, rid in enumerate(of[e]):
            out[rid] = float(labels[other[j % len(other)]]["outcome"])
    return out


def targets(cfg: Config, rows: Sequence[dict], labels: Mapping[str, dict]) -> dict:
    if any(r["split"] != "train" for r in rows):
        raise D.DataError("only training rows may be trained on")
    if cfg.target == "shuffled":
        return shuffled_outcomes(rows, labels, cfg.seed)
    out = {}
    for r in rows:
        x = labels[r["row_id"]]
        y = float(x["outcome"])
        out[r["row_id"]] = 0.5 * y + 0.5 * float(x["p7"]) if cfg.target == "mixed" and x.get("p7") is not None else y
    return out


def order_of(n: int, epochs: int, seed: int) -> list:
    """Row numbers in the order of training: every epoch is its own fixed shuffle."""
    out = []
    for e in range(epochs):
        one = list(range(n))
        random.Random(seed * 1_000_003 + e).shuffle(one)
        out += one
    return out


def lr_factor(step: int, warmup: int, total: int, floor: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min((step - warmup) / max(total - warmup, 1), 1.0)))


# ------------------------------------------------------------------ model
def _build(cfg: Config, device: str):
    import torch
    from peft import LoraConfig, get_peft_model

    from implied.distill.losses import ValueHead

    lm, tok = load(cfg.size, device)
    lm.config.use_cache = False
    if device == "cuda":
        kw = {"use_reentrant": False}
        if hasattr(lm, "activation_checkpointing_enable"):
            lm.activation_checkpointing_enable(activation_checkpointing_kwargs=kw)
        else:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw)
    model = get_peft_model(lm, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                          task_type="CAUSAL_LM", target_modules="all-linear"))
    head = ValueHead(lm.config.hidden_size, anchor=cfg.anchor == "baseline").to(device)
    assert all("lora" in n for n, p in model.named_parameters() if p.requires_grad), "only LoRA weights may be trained"
    return model, head, tok, torch


def _pack(items: Sequence[dict], limit: int) -> list:
    """The rows of one step in a few passes of similar length, each at most ``limit`` tokens with padding."""
    out: list = []
    for x in sorted(items, key=lambda x: (-len(x["ids"]), x["row_id"])):
        if out and (len(out[-1]) + 1) * len(out[-1][0]["ids"]) <= limit:
            out[-1].append(x)
        else:
            out.append([x])
    return out


def _logits(torch, model, head, items, pad, device):
    n = max(len(x["ids"]) for x in items)
    ids = torch.full((len(items), n), pad, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for i, x in enumerate(items):
        ids[i, :len(x["ids"])] = torch.tensor(x["ids"])
        mask[i, :len(x["ids"])] = 1
    last = torch.tensor([len(x["ids"]) - 1 for x in items], device=device)
    h = model.get_base_model().model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state
    return head(h[torch.arange(len(items), device=device), last], torch.tensor([x["b"] for x in items], device=device))


def _encode(tok, cfg: Config, rows, anchors):
    out = []
    for r in rows:
        b = 0.5
        if cfg.anchor == "baseline":
            b = clip(anchors[r["row_id"]])
        out.append({"row_id": r["row_id"], "ids": encode(tok, r[cfg.field], DIRECT, cfg.max_prompt_tokens), "b": b,
                    "w": float(r["weight"])})
    return out


# ------------------------------------------------------------------ checkpoints
def _latest(out: Path) -> Optional[Path]:
    done = [p for p in out.glob("ckpt-*") if (p / "state.json").exists()]
    return max(done, key=lambda p: int(p.name.split("-")[1])) if done else None


def _save(out: Path, step: int, model, head, opt, key: str, torch) -> Path:
    tmp, final = out / f"tmp-{step:05d}", out / f"ckpt-{step:05d}"
    if final.exists():
        return final
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp))
    torch.save(head.state_dict(), tmp / "head.pt")
    torch.save({"opt": opt.state_dict(), "cpu": torch.get_rng_state(), "py": random.getstate(), "np": np.random.get_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp / "optim.pt")
    write_json(tmp / "state.json", {"step": step, "key": key})
    tmp.rename(final)
    for p in out.glob("ckpt-*"):  # this run's own older checkpoints
        if p != final:
            shutil.rmtree(p, ignore_errors=True)
    return final


def train(cfg: Config, rows: Sequence[dict], labels: Mapping[str, dict], out, *, anchors: Optional[Mapping[str, float]] = None,
          device: str = "cuda", save_every: int = 25, data_key: str = "", label: str = "train",
          on_step: Optional[Callable[[dict], None]] = None) -> dict:
    """Train on ``rows`` and leave ``out/final``. Returns the run's facts. Raises :class:`SelfStop`; exits with 75 on request."""
    from implied.distill.losses import soft_label_loss
    from implied.distill.manifest import sha256_file, sha256_json

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train.json").exists():
        return json.loads((out / "train.json").read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: r["row_id"])
    y = targets(cfg, rows, labels)
    seed_all(cfg.seed)
    model, head, tok, torch = _build(cfg, device)
    enc = _encode(tok, cfg, rows, anchors)
    for x in enc:
        x["y"] = y[x["row_id"]]
    mean_w = float(np.mean([x["w"] for x in enc]))
    order = order_of(len(enc), cfg.epochs, cfg.seed)
    total = math.ceil(len(order) / cfg.rows_per_step)
    end = min(total, cfg.max_steps) if cfg.max_steps else total
    key = sha256_json({"cfg": asdict(cfg), "data": data_key, "y": y, "anchors": [x["b"] for x in enc],
                       "ids": [x["row_id"] for x in enc]})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params, "lr": cfg.lr, "base": cfg.lr},
                             {"params": list(head.parameters()), "lr": cfg.head_lr, "base": cfg.head_lr}], weight_decay=0.0)
    step, ck = 0, _latest(out)
    if ck:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        st = json.loads((ck / "state.json").read_text(encoding="utf-8"))
        if st["key"] != key:
            raise SystemExit(f"{ck} belongs to another configuration or dataset; use a new folder")
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        head.load_state_dict(torch.load(ck / "head.pt", map_location=device))
        s = torch.load(ck / "optim.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(s["opt"])
        torch.set_rng_state(s["cpu"])
        random.setstate(s["py"])
        np.random.set_state(s["np"])
        if s["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(s["cuda"])
        step = st["step"]
        progress(f"{label}: goes on at step {step} of {end}")
    log = [x for x in read_jsonl(out / "steps.jsonl") if x["step"] <= step]  # steps after the checkpoint are done again
    (out / "steps.jsonl").write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in log), encoding="utf-8", newline="\n")
    model.train()
    head.train()
    slow, t_start = SlowSteps(), now()
    while step < end:
        t0 = now()
        for g in opt.param_groups:
            g["lr"] = g["base"] * lr_factor(step, cfg.warmup_steps, total, cfg.lr_floor)
        items = [enc[i] for i in order[step * cfg.rows_per_step:(step + 1) * cfg.rows_per_step]]
        loss_sum = 0.0
        for part in _pack(items, cfg.micro_tokens):
            with autocast(device):
                z = _logits(torch, model, head, part, tok.pad_token_id, device)
            loss = sum(x["w"] * soft_label_loss(z[i:i + 1], torch.tensor([x["y"]], device=device)) for i, x in enumerate(part))
            loss = loss / (mean_w * len(items))
            loss.backward()
            loss_sum += float(loss.detach())
        norm = float(torch.nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.0))
        if not (math.isfinite(loss_sum) and math.isfinite(norm)):
            raise SelfStop(f"step {step + 1}: the loss is {loss_sum} and the gradient {norm}")
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens = sum(len(x["ids"]) for x in items)
        info = {"step": step, "of": end, "loss": loss_sum, "grad": norm, "lr": opt.param_groups[0]["lr"],
                "seconds": round(now() - t0, 3), "tokens": tokens}
        append_jsonl(out / "steps.jsonl", [info])
        if on_step:
            on_step(info)
        if step % 5 == 0 or step == end:
            tail = [x["loss"] for x in read_jsonl(out / "steps.jsonl")[-20:]]
            progress(f"{label}: step {step}/{end}, loss {np.mean(tail):.3f} (last 20), {info['seconds']:.1f} s a step")
        if step < end:
            if should_stop():
                _save(out, step, model, head, opt, key, torch)
                stop_now(f"{label}: saved at step {step} of {end}")
            if slow.add(now() - t0, tokens):
                _save(out, step, model, head, opt, key, torch)
                raise SelfStop(f"step {step}: five steps in a row took over 3 times the usual time (memory spill or another program)")
            if step % save_every == 0:
                _save(out, step, model, head, opt, key, torch)
    model.save_pretrained(str(out / "final"))
    torch.save(head.state_dict(), out / "final" / "head.pt")
    log = read_jsonl(out / "steps.jsonl")
    facts = {"config": asdict(cfg), "key": key, "rows": len(enc), "events": len({r["event_id"] for r in rows}), "steps": step,
             "loss_first_20": float(np.mean([x["loss"] for x in log[:20]])), "loss_last_20": float(np.mean([x["loss"] for x in log[-20:]])),
             "median_step_s": statistics.median(x["seconds"] for x in log), "sum_step_s": sum(x["seconds"] for x in log),
             "adapter_sha256": sha256_file(out / "final" / "adapter_model.safetensors"),
             "head_sha256": sha256_file(out / "final" / "head.pt"), "code_commit": code_commit(),
             "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s_this_start": now() - t_start, **gpu_stats()}
    write_json(out / "train.json", facts)
    for p in out.glob("ckpt-*"):  # the final weights are saved; the optimiser state is not needed any more
        shutil.rmtree(p, ignore_errors=True)
    del model, head, opt, params
    if device == "cuda":
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    return facts


def predict(run, rows: Sequence[dict], out, *, anchors: Optional[Mapping[str, float]] = None, device: str = "cuda",
            label: str = "predict", budget: int = 8000) -> None:
    """Forecasts of a finished run for ``rows``, written to ``out`` one line a row; goes on after a stop."""
    import torch
    from peft import PeftModel

    from implied.distill.losses import ValueHead
    from implied.distill.manifest import sha256_file

    run = Path(run)
    facts = json.loads((run / "train.json").read_text(encoding="utf-8"))
    if sha256_file(run / "final" / "adapter_model.safetensors") != facts["adapter_sha256"]:
        raise SystemExit(f"{run / 'final'} is not the adapter that was trained there")
    cfg = Config(**facts["config"])
    done = {x["row_id"] for x in read_jsonl(out)}
    if done >= {r["row_id"] for r in rows}:
        return
    lm, tok = load(cfg.size, device)
    model = PeftModel.from_pretrained(lm, str(run / "final"))
    head = ValueHead(lm.config.hidden_size, anchor=cfg.anchor == "baseline").to(device)
    head.load_state_dict(torch.load(run / "final" / "head.pt", map_location=device))
    model.eval()
    head.eval()
    for part in _pack(_encode(tok, cfg, rows, anchors), budget):
        if all(x["row_id"] in done for x in part):
            continue
        if should_stop():
            stop_now(f"{label}: {len(done)} of {len(rows)} forecasts are written")
        with torch.no_grad(), autocast(device):
            p = torch.sigmoid(_logits(torch, model, head, part, tok.pad_token_id, device)).tolist()
        append_jsonl(out, [{"row_id": x["row_id"], "p": float(v)} for x, v in zip(part, p)])
        done |= {x["row_id"] for x in part}
    progress(f"{label}: {len(done)} forecasts written")
