"""LoRA trainer for the clue-only forecaster (needs torch, transformers, peft). See docs/build/DISTILL_PLAN.md.

The model reads the frozen system prompt and one user message (``data.make_prompt``) and gives one probability.

* ``target_mode="soft"``: a :class:`~implied.distill.losses.ValueHead` on the last prompt token's hidden state gives
  ``logit q = logit(b) + w.h + c``; loss = Bernoulli cross-entropy to ``target_p``. No answer text is generated.
* ``target_mode="text"``: the answer string "0.37" followed by ``<|im_end|>``; standard SFT loss on those tokens only.

Both go through the same loop: seeded data order, gradient accumulation, checkpoints with optimiser and RNG state
(resume continues bit for bit on CPU), a run manifest with config, data and adapter hashes.
Thinking is disabled in the chat template (``enable_thinking=False``).
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from . import data as D
from .losses import ValueHead, masked_answer_loss, select_answer_positions, soft_label_kl, soft_label_loss
from .config import TrainConfig, select_rows  # torch-free (tunetruth imports them without torch)
from .manifest import build_manifest, sha256_file, sha256_json, write_manifest
from .targets import answer_text, parse_answer, soft_target

__all__ = ["TrainConfig", "load_model", "render_prompt", "encode_row", "train", "predict", "vram_precheck",
           "lr_factor", "latest_checkpoint", "load_trained", "plan_steps", "adapter_hash", "quant4_config",
           "fold_run_config", "predict_oof", "FORMS", "select_rows"]

FORMS = ("Q", "Q0")  # Q: the HP message as stored; Q0: the same message with "clues":[] (D-73 item 1)

CHAT = {"enable_thinking": False}


# ------------------------------------------------------------------ pure helpers
def lr_factor(step: int, warmup: int, total: int, floor: float = 0.1) -> float:
    """Linear warm-up to 1, then cosine decay to ``floor``. ``step`` counts optimiser steps already taken."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if total <= warmup:
        return 1.0
    frac = min(max((step - warmup) / (total - warmup), 0.0), 1.0)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * frac))


def plan_steps(cfg: TrainConfig, n_rows: int) -> int:
    if cfg.max_steps:
        return cfg.max_steps
    return max(1, math.ceil(cfg.epochs * n_rows / (cfg.micro_batch * cfg.grad_accum)))


def row_index(cfg: TrainConfig, n_rows: int, i: int) -> int:
    """Row used by the i-th micro-batch element overall: epoch e is a fixed permutation seeded by (seed, e)."""
    epoch, pos = divmod(i, n_rows)
    order = list(range(n_rows))
    random.Random(cfg.seed * 1_000_003 + epoch).shuffle(order)
    return order[pos]


# ------------------------------------------------------------------ model and encoding
def _device(cfg_device: str) -> str:
    return "cpu" if cfg_device == "cpu" or not torch.cuda.is_available() else "cuda"


def quant4_config(dtype):
    """The NF4 QLoRA base config of ``--quant4`` (candidates C4/C5): 4-bit NF4 weights, double quantisation, compute in
    ``dtype``. One function, so the CPU import check in the tests loads exactly what a GPU run loads."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=dtype)


def load_model(model_path: str, device: str, quant4: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw: dict = {}
    if quant4:
        if device != "cuda":
            raise SystemExit("quant4 needs CUDA")
        kw = {"quantization_config": quant4_config(dtype), "device_map": {"": 0}}
    lm = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, local_files_only=True, **kw)
    return lm, tok


def render_prompt(tok, user: str) -> str:
    """The chat-template text up to and including the assistant prefix (thinking disabled: for Qwen3 it ends with an
    empty think block)."""
    return tok.apply_chat_template([{"role": "system", "content": D.SYSTEM}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True, **CHAT)


def _end_id(tok) -> int:
    i = tok.convert_tokens_to_ids("<|im_end|>")
    return i if isinstance(i, int) and i >= 0 and i != tok.unk_token_id else tok.eos_token_id


def encode_row(tok, row: dict, mode: str, with_answer: bool = True) -> dict:
    """Token ids of one row: ``ids``; for text mode the ``labels`` (-100 except the answer and ``<|im_end|>``);
    ``prompt_len``; for soft mode ``y`` and ``b``."""
    prompt = tok(render_prompt(tok, row["prompt"]), add_special_tokens=False)["input_ids"]
    out = {"task_id": row["task_id"], "b": row["b"], "prompt_len": len(prompt), "ids": prompt}
    if mode == "text" and with_answer:
        ans = tok(answer_text(row["target_p"]), add_special_tokens=False)["input_ids"] + [_end_id(tok)]
        out["ids"] = prompt + ans
        out["labels"] = [-100] * len(prompt) + ans
    if row.get("target_p") is not None:
        out["y"] = soft_target(row["target_p"])
    return out


def _collate(items: Sequence[dict], pad_id: int, device: str) -> dict:
    n = max(len(x["ids"]) for x in items)
    ids = torch.full((len(items), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    labels = torch.full((len(items), n), -100, dtype=torch.long)
    for i, x in enumerate(items):
        ids[i, :len(x["ids"])] = torch.tensor(x["ids"])
        mask[i, :len(x["ids"])] = 1
        if "labels" in x:
            labels[i, :len(x["labels"])] = torch.tensor(x["labels"])
    last = torch.tensor([x["prompt_len"] - 1 for x in items])
    return {"ids": ids.to(device), "mask": mask.to(device), "labels": labels.to(device), "last": last.to(device),
            "b": torch.tensor([x["b"] for x in items]).to(device),
            "y": torch.tensor([x.get("y", 0.5) for x in items]).to(device)}


def _hidden(model, ids, mask):
    """Last hidden states (B, T, H) from the transformer body: the (T, vocab) logits are never built."""
    body = model.get_base_model().model
    return body(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state


def _loss(model, head, batch: dict, mode: str, autocast):
    with autocast:
        h = _hidden(model, batch["ids"], batch["mask"])
        if mode == "soft":
            last = h[torch.arange(h.shape[0]), batch["last"]]
            logit_q = head(last, batch["b"])
            return soft_label_loss(logit_q, batch["y"]), {"kl": float(soft_label_kl(logit_q.detach(), batch["y"]).mean())}
        states, targets = select_answer_positions(h, batch["labels"])
        logits = model.get_base_model().lm_head(states)
    return masked_answer_loss(logits, targets), {}


def adapter_hash(path) -> str:
    return sha256_file(Path(path) / "adapter_model.safetensors")


# ------------------------------------------------------------------ checkpoints
def latest_checkpoint(out) -> Optional[Path]:
    done = [p for p in Path(out).glob("ckpt-*") if (p / "state.json").exists()]
    return max(done, key=lambda p: int(p.name.split("-")[1])) if done else None


def _save_checkpoint(out: Path, step: int, model, head, opt, cfg: TrainConfig, data_sha: str, n_rows: int, keep: int):
    tmp = out / f"ckpt-{step:05d}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp))
    torch.save(head.state_dict(), tmp / "head.pt")
    torch.save({"optimizer": opt.state_dict(), "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "py_random": random.getstate(), "numpy": np.random.get_state()}, tmp / "optim.pt")
    (tmp / "state.json").write_text(json.dumps({"step": step, "config_sha256": sha256_json(_run_key(cfg)),
                                                "data_sha256": data_sha, "n_rows": n_rows}), encoding="utf-8")
    final = out / f"ckpt-{step:05d}"
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    old = sorted((p for p in out.glob("ckpt-*") if (p / "state.json").exists()), key=lambda p: int(p.name.split("-")[1]))
    for p in old[:-keep] if keep > 0 else []:
        shutil.rmtree(p)


def _run_key(cfg: TrainConfig) -> dict:
    """The part of the config a resumed run must share with the checkpoint (not where it saves or how often)."""
    d = asdict(cfg)
    for k in ("out", "save_every", "keep_checkpoints", "device", "memory_fraction", "limit_rows"):
        d.pop(k)
    return d


def vram_precheck(min_free_gib: float, device: str) -> dict:
    """Refuse to start a GPU run unless this much of the card is free. CPU runs pass."""
    if device != "cuda":
        return {"device": "cpu"}
    free, total = torch.cuda.mem_get_info(0)
    info = {"device": "cuda", "free_gib": free / 2**30, "total_gib": total / 2**30,
            "name": torch.cuda.get_device_name(0)}
    if free / 2**30 < min_free_gib:
        raise SystemExit(f"only {info['free_gib']:.2f} GiB of {info['total_gib']:.2f} GiB is free on {info['name']}; "
                         f"this run needs {min_free_gib} GiB. Close the other GPU user (Ollama, a local model) first.")
    return info


# ------------------------------------------------------------------ train
def _build(cfg: TrainConfig, device: str):
    from peft import LoraConfig, get_peft_model

    lm, tok = load_model(cfg.model_path, device, cfg.quant4)
    if not cfg.quant4:  # from_pretrained leaves the model on the CPU; an NF4 model is already placed by device_map
        lm = lm.to(device)
    if cfg.grad_checkpointing:
        if hasattr(lm, "activation_checkpointing_enable"):  # transformers >= 5.2x renamed it
            lm.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, task_type="CAUSAL_LM",
                      target_modules="all-linear")
    model = get_peft_model(lm, lora)
    head = ValueHead(lm.config.hidden_size, anchor=cfg.anchor_b).to(device)
    return model, head, tok


def train(cfg: TrainConfig, *, on_step: Optional[Callable[[dict], None]] = None, log=print) -> dict:
    """Train, checkpointing every ``save_every`` steps; resume from the latest checkpoint in ``cfg.out``. Returns the
    manifest. Held-out-fold predictions are the caller's job (see ``predict``)."""
    device = _device(cfg.device)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_all = D.load_rows(cfg.data)  # the guard runs here (whole file, TUNE rows included): exclusions, windows, no TUNE realised
    rows, held = select_rows(cfg, rows_all)
    if not rows:
        raise SystemExit("no training rows after the filters")
    if device == "cuda":
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(cfg.memory_fraction, 0)
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    model, head, tok = _build(cfg, device)
    enc = [encode_row(tok, r, cfg.target_mode) for r in rows]
    over = [e["task_id"] for e in enc if len(e["ids"]) > cfg.max_prompt_tokens]
    if over and not cfg.skip_overlong:
        raise SystemExit(f"{len(over)} row(s) exceed max_prompt_tokens={cfg.max_prompt_tokens} (longest "
                         f"{max(len(e['ids']) for e in enc)}); tighten the context caps or pass skip_overlong")
    if over:
        enc = [e for e in enc if len(e["ids"]) <= cfg.max_prompt_tokens]
    n = len(enc)
    total = plan_steps(cfg, n)
    data_sha = sha256_file(cfg.data)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params, "lr": cfg.lr, "base_lr": cfg.lr},
                             {"params": list(head.parameters()), "lr": cfg.head_lr, "base_lr": cfg.head_lr}],
                            weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
    step = 0
    ck = latest_checkpoint(out)
    if ck is not None:
        st = json.loads((ck / "state.json").read_text(encoding="utf-8"))
        if st["config_sha256"] != sha256_json(_run_key(cfg)) or st["data_sha256"] != data_sha:
            raise SystemExit(f"{ck} was written by another config or data file; use a new --out")
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        head.load_state_dict(torch.load(ck / "head.pt", map_location=device))
        state = torch.load(ck / "optim.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_cpu"])
        if state["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        random.setstate(state["py_random"])
        np.random.set_state(state["numpy"])
        step = st["step"]
        log(f"resumed from {ck.name} at step {step}")
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda"
                else torch.autocast("cpu", enabled=False))
    model.train()
    head.train()
    t0 = time.time()
    logf = open(out / "train_log.jsonl", "a", encoding="utf-8", newline="\n")
    per = cfg.micro_batch * cfg.grad_accum
    while step < total:
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_factor(step, cfg.warmup_steps, total)
        loss_sum, kl_sum, micro = 0.0, 0.0, 0
        for a in range(cfg.grad_accum):
            first = step * per + a * cfg.micro_batch
            items = [enc[row_index(cfg, n, first + j)] for j in range(cfg.micro_batch)]
            batch = _collate(items, tok.pad_token_id, device)
            loss, extra = _loss(model, head, batch, cfg.target_mode, autocast)
            (loss / cfg.grad_accum).backward()
            loss_sum += float(loss.detach())
            kl_sum += extra.get("kl", 0.0)
            micro += 1
        gnorm = float(torch.nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        info = {"step": step, "of": total, "loss": loss_sum / micro, "kl": kl_sum / micro if kl_sum else None,
                "grad_norm": gnorm, "lr": opt.param_groups[0]["lr"], "elapsed_s": round(time.time() - t0, 1)}
        if device == "cuda":
            info["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
            info["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        if not math.isfinite(info["loss"]):
            raise SystemExit(f"step {step}: loss is {info['loss']}; stopping before a checkpoint is overwritten")
        logf.write(json.dumps(info) + "\n")
        logf.flush()
        if on_step:
            on_step(info)
        if step % 5 == 0 or step == total:
            log(json.dumps(info))
        if cfg.save_every and step % cfg.save_every == 0 and step < total:
            _save_checkpoint(out, step, model, head, opt, cfg, data_sha, n, cfg.keep_checkpoints)
    logf.close()
    final = out / "final"
    model.save_pretrained(str(final))
    torch.save(head.state_dict(), final / "head.pt")
    peaks = ({"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved()} if device == "cuda" else {})
    man = build_manifest(cfg, cfg.data, final, extra={
        "steps": step, "rows_used": n, "rows_overlong_skipped": len(over), "held_out_rows": len(held),
        "system_sha256": sha256_json({"system": D.SYSTEM}), "model_path": cfg.model_path, "device": device,
        "wall_seconds": round(time.time() - t0, 1), **peaks}, cwd=Path(__file__).parent)
    write_manifest(man, out / "run_manifest.json")
    (out / "done.json").write_text(json.dumps({"adapter_sha256": man["adapter_sha256"], "head_sha256": man["head_sha256"],
                                               "steps": step}), encoding="utf-8")
    return man


# ------------------------------------------------------------------ predict
def load_trained(cfg: TrainConfig, adapter_dir, device: Optional[str] = None):
    from peft import PeftModel

    device = device or _device(cfg.device)
    lm, tok = load_model(cfg.model_path, device, cfg.quant4)
    model = PeftModel.from_pretrained(lm, str(adapter_dir))
    if not cfg.quant4:  # a bitsandbytes model is already on the GPU and cannot be moved
        model = model.to(device)
    head = ValueHead(lm.config.hidden_size, anchor=cfg.anchor_b).to(device)
    head.load_state_dict(torch.load(Path(adapter_dir) / "head.pt", map_location=device))
    model.eval()
    head.eval()
    return model, head, tok


def fold_run_config(run_dir, device: str = "auto"):
    """(config, manifest) of a finished out-of-fold run, read from its own ``run_manifest.json``. Refuses a run that
    trained on every TRAIN row (fold -1: in-sample), a data file or adapter that changed since the run."""
    run_dir = Path(run_dir)
    from .manifest import read_manifest

    man = read_manifest(run_dir / "run_manifest.json")
    fields = TrainConfig.__dataclass_fields__
    c = dict({k: v for k, v in man["config"].items() if k in fields}, device=device, out=str(run_dir))
    if c.get("quant4") and device == "cpu":
        raise ValueError("quant4 needs CUDA")
    cfg = TrainConfig(**c)
    if cfg.fold < 0 or cfg.folds < 2:
        raise ValueError(f"{run_dir} is not an out-of-fold run (fold {cfg.fold}): its adapter saw every TRAIN row")
    if sha256_file(cfg.data) != man["data_sha256"]:
        raise ValueError(f"{cfg.data} changed since {run_dir} was trained")
    if adapter_hash(run_dir / "final") != man["adapter_sha256"]:
        raise ValueError(f"{run_dir / 'final'} is not the adapter the manifest records")
    return cfg, man


def predict_oof(run_dir, form: str = "Q", device: str = "auto"):
    """Out-of-fold predictions of one fold run on its held-out TRAIN rows, in form Q (as trained) or Q0 (the same
    rows with ``"clues":[]``). The rows are the run's own held-out fold (``select_rows`` with the run's config), so an
    adapter never predicts a row of the events it trained on. Returns (predictions, config)."""
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}")
    cfg, _ = fold_run_config(run_dir, device)
    trained, held = select_rows(cfg, D.load_rows(cfg.data))
    if {r["event_id"] for r in trained} & {r["event_id"] for r in held}:
        raise RuntimeError("held-out rows share an event with the training rows")  # select_rows forbids this
    rows = D.q0_rows(held) if form == "Q0" else held
    return predict(cfg, Path(run_dir) / "final", rows), cfg


@torch.no_grad()
def predict(cfg: TrainConfig, adapter_dir, rows: Sequence[dict], batch_size: int = 1) -> list:
    """One probability per row: [{"task_id", "p", "fallback"}]. Rows never need a target. No row is skipped or
    truncated: a prompt over ``max_prompt_tokens`` raises. Soft mode reads the value head; text mode decodes greedily
    and a reply that does not follow the fixed format falls back to ``b`` (flagged)."""
    device = _device(cfg.device)
    model, head, tok = load_trained(cfg, adapter_dir, device)
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda"
                else torch.autocast("cpu", enabled=False))
    out = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        enc = [encode_row(tok, r, cfg.target_mode, with_answer=False) for r in chunk]
        for e in enc:
            if len(e["ids"]) > cfg.max_prompt_tokens:
                raise ValueError(f"{e['task_id']}: {len(e['ids'])} tokens exceed max_prompt_tokens={cfg.max_prompt_tokens}")
        batch = _collate(enc, tok.pad_token_id, device)
        if cfg.target_mode == "soft":
            with autocast:
                h = _hidden(model, batch["ids"], batch["mask"])
                last = h[torch.arange(h.shape[0]), batch["last"]]
                p = torch.sigmoid(head(last, batch["b"])).tolist()
            out += [{"task_id": r["task_id"], "p": float(x), "fallback": False} for r, x in zip(chunk, p)]
        else:
            for r, e in zip(chunk, enc):  # one at a time: no padding in generation
                ids = torch.tensor([e["ids"]], device=device)
                with autocast:
                    gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=8,
                                         do_sample=False, pad_token_id=tok.pad_token_id)
                text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
                p = parse_answer(text)
                out.append({"task_id": r["task_id"], "p": r["b"] if p is None else p, "fallback": p is None})
    return out
