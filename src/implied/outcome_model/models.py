"""The local models: where their weights are, loading them (offline, fixed snapshot), and the queue's stop request."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

__all__ = ["MODELS", "MAX_PROMPT_TOKENS", "STOPPED", "should_stop", "progress", "resolve", "load", "encode", "write_json",
           "append_jsonl", "read_jsonl", "gpu_stats", "autocast", "seed_all"]

# the snapshots the plan names (section 1); nothing is ever downloaded
MODELS = {"1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", False),
          "4b": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554", True),
          "tiny": ("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", "edca82771e1fad8f0b7ce110ffe770c682043fec", False)}
MEMORY_SHARE = 0.86  # of the card's 10 GB; the desktop holds almost 1 GB
MAX_PROMPT_TOKENS = 1760  # the row's 1,600 (spec) + the system message and the chat marks (about 100), with a little room

try:  # the queue puts gpuq_job on the path; outside the queue nothing asks a job to stop
    from gpuq_job import STOPPED, progress, should_stop
except ImportError:
    STOPPED = 75

    def should_stop() -> bool:
        flag = os.environ.get("GPUQ_STOP_FILE")
        return bool(flag and os.path.exists(flag))

    def progress(text: str) -> None:
        print(f"[progress] {text}", flush=True)


def resolve(size: str) -> str:
    name, commit, _ = MODELS[size]
    hub = Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub"
    path = hub / f"models--{name.replace('/', '--')}" / "snapshots" / commit
    if not path.is_dir():
        raise SystemExit(f"{name} at {commit[:8]} is not in {hub}, and nothing is downloaded")
    return str(path)


def load(size: str, device: str):
    """(model, tokenizer). The 4B is loaded in 4-bit on the GPU (plan, section 9); the others in bfloat16."""
    from implied.distill.trainer import load_model

    if device == "cuda":  # past this share PyTorch gives back its own unused blocks; without it, Windows moves memory to RAM
        import torch

        torch.cuda.set_per_process_memory_fraction(MEMORY_SHARE, 0)
    lm, tok = load_model(resolve(size), device, quant4=MODELS[size][2] and device == "cuda")
    if not (MODELS[size][2] and device == "cuda"):
        lm = lm.to(device)
    return lm, tok


def encode(tok, user: str, message: str, limit: int = MAX_PROMPT_TOKENS) -> list:
    from .messages import render

    ids = tok(render(tok, user, message), add_special_tokens=False)["input_ids"]
    if len(ids) > limit:
        raise ValueError(f"a prompt has {len(ids)} tokens, the limit is {limit}; nothing is cut silently")
    return ids


def autocast(device: str):
    import torch

    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)


def seed_all(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def write_json(path, obj) -> None:
    """Written in one move, so that a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def append_jsonl(path, rows: Sequence[dict]) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path) -> list:
    """Every complete line; a last line cut off by a crash is dropped."""
    p, out = Path(path), []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            break
    return out


def gpu_stats() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {}
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20}


def stop_now(what: str) -> None:
    progress(f"stopped on request, {what}")
    sys.exit(STOPPED)


def code_commit() -> str:
    """The commit this code came from: the queue runs a fixed copy with a COMMIT file, everything else a worktree."""
    from implied.distill.manifest import git_commit

    here = Path(__file__).resolve()
    copy = here.parents[3] / "COMMIT"
    return copy.read_text(encoding="utf-8").strip() if copy.exists() else (git_commit(here.parent) or "unknown")


def now() -> float:
    return time.perf_counter()
