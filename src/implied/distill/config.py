"""Training configuration and the fold row selection (torch-free). Moved out of :mod:`implied.distill.trainer`
(Prompt 52, Manko's PR 2 point 5) so that the freeze, the D-74 rule and the TUNE truth code and their tests run
without torch. ``trainer`` re-exports both names; the code is unchanged."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from . import data as D

__all__ = ["TrainConfig", "select_rows"]


@dataclass
class TrainConfig:
    model_path: str
    data: str
    out: str
    target_mode: str = "soft"  # "soft" | "text"
    target_source: str = "realised_t7"  # only rows with this source are used
    seed: int = 0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lr: float = 1e-4
    head_lr: float = 1e-3
    weight_decay: float = 0.0
    warmup_steps: int = 10
    epochs: float = 2.0
    max_steps: int = 0  # 0: epochs x rows / (micro_batch x grad_accum)
    micro_batch: int = 1
    grad_accum: int = 16
    max_prompt_tokens: int = 4096
    skip_overlong: bool = False  # TRAIN only; counted in the manifest. Prediction never skips or truncates.
    grad_checkpointing: bool = True
    save_every: int = 50
    keep_checkpoints: int = 2
    anchor_b: bool = True
    fold: int = -1  # hold out this event fold (out-of-fold predictions for the shrink fit)
    folds: int = 0
    fold_seed: int = 0
    memory_fraction: float = 0.92
    device: str = "auto"  # "auto" | "cpu"
    quant4: bool = False  # NF4 QLoRA base (the 4B on a 10 GiB card); CUDA only; NOT yet run on the GPU
    limit_rows: int = 0  # smoke tests only

    def __post_init__(self):
        if self.target_mode not in ("soft", "text"):
            raise ValueError(f"target_mode must be soft or text, not {self.target_mode!r}")
        if self.quant4 and self.device == "cpu":
            raise ValueError("quant4 needs CUDA")
        if self.fold >= 0 and not self.folds >= 2:
            raise ValueError("a held-out fold needs folds >= 2")


def select_rows(cfg: TrainConfig, rows: Sequence[dict]):
    """(training rows, held-out rows). Held out = whole events of fold ``cfg.fold``."""
    rows = [r for r in rows if r["split"] == "train" and r["target_source"] == cfg.target_source]
    held: list = []
    if cfg.fold >= 0:
        fold_of = D.event_folds(rows, cfg.folds, cfg.fold_seed)
        held = [r for r in rows if fold_of[r["event_id"]] == cfg.fold]
        rows = [r for r in rows if fold_of[r["event_id"]] != cfg.fold]
    rows = sorted(rows, key=lambda r: r["task_id"])
    if cfg.limit_rows:
        rows = rows[:cfg.limit_rows]
    return rows, sorted(held, key=lambda r: r["task_id"])
