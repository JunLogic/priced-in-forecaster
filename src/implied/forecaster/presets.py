"""Hardware presets: one flag switches model size.

VRAM, not system RAM, is the binding constraint. An RTX 3080 has 10 GB (12 GB
on some boards). 48 GB of system RAM helps Ollama offload layers for inference
but does not help training. GRPO samples several completions per prompt, so its
memory need is well above plain fine-tuning.

Model choice and leakage: an open model knows whatever happened before its
training cutoff. Evaluate only on markets whose as-of dates fall *after* the
cutoff. The Qwen3 family (released April to August 2025) leaves all of 2026 as
clean test data. The newer Qwen3.5 small models (February 2026) are stronger
but know more of 2025 and early 2026, and they are image-text models, which
some training stacks handle less smoothly. Use them only with a later
evaluation window.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

__all__ = ["Preset", "PRESETS", "get_preset"]


@dataclass(frozen=True)
class Preset:
    name: str
    purpose: str
    hf_model: str  # training (and HF-based inference)
    ollama_tag: str  # local inference for best-of-N
    load_in_4bit: bool
    lora_r: int
    num_generations: int
    max_prompt_length: int
    max_completion_length: int
    per_device_batch: int
    grad_accum: int
    learning_rate: float
    bf16: bool
    notes: str
    knowledge_cutoff_hint: str
    context_k: int = 30  # candidate markets shown per prompt (about 70 tokens each)

    def as_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "tiny-cpu": Preset(
        "tiny-cpu", "plumbing smoke test only (CPU, seconds)", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", "",
        False, 8, 2, 2048, 128, 2, 1, 1e-5, False,
        "Random tiny model: outputs are garbage; verifies the training loop end to end.", "n/a", context_k=10),
    "mac": Preset(
        "mac", "MacBook: inference, demos, slow LoRA experiments (MPS, no 4-bit)", "Qwen/Qwen3-4B-Instruct-2507",
        "qwen3:4b", False, 16, 4, 3072, 384, 4, 4, 5e-6, False,
        "bitsandbytes 4-bit is CUDA-only, so Mac training is full-precision LoRA: feasible on 32 GB+ unified memory, slow.",
        "Qwen3: 2025 release; 2026 markets are post-cutoff", context_k=20),
    "rtx3080": Preset(
        "rtx3080", "RTX 3080 (10 GB): QLoRA GRPO on an 8B model", "Qwen/Qwen3-8B", "qwen3:8b",
        True, 16, 4, 3072, 384, 4, 4, 5e-6, True,
        "Tight on 10 GB: gradient checkpointing on, 4 generations, short completions. If OOM, use rtx3080-safe.",
        "Qwen3: 2025 release; 2026 markets are post-cutoff", context_k=20),
    "rtx3080-safe": Preset(
        "rtx3080-safe", "RTX 3080: comfortable QLoRA GRPO on a 4B model", "Qwen/Qwen3-4B-Instruct-2507", "qwen3:4b",
        True, 16, 6, 4096, 384, 6, 2, 5e-6, True, "Windows RTX 3080 smoke (TRAINING_v1.md): probes at k=30 spilled about 5 GiB into shared system memory; "
        "larger GRPO groups give lower-variance advantages.",
        "Qwen3: 2025 release; 2026 markets are post-cutoff", context_k=30),
    "rtx3080-1.7b": Preset(
        "rtx3080-1.7b", "RTX 3080 (10 GB): first real run, bf16 LoRA on a 1.7B model (no 4-bit)", "Qwen/Qwen3-1.7B",
        "qwen3:1.7b", False, 16, 4, 3072, 384, 4, 4, 1e-5, True,
        "No bitsandbytes needed (bf16 weights, about 3.4 GB). Use it to validate SFT -> GRPO end to end on the PC "
        "before the 8B QLoRA run. If OOM: lower max_completion_length, then num_generations and per_device_batch together.",
        "Qwen3: 2025 release; 2026 markets are post-cutoff", context_k=20),
    "rtx3080-infer": Preset(
        "rtx3080-infer", "RTX 3080: best-of-N plan writing with a 14B model (Ollama, Q4)", "Qwen/Qwen3-14B", "qwen3:14b",
        True, 0, 0, 0, 0, 0, 0, 0.0, True,
        "Inference only: Q4 14B is about 9 GB; Ollama spills the rest to system RAM (48 GB is plenty).",
        "Qwen3: 2025 release; 2026 markets are post-cutoff", context_k=30),
    "cloud-24gb": Preset(
        "cloud-24gb", "rented 24 GB+ GPU: QLoRA GRPO on 14B once the 8B shows gains", "Qwen/Qwen3-14B", "qwen3:14b",
        True, 32, 8, 3072, 512, 8, 2, 3e-6, True, "A few dollars an hour on common GPU clouds.",
        "Qwen3: 2025 release; 2026 markets are post-cutoff", context_k=30),
    "newer-9b": Preset(
        "newer-9b", "alternative: Qwen3.5-9B (Feb 2026), stronger but later cutoff", "Qwen/Qwen3.5-9B", "qwen3.5:9b",
        True, 16, 4, 2048, 384, 4, 4, 5e-6, True,
        "Image-text architecture: check TRL/PEFT support first. Evaluate only on as-of dates well after its cutoff.",
        "trained on data into ~late 2025/early 2026: use a late-2026 evaluation window", context_k=20),
}


def get_preset(name: str) -> Preset:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]
