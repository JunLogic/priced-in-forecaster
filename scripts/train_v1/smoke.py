"""Train-only RTX 3080 smoke test for the approved train-v1 task set."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from build_sft_seed import load_train_tasks
from gpu_common import classify_failure, device_memory, generated_lengths, process_gpu_memory, sha256_file

from implied.data import MarketStore
from implied.forecaster.policies import HeuristicPolicy, parse_completion
from implied.forecaster.presets import get_preset
from implied.forecaster.prompts import PROMPT_VERSION
from implied.forecaster.rl import build_rows, make_reward_fn, write_dataset
from implied.forecaster.splits import TRAIN_V1_TASKS_DIR
from implied.forecaster.tasks import build_context, save_tasks
from implied.forecaster.train import _load, train, train_sft
from implied.forecaster.world import World

SEED, GROUP, MAX_COMPLETION = 0, 8, 160
TEMPERATURE, TOP_P = 0.8, 0.9
STRATA = ("ladder", "siblings", "isolated", "hidden-event")
CHAT = {"enable_thinking": False}


def smoke_tasks(path: str) -> list:
    tasks = load_train_tasks(path, ["masked"])
    rng = random.Random(SEED)
    selected = [task for stratum in STRATA
                for task in rng.sample([t for t in tasks if t.stratum == stratum], 4)]
    rng.shuffle(selected)
    return selected


def sft_examples(world, tasks, k: int) -> list[dict]:
    """Plumbing targets on all four strata, including heuristic copies with zero gain."""
    heuristic = HeuristicPolicy()
    examples = []
    for row, task in zip(build_rows(world, tasks, k=k), tasks, strict=True):
        ctx = build_context(world, task, k=k)
        completion = json.dumps(heuristic.propose(ctx)[0].spec)
        if parse_completion(completion, ctx).spec is None:
            raise ValueError(f"Invalid heuristic completion for {task.task_id}")
        examples.append({"prompt": row["prompt"], "completion": [{"role": "assistant", "content": completion}],
                         "chat_template_kwargs": CHAT})
    return examples


def training_metrics(torch, preset):
    from transformers import TrainerCallback

    class Metrics(TrainerCallback):
        def __init__(self):
            self.steps = []
            self.logs = []

        def on_train_begin(self, args, state, control, model, **kwargs):
            embedding = model.get_input_embeddings().weight
            self.model = {"embedding_dtype": str(embedding.dtype),
                          "quantized_4bit": bool(getattr(model, "is_loaded_in_4bit", False)),
                          "parameter_devices": sorted({str(p.device) for p in model.parameters()})}
            if self.model["quantized_4bit"] != preset.load_in_4bit or self.model["parameter_devices"] != ["cuda:0"]:
                raise RuntimeError(f"Unexpected training model placement or quantization: {self.model}")
            if not preset.load_in_4bit and embedding.dtype != torch.bfloat16:
                raise RuntimeError(f"Expected bf16 base weights, found {embedding.dtype}")

        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.start = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.steps.append(time.perf_counter() - self.start)

        def on_log(self, args, state, control, logs=None, **kwargs):
            self.logs.append({"step": state.global_step, **(logs or {})})

    return Metrics()


def fit_stage(args, run: Path, world, tasks, preset, torch) -> dict:
    monitor = training_metrics(torch, preset)
    config = {"per_device_train_batch_size": 1, "gradient_checkpointing_kwargs": {"use_reentrant": False},
              "logging_steps": 1, "save_strategy": "no", "disable_tqdm": True}
    fit_dir = str(run / args.stage)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if args.stage == "sft":
        examples = sft_examples(world, tasks, preset.context_k)
        path = str(run / "sft_examples.jsonl")
        write_dataset(examples, path)
        config["gradient_accumulation_steps"] = 4
        train_sft(path, preset.name, fit_dir, max_steps=10, model=args.model_path, seed=SEED,
                  config_overrides=config, callbacks=[monitor])
    else:
        path = str(run / "train_tasks.jsonl")
        save_tasks(tasks, path)
        config.update(gradient_accumulation_steps=4 * GROUP, generation_batch_size=GROUP,
                      num_generations=GROUP, max_completion_length=MAX_COMPLETION, top_p=TOP_P, top_k=50,
                      chat_template_kwargs=CHAT, generation_kwargs={"use_cache": True})
        train(args.db, path, preset.name, fit_dir, max_steps=5, model=args.model_path, temperature=TEMPERATURE,
              seed=SEED, init_adapter=str(run / "sft"), reward_format_bonus=0.0,
              config_overrides=config, callbacks=[monitor])
    return {"steps": monitor.steps, "logs": monitor.logs, "config_overrides": config, "model": monitor.model,
            "wall_seconds": time.perf_counter() - start, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def probe(args, run: Path, world, tasks, preset, torch) -> dict:
    from peft import PeftModel
    from transformers import set_seed

    lm, tok, _ = _load(args.model_path, preset, torch)
    adapter = run / args.stage.removeprefix("probe-")
    adapter_record = {"path": str(adapter.resolve()),
                      "adapter_model_sha256": sha256_file(str(adapter / "adapter_model.safetensors"))}
    model = PeftModel.from_pretrained(lm, str(adapter))
    adapter_record["loaded_adapters"] = sorted(model.peft_config)
    if not preset.load_in_4bit:
        model = model.to("cuda")
    model.eval()
    set_seed(SEED)
    reward = make_reward_fn(world, k=preset.context_k, format_bonus=0.0)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    max_new = args.max_new_tokens
    groups, samples = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for row, task in zip(build_rows(world, tasks, k=preset.context_k), tasks, strict=True):
            prompt = tok.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True,
                                             return_tensors="pt", return_dict=True, **CHAT).to(model.device)
            tokens = prompt["input_ids"].shape[-1]
            if tokens > preset.max_prompt_length:
                raise ValueError(f"Prompt for {task.task_id} has {tokens} tokens, above preset limit")
            sample_start = time.perf_counter()
            ids = model.generate(**prompt, max_new_tokens=max_new, pad_token_id=tok.pad_token_id,
                                 do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=50,
                                 num_return_sequences=GROUP, use_cache=True)
            texts = tok.batch_decode(ids[:, tokens:], skip_special_tokens=True)
            raw = tok.batch_decode(ids[:, tokens:], skip_special_tokens=False)
            lengths = generated_lengths(ids, tokens, eos_ids, tok.pad_token_id)
            rewards = reward(completions=texts, task=[row["task"]] * GROUP)
            ctx = build_context(world, task, k=preset.context_k)
            valid = 0
            for i, (text, raw_text, (n_tok, ended), r) in enumerate(zip(texts, raw, lengths, rewards, strict=True)):
                ok = parse_completion(text, ctx).spec is not None
                valid += ok
                category, detail = ("valid", "") if ok else classify_failure(text, ctx, ended)
                samples.append({"task_id": task.task_id, "stratum": task.stratum, "sample": i, "valid": ok,
                                "category": category, "detail": detail, "reward": r, "tokens": n_tok,
                                "ended_with_eos": ended, "think_in_raw": "<think>" in raw_text, "text": text})
            group = {"task_id": task.task_id, "stratum": task.stratum, "valid": valid, "rewards": rewards,
                     "reward_std": statistics.pstdev(rewards), "prompt_tokens": tokens,
                     "truncated": sum(not ended for _, ended in lengths),
                     "seconds": time.perf_counter() - sample_start}
            groups.append(group)
            print(json.dumps(group), flush=True)
    with (run / f"{args.stage}{args.tag}.completions.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for rec in samples:
            out.write(json.dumps(rec) + "\n")
    return {"wall_seconds": time.perf_counter() - start, "groups": groups, "max_new_tokens": max_new,
            "adapter": adapter_record,
            "valid_specs": sum(g["valid"] for g in groups), "samples": len(groups) * GROUP,
            "failure_categories": dict(Counter(s["category"] for s in samples if not s["valid"])),
            "think_in_raw": sum(s["think_in_raw"] for s in samples),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("preset", choices=("rtx3080-1.7b", "rtx3080-safe"))
    ap.add_argument("stage", choices=("sft", "grpo", "probe-sft", "probe-grpo"))
    ap.add_argument("--model-path", required=True, help="local Hugging Face snapshot directory")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tasks", default=TRAIN_V1_TASKS_DIR)
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--tag", default="", help="suffix for this run's metrics/completions files (re-probes)")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_COMPLETION, help="probe completion cap")
    args = ap.parse_args()

    import torch
    from transformers import set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("This smoke test requires CUDA and bf16 support.")
    set_seed(SEED)
    torch.cuda.init()
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    tasks = smoke_tasks(args.tasks)
    preset = get_preset(args.preset)
    store = MarketStore(args.db, readonly=True)
    with closing(store.conn), device_memory() as memory, process_gpu_memory() as process_memory:
        world = World(store)
        execute = probe if args.stage.startswith("probe-") else fit_stage
        result = execute(args, run, world, tasks, preset, torch)
    result.update(memory, process_gpu_memory=process_memory, preset=preset.as_dict(), model_revision=Path(args.model_path).name, seed=SEED,
                  prompt_version=PROMPT_VERSION, tasks_by_stratum=dict(Counter(t.stratum for t in tasks)),
                  task_ids=[t.task_id for t in tasks], group_size=GROUP, max_completion_length=MAX_COMPLETION,
                  generation={"temperature": TEMPERATURE, "top_p": TOP_P, "top_k": 50, **CHAT})
    with (run / f"{args.stage}{args.tag}.metrics.json").open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)


if __name__ == "__main__":
    main()
