"""Train-v1 G1/G2 runner on the RTX 3080: full SFT, gate scoring, the GRPO prompt filter and monitored GRPO.

    python scripts/train_v1/g1g2.py sft     --sft <sft_final.jsonl> --out runs/g1g2/sft ...
    python scripts/train_v1/g1g2.py score   --split val --adapter runs/g1g2/sft --out runs/g1g2/score_val_sft
    python scripts/train_v1/g1g2.py score   --split dev --allow-dev --gate G1 --adapter runs/g1g2/sft \
        --expect-adapter-sha256 <hash> --reason "G1 dev look" --out runs/g1g2/score_dev_sft
    python scripts/train_v1/g1g2.py filter  --adapter runs/g1g2/sft --out runs/g1g2/filter
    python scripts/train_v1/g1g2.py supervise --adapter runs/g1g2/sft --tasks runs/g1g2/filter/kept_tasks.jsonl \
        --out runs/g1g2/grpo

Every subcommand takes ``--model-path`` (local Qwen3-1.7B snapshot) and ``--db``; registered settings are the
module constants below and in ``docs/build/G1G2_PREREG.md``. All randomness is seeded with 0. The process caps the
CUDA caching allocator at ``MEMORY_FRACTION`` of the card, so an over-allocation fails with an OOM instead of
silently spilling into Windows shared memory. ``score`` refuses dev unless ``--allow-dev``, a committed and pushed
pre-registration, a clean tracked tree, the registered adapter hash and no earlier look for the same gate; it
appends the TEST_LOG row before loading any dev task.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_final_sft import is_copy_nearest  # noqa: E402
from build_sft_seed import load_train_tasks  # noqa: E402
from build_tasks import event_first_listing  # noqa: E402
from gpu_common import (check_db, classify_failure, device_memory, generated_lengths, gpu_memory_now,  # noqa: E402
                        process_gpu_memory, require_gpu_free, sha256_file)
from run_traces import interleaved_order  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.gates import (ADAPTER_DELTA_MIN, ADAPTER_DELTA_STEP, DEV_LOG_HEADER, STRATA,  # noqa: E402
                                      ZERO_STD, AbortRules, append_dev_invocation, check_tasks_in_split,
                                      filter_report, g1_verdict, g2_verdict, guard_split, paired_arms,
                                      refuse_reserved_dev, reward_std, summarise_gate)
from implied.forecaster.policies import HeuristicPolicy, parse_completion  # noqa: E402
from implied.forecaster.presets import get_preset  # noqa: E402
from implied.forecaster.prompts import PROMPT_VERSION, SYSTEM, USER  # noqa: E402
from implied.forecaster.reward import baseline, kl  # noqa: E402
from implied.forecaster.rl import build_rows, make_reward_fn  # noqa: E402
from implied.forecaster.splits import SPLITS_V1, TRAIN_V1_TASKS_DIR  # noqa: E402
from implied.forecaster.tasks import build_context, load_tasks, save_tasks  # noqa: E402
from implied.forecaster.world import LeakError, World  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PRESET = "rtx3080-1.7b"
SEED = 0
CHAT = {"enable_thinking": False}
MEMORY_FRACTION = 0.92
MAX_NEW_TOKENS = 384
# SFT (D-33): LoRA r 16, alpha 32, dropout 0.05, all-linear (train_sft); lr 4e-5; microbatch 1 x accumulation 8
SFT_STEPS, SFT_MICROBATCH, SFT_ACCUM = 200, 1, 8
MAX_LENGTH = 4096  # the longest final SFT row is 3,790 tokens and the longest prompt 3,452: nothing is truncated
# GRPO: group 8, 4 prompt groups per optimizer step (microbatch 1 x accumulation 32, generation batch 8)
GROUP, GROUPS_PER_STEP, GRPO_STEPS, GRPO_LR, GRPO_BETA, SAVE_EVERY = 8, 4, 200, 1e-5, 0.02, 25
TEMPERATURE, TOP_P, TOP_K = 0.8, 0.9, 50
# prompt filter: 8 samples per train prompt, keep reward SD > 1e-12, stop at >= 400 survivors
FILTER_TARGET, FILTER_MAX_PROMPTS = 400, 2400
# memory hard rule: 8 sequences of a 3.4k-token prompt OOM at the 0.92 cap, so sampled generation (filter and GRPO)
# runs in sub-batches of GEN_SUB_BATCH sequences, halved again on OOM; the sampling distribution is unchanged
GEN_SUB_BATCH = 4
SPLIT_FILES = {"train": "train_masked.jsonl", "val": "val_masked.jsonl", "dev": "dev_masked.jsonl"}
REGISTERED_TASK_SHA256 = {  # D-32 task files (docs/build/G1G2_PREREG.md section 2)
    "train": "0056d972058a1585d87f3d5e0219708bab7b82e3509ae5248fd43e8d08fd095f",
    "val": "7d82076fd680f9de6a9eda782f7d50ad2a664779f4de81d6fd75e4850f636d18",
    "dev": "04160cf8d9d6e7bbdab1a5d5a284ba573f82aee2a019c02719b65cc596157993"}
SFT_ADAPTER_SHA256 = "49f2fd2d56bb66004a5a8406ad217454bd3326f6c53368299a5095d393c46233"  # registered SFT arm
VAL_SUMMARY = "runs/g1g2/score_val_sft/summary.json"  # the registered val probe of the SFT arm
G1_MIN_VAL_VALID = 0.95  # precondition for spending the G1 dev look
SAMPLING = {"do_sample": True, "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K}


# ------------------------------------------------------------------ shared setup
def setup_torch():
    import torch
    from transformers import set_seed

    if torch.cuda.is_available():
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("bf16 is required")
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, 0)
    set_seed(SEED)
    return torch


def peaks(torch) -> dict:
    if not torch.cuda.is_available():
        return {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def reset_peaks(torch) -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def memory_now(torch) -> dict:
    out = gpu_memory_now()
    if torch.cuda.is_available():
        out.update(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                   max_allocated_bytes=torch.cuda.max_memory_allocated(),
                   max_reserved_bytes=torch.cuda.max_memory_reserved())
    return out


def load_policy(model_path: str, adapter: str, torch):
    from peft import PeftModel

    from implied.forecaster.train import _load

    preset = get_preset(PRESET)
    lm, tok, _ = _load(model_path, preset, torch)
    model = PeftModel.from_pretrained(lm, adapter)
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    return model, tok


def prompt_ids(tok, ctx) -> list[int]:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(context=ctx.render())}]
    return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, **CHAT)["input_ids"]


def eos_set(model, tok) -> set:
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}


def generate(model, tok, batch_ids: list[list[int]], torch, max_new: int, sampling: dict | None, n: int = 1,
             generate_fn=None):
    """Left-padded batch generation; returns [(text, n_tokens, ended_with_eos)] per prompt x n."""
    width = max(len(x) for x in batch_ids)
    pad = tok.pad_token_id
    ids = torch.tensor([[pad] * (width - len(x)) + x for x in batch_ids], device=model.device)
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch_ids], device=model.device)
    kw = dict(sampling) if sampling else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    out = (generate_fn or model.generate)(input_ids=ids, attention_mask=mask, max_new_tokens=max_new,
                                          pad_token_id=pad, num_return_sequences=n, use_cache=True, **kw)
    texts = tok.batch_decode(out[:, width:], skip_special_tokens=True)
    lengths = generated_lengths(out, width, eos_set(model, tok), pad)
    return [(t, nt, e) for t, (nt, e) in zip(texts, lengths, strict=True)]


def chunked_generate(generate_fn, sub_batch: int, torch, log=print):
    """Wrap ``model.generate`` so a batch of B rows (TRL: one prompt x 8) runs in row chunks of ``sub_batch``.

    Chunks share the same left-padded prompt; outputs are right-padded with the pad id to a common length. Padding
    only ever follows a chunk whose sequences all ended (a chunk shorter than the longest stopped because every row
    hit EOS), so TRL's first-EOS completion mask is unchanged. On CUDA OOM the sub-batch halves and the chunk reruns.
    """
    state = {"sub_batch": sub_batch, "ooms": 0}

    def generate(*args, **kwargs):
        ids = kwargs.get("input_ids")
        if ids is None or ids.shape[0] <= state["sub_batch"]:
            return generate_fn(*args, **kwargs)
        pad = kwargs.get("pad_token_id")
        if pad is None:
            gc = kwargs.get("generation_config")
            pad = getattr(gc, "pad_token_id", None)
            if pad is None:
                pad = getattr(gc, "eos_token_id", 0)
                pad = pad[0] if isinstance(pad, list) else pad
        outs, i, n = [], 0, ids.shape[0]
        while i < n:
            b = state["sub_batch"]
            part = {k: (v[i:i + b] if hasattr(v, "shape") and v.shape[:1] == ids.shape[:1] else v)
                    for k, v in kwargs.items()}
            try:
                outs.append(generate_fn(*args, **part))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if b == 1:
                    raise
                state["sub_batch"], state["ooms"] = max(1, b // 2), state["ooms"] + 1
                log(f"OOM: generation sub-batch reduced to {state['sub_batch']}", flush=True)
                continue
            i += b
        width = max(o.shape[1] for o in outs)
        outs = [torch.nn.functional.pad(o, (0, width - o.shape[1]), value=pad) for o in outs]
        return torch.cat(outs, 0)

    generate.state = state
    return generate


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def write_json(path, obj) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)


# ------------------------------------------------------------------ SFT
def cmd_sft(args) -> None:
    from transformers import TrainerCallback

    from implied.forecaster.train import train_sft

    torch = setup_torch()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    steps_log = open(out / "sft_steps.jsonl", "x", encoding="utf-8", newline="\n")

    class Memory(TrainerCallback):
        def on_train_begin(self, a, state, control, model=None, **kw):
            trainable = [p for p in model.parameters() if p.requires_grad]
            self.info = {"trainable_params": sum(p.numel() for p in trainable),
                         "trainable_dtypes": sorted({str(p.dtype) for p in trainable})}

        def on_log(self, a, state, control, logs=None, **kw):
            steps_log.write(json.dumps({"step": state.global_step, "time": time.time(), **(logs or {}),
                                        **memory_now(torch)}) + "\n")
            steps_log.flush()

    mem_cb = Memory()
    config = {"per_device_train_batch_size": SFT_MICROBATCH, "gradient_accumulation_steps": SFT_ACCUM,
              "gradient_checkpointing_kwargs": {"use_reentrant": False}, "logging_steps": 5, "save_strategy": "no",
              "max_length": MAX_LENGTH,
              "disable_tqdm": True}
    t0 = time.perf_counter()
    reset_peaks(torch)
    with device_memory() as board, process_gpu_memory() as proc:
        train_sft(args.sft, PRESET, str(out), max_steps=args.max_steps or SFT_STEPS, model=args.model_path, seed=SEED,
                  config_overrides=config, callbacks=[mem_cb])
    steps_log.close()
    write_json(out / "sft.metrics.json", {
        "sft_file": args.sft, "sft_sha256": sha256_file(args.sft), "steps": args.max_steps or SFT_STEPS, "config_overrides": config,
        "preset": get_preset(PRESET).as_dict(), "model_path": args.model_path, "seed": SEED, **mem_cb.info,
        "adapter_sha256": sha256_file(str(out / "adapter_model.safetensors")), "wall_seconds": time.perf_counter() - t0,
        **peaks(torch), "board": board, "process_gpu_memory": proc, "memory_fraction": MEMORY_FRACTION, "prompt_version": PROMPT_VERSION})


# ------------------------------------------------------------------ gate scoring
def check_dev_preconditions(args) -> str:
    """Return the commit; raise unless a dev look is allowed under the pre-registration."""
    if not args.allow_dev:
        raise SystemExit("dev needs --allow-dev")
    if args.gate not in ("G1", "G2"):
        raise SystemExit("dev needs --gate G1 or G2")
    guard_split("dev", allow_dev=True)
    prereg = "docs/build/G1G2_PREREG.md"
    if prereg not in git("ls-files", prereg).splitlines():
        raise SystemExit(f"{prereg} is not committed")
    if "Status: FINAL" not in (REPO / prereg).read_text(encoding="utf-8"):
        raise SystemExit(f"{prereg} is not marked FINAL")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("tracked files have uncommitted changes")
    git("fetch", "-q", "origin", "train-v1")
    head = git("rev-parse", "HEAD")
    if head != git("rev-parse", "origin/train-v1"):
        raise SystemExit("HEAD is not pushed to origin/train-v1")
    log = (REPO / "eval/TEST_LOG.md").read_text(encoding="utf-8")
    if DEV_LOG_HEADER in log and any(f"| {args.gate} |" in line for line in log.split(DEV_LOG_HEADER, 1)[1].splitlines()):
        raise SystemExit(f"{args.gate} already had its dev look")
    if not args.expect_adapter_sha256:
        raise SystemExit("dev needs --expect-adapter-sha256 (the registered adapter hash)")
    if args.gate == "G1":
        if args.expect_adapter_sha256.lower() != SFT_ADAPTER_SHA256:
            raise SystemExit("G1 scores only the registered SFT adapter")
        val = json.load(open(REPO / VAL_SUMMARY, encoding="utf-8"))
        if val["adapter_sha256"] != SFT_ADAPTER_SHA256 or val["split"] != "val" or val["n"] != 800:
            raise SystemExit(f"{VAL_SUMMARY} is not the registered val probe of the SFT adapter")
        if val["summary"]["overall"]["valid_rate"] < G1_MIN_VAL_VALID:
            raise SystemExit("val valid-spec is below 95%: the G1 dev look is not spent (deferred)")
    else:
        run = Path(args.adapter).resolve().parent
        done = run / "grpo_done.json"
        if (run / "ABORT.json").exists() or not done.exists():
            raise SystemExit("G2 needs a completed, non-aborted GRPO run (grpo_done.json, no ABORT.json)")
        d = json.load(open(done, encoding="utf-8"))
        if d.get("aborted") or d.get("adapter_sha256") != args.expect_adapter_sha256.lower():
            raise SystemExit("G2 scores only the final adapter recorded in grpo_done.json")
        if not args.pair_with:
            raise SystemExit("G2 needs --pair-with <G1 SFT dev records.jsonl>")
    return head


def cmd_score(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    adapter_sha = sha256_file(str(Path(args.adapter) / "adapter_model.safetensors"))
    if args.expect_adapter_sha256 and adapter_sha != args.expect_adapter_sha256.lower():
        raise SystemExit(f"adapter SHA-256 {adapter_sha} != registered {args.expect_adapter_sha256}")
    task_path = os.path.join(args.tasks, SPLIT_FILES[args.split])
    if not args.limit and sha256_file(task_path) != REGISTERED_TASK_SHA256[args.split]:
        raise SystemExit(f"{task_path} does not match the registered SHA-256")
    if args.split == "dev":
        commit = check_dev_preconditions(args)
        row = append_dev_invocation(str(REPO / "eval/TEST_LOG.md"), commit=commit[:7], model="Qwen3-1.7B",
                                    adapter=f"{Path(args.adapter).name} {adapter_sha[:12]}",
                                    prompt_version=PROMPT_VERSION, gate=args.gate, reason=args.reason,
                                    tasks_sha256=sha256_file(task_path), n_tasks=800)
        print("TEST_LOG:", row, flush=True)
    else:
        guard_split(args.split)
    torch = setup_torch()
    w = World(MarketStore(args.db, readonly=True))
    tasks = load_tasks(task_path)
    check_tasks_in_split(tasks, args.split)
    if args.split != "dev":
        refuse_reserved_dev(tasks)
    if args.limit:
        if args.split == "dev":
            raise SystemExit("--limit is for val smoke tests only")
        tasks = tasks[: args.limit]
    first = event_first_listing(w)
    start = next(s for s in SPLITS_V1 if s.name == args.split).start_ts
    ex, heuristic = Executor(w), HeuristicPolicy()
    k = get_preset(PRESET).context_k
    model, tok = load_policy(args.model_path, args.adapter, torch)
    items = []
    for t in tasks:
        ctx = build_context(w, t, k=k)
        p_near = baseline(w, t, ctx)[1]
        hspec = heuristic.propose(ctx, 1)[0].spec
        try:
            p_heur = ex.predict(hspec, t)
        except LeakError:
            raise
        except Exception:  # noqa: BLE001 - as val_baselines.py: a failing heuristic spec falls back to nearest
            p_heur = p_near
        items.append({"task": t, "ctx": ctx, "ids": prompt_ids(tok, ctx), "p_near": p_near, "p_heur": p_heur,
                      "hspec": hspec})
    order = sorted(range(len(items)), key=lambda i: -len(items[i]["ids"]))  # longest first: OOM shows early
    results: dict = {}
    batch = args.batch
    t0 = time.perf_counter()
    reset_peaks(torch)
    with device_memory() as board, process_gpu_memory() as proc, torch.inference_mode():
        i = 0
        while i < len(order):
            idx = order[i:i + batch]
            try:
                gens = generate(model, tok, [items[j]["ids"] for j in idx], torch, MAX_NEW_TOKENS, None)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                print(f"OOM: generation sub-batch reduced to {batch}", flush=True)
                continue
            for j, g in zip(idx, gens, strict=True):
                results[j] = g
            i += len(idx)
            if i % (8 * batch) < batch:
                print(f"{i}/{len(order)} scored, {time.perf_counter() - t0:.0f} s, {memory_now(torch)}", flush=True)
    records = []
    for j, it in enumerate(items):
        t, ctx = it["task"], it["ctx"]
        text, n_tok, ended = results[j]
        prop = parse_completion(text, ctx)
        valid, category, detail, p_model, family = False, "", "", it["p_near"], None
        if prop.spec is None:
            category, detail = classify_failure(text, ctx, ended)
        else:
            family = prop.spec["family"]
            try:
                p_model = ex.predict(prop.spec, t)
                valid, category = True, "valid"
            except LeakError:
                raise
            except Exception as e:  # noqa: BLE001 - registered: execution failures score at nearest, count invalid
                category, detail = "execution error", str(e)[:160]
        event = t.meta.get("event") or t.target_id
        records.append({
            "task_id": t.task_id, "event": event, "stratum": t.stratum,
            "cohort": "new" if first.get(event, 0) >= start else "continuing", "valid": valid, "category": category,
            "detail": detail, "family": family if valid else None,
            "copy_nearest": bool(valid and is_copy_nearest(prop.spec, ctx)),
            "heuristic_family": it["hspec"]["family"], "heuristic_copy_nearest": is_copy_nearest(it["hspec"], ctx),
            "same_as_heuristic": bool(valid and prop.spec == it["hspec"]),
            "p_model": p_model, "p_heuristic": it["p_heur"], "p_nearest": it["p_near"],
            "kl_model": kl(t.truth, p_model), "kl_heuristic": kl(t.truth, it["p_heur"]), "kl_nearest": kl(t.truth, it["p_near"]),
            "tokens": n_tok, "ended_with_eos": ended, "prompt_tokens": len(it["ids"]), "text": text})
    with open(out / "records.jsonl", "x", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary = summarise_gate(records)
    for key, grp in [("overall", records), *[(f"stratum:{s}", [r for r in records if r["stratum"] == s]) for s in STRATA],
                     *[(f"cohort:{c}", [r for r in records if r["cohort"] == c]) for c in ("new", "continuing")]]:
        if key in summary and grp:
            n = len(grp)
            summary[key]["failure_categories"] = dict(Counter(r["category"] for r in grp if not r["valid"]))
            summary[key]["share_prior"] = sum(r["family"] == "prior" for r in grp) / n
            summary[key]["share_copy_nearest"] = sum(r["copy_nearest"] for r in grp) / n
            summary[key]["share_copy_any"] = sum(r["family"] == "copy" for r in grp) / n
            summary[key]["share_same_spec_as_heuristic"] = sum(r["same_as_heuristic"] for r in grp) / n
            summary[key]["heuristic_share_copy_nearest"] = sum(r["heuristic_copy_nearest"] for r in grp) / n
    result = {"split": args.split, "gate": args.gate or None, "adapter": str(Path(args.adapter).resolve()),
              "adapter_sha256": adapter_sha, "tasks_sha256": sha256_file(task_path), "n": len(records),
              "decoding": {"greedy": True, "max_new_tokens": MAX_NEW_TOKENS, **CHAT, "k": k,
                           "final_sub_batch": batch, "order": "prompt length, longest first"},
              "prompt_version": PROMPT_VERSION, "seed": SEED, "summary": summary,
              "truncated": sum(not r["ended_with_eos"] for r in records),
              "wall_seconds": time.perf_counter() - t0, "board": board, "process_gpu_memory": proc,
              **peaks(torch), "records_sha256": sha256_file(str(out / "records.jsonl"))}
    if args.gate == "G1" or args.split == "val":
        result["g1_rule"] = g1_verdict(summary)  # on val this is informational only (val is not a gate)
    if args.pair_with:
        sft = [json.loads(x) for x in open(args.pair_with, encoding="utf-8")]
        paired = paired_arms(sft, records)  # kl_sft - kl_grpo: positive = GRPO better
        result["pair_with"] = {"path": args.pair_with, "sha256": sha256_file(args.pair_with)}
        result["grpo_minus_sft"] = paired
        result["g2_rule"] = g2_verdict(paired)
    write_json(out / "summary.json", result)
    o = summary["overall"]
    print(json.dumps({"valid_rate": o["valid_rate"], "vs_heuristic": o["vs_heuristic"], "vs_nearest": o["vs_nearest"],
                      "failures": o["failure_categories"], "g1_rule": result.get("g1_rule")}, indent=1))


# ------------------------------------------------------------------ GRPO prompt filter
def check_sft_adapter(args) -> None:
    """The filter and GRPO start from the registered, frozen SFT adapter (tiny-cpu smoke tests excepted)."""
    if PRESET == "tiny-cpu":
        return
    got = sha256_file(str(Path(args.adapter) / "adapter_model.safetensors"))
    if got != SFT_ADAPTER_SHA256:
        raise SystemExit(f"{args.adapter}: SHA-256 {got} is not the registered SFT adapter {SFT_ADAPTER_SHA256}")


def cmd_filter(args) -> None:
    from transformers import set_seed

    check_sft_adapter(args)
    if sha256_file(os.path.join(args.tasks, SPLIT_FILES["train"])) != REGISTERED_TASK_SHA256["train"]:
        raise SystemExit("the train task file does not match the registered SHA-256")
    torch = setup_torch()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w = World(MarketStore(args.db, readonly=True))
    tasks = interleaved_order(load_train_tasks(args.tasks, ["masked"]), SEED)
    refuse_reserved_dev(tasks)
    k = get_preset(PRESET).context_k
    reward = make_reward_fn(w, k=k, format_bonus=0.0)
    model, tok = load_policy(args.model_path, args.adapter, torch)
    gen_fn = chunked_generate(model.generate, GEN_SUB_BATCH, torch)
    path = out / "filter_groups.jsonl"
    done = {}
    if path.exists():  # resume: groups already sampled are kept, and their seeds make the rest identical
        for line in open(path, encoding="utf-8"):
            g = json.loads(line)
            done[g["task_id"]] = g
    t0 = time.perf_counter()
    groups = []
    with open(path, "a", encoding="utf-8", newline="\n") as f, process_gpu_memory() as proc, torch.inference_mode():
        for i, t in enumerate(tasks[: args.max_prompts]):
            if i % 4 == 0 and sum(reward_std(g["rewards"]) > ZERO_STD for g in groups) >= args.target:
                break  # stop at a stratum-block boundary once the target is reached
            if t.task_id in done:
                groups.append(done[t.task_id])
                continue
            ctx = build_context(w, t, k=k)
            set_seed(SEED + i)
            ts = time.perf_counter()
            gens = generate(model, tok, [prompt_ids(tok, ctx)] * GROUP, torch, MAX_NEW_TOKENS, SAMPLING, n=1,
                            generate_fn=gen_fn)
            texts = [g[0] for g in gens]
            rewards = reward(completions=texts, task=[t.to_json()] * GROUP)
            valid = sum(parse_completion(x, ctx).spec is not None for x in texts)
            g = {"index": i, "task_id": t.task_id, "stratum": t.stratum, "rewards": rewards, "valid": valid,
                 "sub_batch": gen_fn.state["sub_batch"],
                 "reward_std": statistics.pstdev(rewards), "truncated": sum(not e for _, _, e in gens),
                 "tokens": [n for _, n, _ in gens], "seconds": time.perf_counter() - ts}
            f.write(json.dumps(g) + "\n")
            f.flush()
            groups.append(g)
            if len(groups) % 20 == 0:
                kept = sum(reward_std(x["rewards"]) > ZERO_STD for x in groups)
                print(f"{len(groups)} prompts, {kept} kept, {time.perf_counter() - t0:.0f} s, {memory_now(torch)}",
                      flush=True)
    kept_ids = [g["task_id"] for g in groups if reward_std(g["rewards"]) > ZERO_STD]
    by_id = {t.task_id: t for t in tasks}
    save_tasks([by_id[x] for x in kept_ids], str(out / "kept_tasks.jsonl"))
    report = {"prompts": len(groups), "kept": len(kept_ids), "target": args.target, "max_prompts": args.max_prompts, "threshold": ZERO_STD,
              "adapter_sha256": sha256_file(str(Path(args.adapter) / "adapter_model.safetensors")),
              "by_stratum": filter_report(groups, ZERO_STD), "sampling": {**SAMPLING, "n": GROUP, "max_new_tokens": MAX_NEW_TOKENS, **CHAT,
                           "sub_batch_start": GEN_SUB_BATCH, "sub_batch_end": gen_fn.state["sub_batch"],
                           "ooms": gen_fn.state["ooms"]},
              "kept_tasks_sha256": sha256_file(str(out / "kept_tasks.jsonl")), "groups_sha256": sha256_file(str(path)),
              "wall_seconds_this_run": time.perf_counter() - t0, "process_gpu_memory": proc, **peaks(torch)}
    write_json(out / "filter_report.json", report)
    print(json.dumps({k_: report[k_] for k_ in ("prompts", "kept")} | {
        s: (v["prompts"], v["kept"]) for s, v in report["by_stratum"].items()}, indent=1))


# ------------------------------------------------------------------ GRPO
def latest_checkpoint(out: Path):
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return cks[-1] if cks else None


def adapter_params(model) -> dict:
    return {n: p for n, p in model.named_parameters() if "lora_" in n and ".default." in n}


def cmd_grpo(args) -> None:
    import safetensors.torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from implied.forecaster.train import _filter_kwargs, _load

    check_sft_adapter(args)
    torch = setup_torch()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ABORT.json").exists():
        raise SystemExit(f"{out / 'ABORT.json'} exists: the run aborted; not resuming")
    preset = get_preset(PRESET)
    w = World(MarketStore(args.db, readonly=True))
    tasks = load_tasks(args.tasks)
    check_tasks_in_split(tasks, "train")
    refuse_reserved_dev(tasks)
    ds = Dataset.from_list(build_rows(w, tasks, k=preset.context_k))
    lm, tok, _ = _load(args.model_path, preset, torch)
    lm = PeftModel.from_pretrained(lm, args.adapter, is_trainable=True)
    lm.generate = chunked_generate(lm.generate, GEN_SUB_BATCH, torch)  # TRL calls the unwrapped PeftModel's generate
    sft_ref = {n.replace(".weight", ".default.weight"): v
               for n, v in safetensors.torch.load_file(str(Path(args.adapter) / "adapter_model.safetensors")).items()}
    resume = latest_checkpoint(out)
    steps_path = out / "grpo_steps.jsonl"

    class Monitor(TrainerCallback):
        def __init__(self):
            self.buf = []
            self.rules = AbortRules()
            self.delta_checked = False

        def on_score(self, task, valid, r, family):
            self.buf.append((task.task_id, task.stratum, valid, r, family))

        def on_train_begin(self, a, state, control, model=None, **kw):
            self.params = adapter_params(model)
            missing = set(self.params) - set(sft_ref)
            if missing:
                raise RuntimeError(f"adapter parameters without an SFT reference: {sorted(missing)[:3]}")
            self.ref = {n: sft_ref[n].to(p.device, torch.float32) for n, p in self.params.items()}
            self.ref_norm = float(torch.sqrt(sum((v ** 2).sum() for v in self.ref.values())))
            self.info = {"trainable_dtypes": sorted({str(p.dtype) for p in model.parameters() if p.requires_grad}),
                         "adapter_tensors": len(self.params), "adapters": sorted(getattr(model, "peft_config", {}))}
            if resume is not None and (resume / "monitor_state.json").exists():
                st = json.load(open(resume / "monitor_state.json", encoding="utf-8"))
                self.rules.load_state(st["rules"])
                self.delta_checked = st["delta_checked"]
            print("monitor:", json.dumps(self.info), flush=True)

        def delta(self) -> float:
            with torch.no_grad():
                d = sum(((p.detach().float() - self.ref[n]) ** 2).sum() for n, p in self.params.items())
            return float(torch.sqrt(d)) / self.ref_norm

        def on_log(self, a, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" not in logs:
                return
            step = state.global_step
            buf, self.buf = self.buf, []
            groups = [buf[i:i + GROUP] for i in range(0, len(buf), GROUP)]
            if any(len({x[0] for x in g}) != 1 or len(g) != GROUP for g in groups):
                raise RuntimeError(f"step {step}: reward calls are not whole groups of {GROUP}")
            rewards = [x[3] for x in buf]
            zero = [statistics.pstdev([x[3] for x in g]) <= ZERO_STD for g in groups]
            by_stratum = defaultdict(list)
            for g, z in zip(groups, zero):
                by_stratum[g[0][1]].append(z)
            valid = sum(x[2] for x in buf)
            delta = self.delta()
            rec = {"step": step, "time": time.time(), "groups": len(groups), "completions": len(buf),
                   "reward_mean": statistics.fmean(rewards) if rewards else None,
                   "reward_sd": statistics.pstdev(rewards) if len(rewards) > 1 else None,
                   "zero_std_share": sum(zero) / len(zero) if zero else None,
                   "zero_std_by_stratum": {s: sum(v) / len(v) for s, v in by_stratum.items()},
                   "valid_rate": valid / len(buf) if buf else None,
                   "families": dict(Counter(x[4] or "invalid" for x in buf)),
                   "adapter_rel_l2_from_sft": delta, "gen_sub_batch": lm.generate.state["sub_batch"],
                   "gen_ooms": lm.generate.state["ooms"], "trl": logs, **memory_now(torch)}
            with open(steps_path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec) + "\n")
            reason = self.rules.update(step, rec["zero_std_share"] or 0.0, valid, len(buf))
            if reason is None and not self.delta_checked and step >= ADAPTER_DELTA_STEP:
                self.delta_checked = True
                if delta < ADAPTER_DELTA_MIN:
                    reason = f"step {step}: adapter relative L2 change from SFT {delta:.2e} < {ADAPTER_DELTA_MIN}"
            if reason:
                write_json(out / "ABORT.json", {"step": step, "reason": reason, "time": time.time()})
                print("ABORT:", reason, flush=True)
                control.should_training_stop = True
                control.should_save = True

        def on_save(self, a, state, control, **kw):
            ck = Path(a.output_dir) / f"checkpoint-{state.global_step}"
            if ck.is_dir():
                write_json(ck / "monitor_state.json", {"rules": self.rules.state(), "delta_checked": self.delta_checked,
                                                       "step": state.global_step})

    monitor = Monitor()
    reward = make_reward_fn(w, k=preset.context_k, format_bonus=0.0, on_score=monitor.on_score)
    config = dict(output_dir=str(out), max_steps=GRPO_STEPS, learning_rate=GRPO_LR, per_device_train_batch_size=1,
                  gradient_accumulation_steps=GROUPS_PER_STEP * GROUP, generation_batch_size=GROUP,
                  num_generations=GROUP, max_completion_length=MAX_NEW_TOKENS, max_prompt_length=MAX_LENGTH,
                  temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, beta=GRPO_BETA, logging_steps=1,
                  save_strategy="steps", save_steps=SAVE_EVERY, save_total_limit=None, seed=SEED, bf16=torch.cuda.is_available(),
                  gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, report_to=[],
                  remove_unused_columns=False, disable_tqdm=True, chat_template_kwargs=CHAT,
                  generation_kwargs={"use_cache": True}, use_cpu=not torch.cuda.is_available())
    if args.max_steps:
        config["max_steps"] = args.max_steps
    if args.save_every:
        config["save_steps"] = args.save_every
    kept = _filter_kwargs(GRPOConfig, config)
    cfg = GRPOConfig(**kept)
    if resume is None:
        write_json(out / "grpo_config.json", {"config": kept, "dropped_keys": sorted(set(config) - set(kept)),
                                              "sft_adapter": str(Path(args.adapter).resolve()),
                                              "sft_adapter_sha256": sha256_file(str(Path(args.adapter) / "adapter_model.safetensors")),
                                              "tasks": args.tasks, "tasks_sha256": sha256_file(args.tasks),
                                              "n_tasks": len(tasks), "prompt_version": PROMPT_VERSION,
                                              "memory_fraction": MEMORY_FRACTION, "reward_format_bonus": 0.0,
                                              "gen_sub_batch": GEN_SUB_BATCH})
    trainer = GRPOTrainer(model=lm, reward_funcs=[reward], args=cfg, train_dataset=ds, processing_class=tok,
                          callbacks=[monitor])
    print(f"resume from: {resume}", flush=True)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    final = out / "final"
    trainer.save_model(str(final))
    write_json(out / "grpo_done.json", {"step": trainer.state.global_step, "aborted": (out / "ABORT.json").exists(),
                                        "adapter_sha256": sha256_file(str(final / "adapter_model.safetensors"))})


def cmd_supervise(args) -> None:
    """Run ``grpo`` as a child with UTF-8 logs; resume from the latest checkpoint after a crash (max 5 restarts)."""
    from run_logged import run

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-B", os.path.abspath(__file__), "grpo", "--db", args.db, "--model-path", args.model_path,
           "--adapter", args.adapter, "--tasks", args.tasks, "--out", args.out, "--preset", args.preset]
    if args.max_steps:
        cmd += ["--max-steps", str(args.max_steps)]
    if args.save_every:
        cmd += ["--save-every", str(args.save_every)]
    for attempt in range(1, 7):
        before = latest_checkpoint(out)
        code = run(cmd, str(out / f"grpo.attempt{attempt}.log"), db=args.db)
        print(f"attempt {attempt}: exit {code}", flush=True)
        if code == 0 or (out / "ABORT.json").exists() or (out / "grpo_done.json").exists():
            break
        if attempt > 1 and latest_checkpoint(out) == before:
            print("no new checkpoint since the last attempt; stopping", flush=True)
            break
    write_json(out / "supervisor.json", {"attempts": attempt, "last_exit": code, "time": time.time()})


def main() -> None:
    global PRESET
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sft", "score", "filter", "grpo", "supervise"):
        p = sub.add_parser(name)
        p.add_argument("--db", default="pm.db")
        p.add_argument("--model-path", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--tasks", default=TRAIN_V1_TASKS_DIR)
        p.add_argument("--preset", default=PRESET, help=argparse.SUPPRESS)  # tiny-cpu for offline smoke tests only
        if name == "sft":
            p.add_argument("--sft", required=True)
        else:
            p.add_argument("--adapter", required=True)
        if name == "score":
            p.add_argument("--split", required=True, choices=("val", "dev"))
            p.add_argument("--batch", type=int, default=4, help="generation sub-batch (halved on OOM)")
            p.add_argument("--pair-with", default="", help="G2: the G1 SFT dev records.jsonl")
            p.add_argument("--allow-dev", action="store_true")
            p.add_argument("--gate", default="")
            p.add_argument("--reason", default="")
            p.add_argument("--expect-adapter-sha256", default="")
            p.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)  # val smoke tests only
        if name == "filter":
            p.add_argument("--target", type=int, default=FILTER_TARGET, help=argparse.SUPPRESS)  # smoke tests only
            p.add_argument("--max-prompts", type=int, default=FILTER_MAX_PROMPTS, help=argparse.SUPPRESS)
        if name in ("sft", "grpo", "supervise"):
            p.add_argument("--max-steps", type=int, default=0, help="override for smoke tests only")
        if name in ("grpo", "supervise"):
            p.add_argument("--save-every", type=int, default=0, help="override for smoke tests only")
    args = ap.parse_args()
    PRESET = args.preset
    if args.cmd != "supervise":
        check_db(args.db)
        require_gpu_free()
    {"sft": cmd_sft, "score": cmd_score, "filter": cmd_filter, "grpo": cmd_grpo, "supervise": cmd_supervise}[args.cmd](args)
    if args.cmd != "supervise":
        check_db(args.db)


if __name__ == "__main__":
    main()
