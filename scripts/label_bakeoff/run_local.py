"""Local Qwen contestants through Hugging Face transformers (offline), same prompt, parser and checkpoint format.

    python scripts/label_bakeoff/run_local.py qwen4b            # all targets, resumable
    python scripts/label_bakeoff/run_local.py qwen9b --limit 2

Instruct checkpoints from the official ``Qwen`` organisation, pinned revisions, text-only weights
(``Qwen3_5ForCausalLM``), thinking off (``enable_thinking=False``), greedy decoding (temperature 0), one prompt at a
time. Quantisation: ``--quant bf16 | int8 | nf4`` (defaults: 4B bf16, 9B nf4 to fit the 10 GB card).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ["HF_HOME"] = r"E:\priced-in-pc\hf-cache"
os.environ["HF_HUB_OFFLINE"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "train_v1"))
from bake_common import RUN, SEED, write_json  # noqa: E402
from run_cli import label_all  # noqa: E402

MODELS = {"qwen4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "bf16"),
          "qwen9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "nf4")}
MAX_NEW = 1500


def load(repo: str, revision: str, quant: str):
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM

    kw = {"revision": revision, "dtype": torch.bfloat16, "device_map": {"": 0}, "output_loading_info": True}
    if quant == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    elif quant == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model, info = Qwen3_5ForCausalLM.from_pretrained(repo, **kw)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise SystemExit(f"weights not loaded cleanly: missing {sorted(info['missing_keys'])[:8]} "
                         f"mismatched {list(info['mismatched_keys'])[:4]}")
    model.eval()
    return AutoTokenizer.from_pretrained(repo, revision=revision), model, sorted(info["unexpected_keys"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(MODELS))
    ap.add_argument("--quant", choices=("bf16", "int8", "nf4"))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import torch
    import transformers
    from gpu_common import SHARED_FALLBACK_BYTES, process_gpu_memory, require_gpu_free

    require_gpu_free()
    torch.manual_seed(SEED)
    repo, revision, quant = MODELS[args.name]
    quant = args.quant or quant
    t0 = time.time()
    tok, model, unexpected = load(repo, revision, quant)
    load_s = time.time() - t0
    stop = sorted({model.generation_config.eos_token_id, tok.eos_token_id})  # end of text and end of chat turn
    n_vision = sum("visual" in k for k in unexpected)
    print(f"{repo} {quant} loaded in {load_s:.0f}s; unused checkpoint keys {len(unexpected)} ({n_vision} vision)",
          flush=True)

    seen: dict = {}

    def call(name: str, prompt: str, cwd: str) -> dict:
        if prompt in seen:  # greedy decoding: the one retry would repeat the same tokens, so it is replayed
            return dict(seen[prompt], wall_s=0.0, replayed=True)
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      enable_thinking=False, return_tensors="pt", return_dict=True).to(0)
        n_in = ids["input_ids"].shape[1]
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        with torch.inference_mode():
            out = model.generate(**ids, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 max_new_tokens=MAX_NEW, eos_token_id=stop, pad_token_id=stop[0])
        wall = time.time() - start
        new = out[0, n_in:]
        seen[prompt] = rec = {"status": "reply", "reply": tok.decode(new, skip_special_tokens=True), "wall_s": round(wall, 2),
                "contestant": name, "model": repo, "revision": revision, "quant": quant, "thinking": False,
                "tokens": {"input": int(n_in), "output": int(len(new))}, "hit_max_new": int(len(new)) >= MAX_NEW,
                "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        return dict(rec)

    with process_gpu_memory() as mem:  # Windows counters: shared use above 512 MiB means a spill into system RAM
        rc = label_all(args.name, call_fn=call, limit=args.limit)
    print(f"process GPU memory: {mem}", flush=True)
    write_json(os.path.join(RUN, f"runtime_{args.name}.json"),
               {"repo": repo, "revision": revision, "quant": quant, "load_s": round(load_s, 1),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0), "max_new_tokens": MAX_NEW, "process_gpu_memory": mem,
                "spill": mem.get("peak_shared_bytes", 0) > SHARED_FALLBACK_BYTES})
    sys.exit(rc)


if __name__ == "__main__":
    main()
