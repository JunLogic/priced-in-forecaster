"""PART 4, DESCRIPTIVE: memory-spill cost from the 29 Nov smoke-test logs only (no new runs).

Compares the two smoke presets run on the RTX 3080 (10 GB) on 2026-11-29 (D-33):
    rtx3080-1.7b : Qwen3-1.7B, bf16 LoRA
    rtx3080-safe : Qwen3-4B-Instruct-2507, 4-bit QLoRA
Same 16 train tasks (4 per stratum), group 8, max 160 new tokens, T 0.8, seed 0.

Reads runs/smoke/train_v1_d32/<preset>/{grpo,sft,probe-*}.metrics.json and probe-*-reprobe.completions.jsonl.
- GRPO seconds per optimizer step: the ``steps`` timings (5 steps, 4 groups of 8 per step).
- Generation tokens/s (probe runs: generation only, 16 groups of 8 samples): generated tokens (sum of per-sample
  token counts) / sum of per-group seconds; also the padded rate (8 x longest sample per group / seconds), since a
  batched group costs its longest sample.
- GRPO end-to-end generated tokens/s: completions/mean_length x 32 / step_time (includes the training pass).
- Peak VRAM (torch peak allocated / reserved, device peak) and the Windows shared-memory counters
  (``process_gpu_memory``: peak shared bytes, samples over the system-memory fallback threshold).

    python scripts/posthoc/spill_cost.py              -> eval/posthoc/spill_cost.json
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict

from posthoc_common import REPO, out_json

PRESETS = {"rtx3080-1.7b": "Qwen3-1.7B bf16 LoRA", "rtx3080-safe": "Qwen3-4B-Instruct-2507 4-bit QLoRA"}
GIB = 1024 ** 3
PROBES = ("probe-sft", "probe-grpo", "probe-sft-reprobe", "probe-grpo-reprobe")


def load(preset: str, name: str):
    p = REPO / "runs/smoke/train_v1_d32" / preset / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def mem(d: dict) -> dict:
    out = {k.replace("_bytes", "_gib"): round(d[k] / GIB, 2)
           for k in ("peak_allocated_bytes", "peak_reserved_bytes", "peak_device_bytes") if k in d}
    pg = d.get("process_gpu_memory")
    if pg:
        out.update(peak_shared_gib=round(pg["peak_shared_bytes"] / GIB, 2),
                   peak_dedicated_gib=round(pg["peak_dedicated_bytes"] / GIB, 2),
                   samples_over_sysmem_fallback=f"{pg['shared_samples_over_fallback']}/{pg['samples']}",
                   sysmem_fallback=pg["sysmem_fallback"])
    return out


def probe_rates(preset: str, name: str, d: dict) -> dict:
    out = {"wall_seconds": round(d["wall_seconds"], 1), "group_seconds_sum": round(sum(g["seconds"] for g in d["groups"]), 1),
           "valid_specs": f"{d['valid_specs']}/{d['samples']}", **mem(d)}
    comp = REPO / "runs/smoke/train_v1_d32" / preset / f"{name}.completions.jsonl"
    if comp.exists():
        by = defaultdict(list)
        for line in open(comp, encoding="utf-8"):
            c = json.loads(line)
            by[c["task_id"]].append(c["tokens"])
        secs = {g["task_id"]: g["seconds"] for g in d["groups"]}
        gen = sum(sum(v) for v in by.values())
        padded = sum(len(v) * max(v) for v in by.values())
        out.update(generated_tokens=gen, mean_tokens_per_sample=round(gen / sum(map(len, by.values())), 1),
                   tokens_per_s=round(gen / sum(secs.values()), 1), padded_tokens_per_s=round(padded / sum(secs.values()), 1))
    return out


def main() -> None:
    result = {"label": "DESCRIPTIVE, from existing 29 Nov smoke logs only (no new runs)", "presets": {}}
    for preset, desc in PRESETS.items():
        g, s = load(preset, "grpo.metrics.json"), load(preset, "sft.metrics.json")
        logs = [x for x in g["logs"] if "step_time" in x]
        e2e = [x["completions/mean_length"] * 32 / x["step_time"] for x in logs]
        p = {"model": desc, "quantized_4bit": g["model"]["quantized_4bit"],
             "grpo": {"seconds_per_step": [round(x, 1) for x in g["steps"]],
                      "mean_seconds_per_step": round(statistics.mean(g["steps"]), 1),
                      "median_seconds_per_step": round(statistics.median(g["steps"]), 1),
                      "mean_completion_length": round(statistics.mean(x["completions/mean_length"] for x in logs), 1),
                      "end_to_end_generated_tokens_per_s": round(statistics.mean(e2e), 2),
                      "wall_seconds": round(g["wall_seconds"], 1), **mem(g)},
             "sft": {"mean_seconds_per_step": round(statistics.mean(s["steps"]), 2), **mem(s)},
             "probes": {}}
        for name in PROBES:
            d = load(preset, f"{name}.metrics.json")
            if d:
                p["probes"][name] = probe_rates(preset, name, d)
        result["presets"][preset] = p
    a, b = result["presets"]["rtx3080-1.7b"], result["presets"]["rtx3080-safe"]
    tok = {n: (a["probes"][n].get("tokens_per_s"), b["probes"][n].get("tokens_per_s")) for n in PROBES
           if "tokens_per_s" in a["probes"].get(n, {}) and "tokens_per_s" in b["probes"].get(n, {})}
    result["ratios_4b_over_1p7b"] = {
        "grpo_seconds_per_step_mean": round(b["grpo"]["mean_seconds_per_step"] / a["grpo"]["mean_seconds_per_step"], 2),
        "grpo_seconds_per_step_median": round(b["grpo"]["median_seconds_per_step"] / a["grpo"]["median_seconds_per_step"], 2),
        "sft_seconds_per_step": round(b["sft"]["mean_seconds_per_step"] / a["sft"]["mean_seconds_per_step"], 2),
        "generation_tokens_per_s_slowdown(1.7B/4B)": {n: round(x / y, 2) for n, (x, y) in tok.items()},
        "4b_same_probe_rerun_wall(reprobe/probe)": {
            "grpo": round(b["probes"]["probe-grpo-reprobe"]["wall_seconds"] / b["probes"]["probe-grpo"]["wall_seconds"], 2),
            "sft": round(b["probes"]["probe-sft-reprobe"]["wall_seconds"] / b["probes"]["probe-sft"]["wall_seconds"], 2)},
    }
    result["confounds"] = [
        "The 4B preset is also 4-bit QLoRA (dequantisation cost) and ~2.3x the parameters, so the ratio is not spill alone.",
        "Completion lengths differ (probe means: 1.7B 50-56 tokens with more truncation at 160, 4B 47-48), so per-step "
        "token counts differ; tokens/s normalises for that only partly (a batched group costs its longest sample).",
        "peak_device_gib is the board's dedicated memory (capped near 10 GB); reserved above that lives in Windows "
        "shared (system) memory: 4B probes reserved 14.12 GiB, 4B GRPO 11.79 GiB.",
        "Only the reprobe runs logged process shared-memory counters; the first probe runs and GRPO runs did not.",
    ]
    out_json("eval/posthoc/spill_cost.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
