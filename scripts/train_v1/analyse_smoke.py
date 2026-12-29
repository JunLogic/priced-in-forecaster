"""Phase 1 analysis of the train-v1 smoke probes (no GPU). Reads <run>/<stage><tag>.metrics.json and
.completions.jsonl and prints validity, failure categories, think-block counts, prompt-filter survival by
stratum, memory, and SFT-vs-GRPO completion diffs for the same prompt and sample index.

    python scripts/train_v1/analyse_smoke.py --runs runs/smoke/train_v1_d32 --tag -reprobe --out report.json

All numbers are in-sample: the probes sample the same 16 train tasks the smoke SFT and GRPO fits used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_common import FAILURE_CATEGORIES  # noqa: E402

from implied.forecaster.gates import STRATA, ZERO_STD, filter_report, reward_std  # noqa: E402

GIB = 2**30


def load(run: str, stage: str, tag: str):
    with open(os.path.join(run, f"{stage}{tag}.metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    path = os.path.join(run, f"{stage}{tag}.completions.jsonl")
    samples = [json.loads(line) for line in open(path, encoding="utf-8")] if os.path.exists(path) else []
    return metrics, samples


def stage_summary(metrics: dict, samples: list) -> dict:
    groups = metrics["groups"]
    by_cat = Counter(s["category"] for s in samples if not s["valid"])
    examples = {}
    for s in samples:
        if not s["valid"] and s["category"] not in examples:
            examples[s["category"]] = {"task_id": s["task_id"], "stratum": s["stratum"], "detail": s["detail"],
                                       "text": s["text"][:220]}
    valid_by = defaultdict(lambda: [0, 0])
    for g in groups:
        valid_by[g["stratum"]][0] += g["valid"]
        valid_by[g["stratum"]][1] += 8
    sd_by = defaultdict(list)
    for g in groups:
        sd_by[g["stratum"]].append(reward_std(g["rewards"]))
    proc = metrics.get("process_gpu_memory") or {}
    return {
        "valid": metrics["valid_specs"], "samples": metrics["samples"],
        "valid_by_stratum": {k: f"{v[0]}/{v[1]}" for k, v in sorted(valid_by.items(), key=lambda kv: STRATA.index(kv[0]))},
        "mean_reward_sd_by_stratum": {s: round(sum(v) / len(v), 3) for s, v in sorted(sd_by.items(), key=lambda kv: STRATA.index(kv[0]))},
        "failures": {c: by_cat.get(c, 0) for c in FAILURE_CATEGORIES}, "failure_examples": examples,
        "think_in_text": sum("<think>" in s["text"] for s in samples),
        "think_in_raw": sum(s.get("think_in_raw", False) for s in samples),
        "truncated": sum(not s["ended_with_eos"] for s in samples),
        "filter": filter_report(groups, ZERO_STD),
        "memory_gib": {"max_allocated": metrics["peak_allocated_bytes"] / GIB,
                       "max_reserved": metrics["peak_reserved_bytes"] / GIB,
                       "board_peak_sampled": metrics["peak_device_bytes"] / GIB,
                       "board_baseline": metrics["baseline_device_bytes"] / GIB,
                       "process_dedicated_peak": proc.get("peak_dedicated_bytes", 0) / GIB,
                       "process_shared_peak": proc.get("peak_shared_bytes", 0) / GIB,
                       "sysmem_fallback": proc.get("sysmem_fallback")},
        "adapter": metrics.get("adapter"), "wall_seconds": metrics["wall_seconds"],
        "max_new_tokens": metrics.get("max_new_tokens", 160),
    }


def diff_stages(a: list, b: list, n: int = 4) -> dict:
    """Same prompt and sample index: how many completions are byte-identical, plus a few differing pairs."""
    key = {(s["task_id"], s["sample"]): s for s in a}
    same, pairs = 0, []
    for s in b:
        t = key.get((s["task_id"], s["sample"]))
        if t is None:
            continue
        if t["text"] == s["text"]:
            same += 1
        elif len(pairs) < n:
            pairs.append({"task_id": s["task_id"], "sample": s["sample"], "sft": t["text"][:160], "grpo": s["text"][:160]})
    first_same = [s for s in b if key.get((s["task_id"], s["sample"])) and key[(s["task_id"], s["sample"])]["text"] == s["text"]][:2]
    return {"compared": len(b), "identical": same, "differing_examples": pairs,
            "identical_examples": [{"task_id": s["task_id"], "sample": s["sample"], "text": s["text"][:160]} for s in first_same]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs/smoke/train_v1_d32")
    ap.add_argument("--tag", default="-reprobe")
    ap.add_argument("--presets", default="rtx3080-1.7b,rtx3080-safe")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report = {}
    for preset in args.presets.split(","):
        run = os.path.join(args.runs, preset)
        rep = {}
        loaded = {}
        for stage in ("probe-sft", "probe-grpo"):
            try:
                loaded[stage] = load(run, stage, args.tag)
            except FileNotFoundError:
                continue
            rep[stage] = stage_summary(*loaded[stage])
            orig = os.path.join(run, f"{stage}.metrics.json")
            if os.path.exists(orig):
                with open(orig, encoding="utf-8") as f:
                    o = json.load(f)
                rep[stage]["original_valid"] = o["valid_specs"]
                rep[stage]["original_valid_per_group_matches"] = [g["valid"] for g in o["groups"]] == \
                    [g["valid"] for g in loaded[stage][0]["groups"]]
        for stage in ("sft", "grpo"):
            path = os.path.join(run, f"{stage}.metrics.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    m = json.load(f)
                rep[stage] = {"max_allocated_gib": m["peak_allocated_bytes"] / GIB,
                              "max_reserved_gib": m["peak_reserved_bytes"] / GIB,
                              "board_peak_sampled_gib": m["peak_device_bytes"] / GIB,
                              "board_baseline_gib": m["baseline_device_bytes"] / GIB,
                              "s_per_step": sum(m["steps"]) / len(m["steps"]), "steps": len(m["steps"])}
        if len(loaded) == 2:
            rep["sft_vs_grpo_completions"] = diff_stages(loaded["probe-sft"][1], loaded["probe-grpo"][1])
        report[preset] = rep
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)


if __name__ == "__main__":
    main()
