"""Add LLM traces (qwen3:8b via Ollama) to the train-v1 SFT seed. RUN ON THE WINDOWS PC ONLY.

Not run on the Mac (no model work there). TRAIN tasks only.

    ollama pull qwen3:8b
    python scripts/train_v1/add_llm_traces.py --db pm.db --n 8 --limit 1500

For each train task, sample ``--n`` completions from the LLM policy. Every completion goes through
``parse_completion``, so specs are validated against the task's context. The executor runs them through
the leak-proof View, and the best completion with positive reward is kept (expert iteration, as in
``rl.build_sft_rows``). The LLM rows are then merged with the heuristic seed, deduplicated per task
(highest reward wins), balanced by (mode, stratum, family) and written to ``seed_plus_llm.jsonl``, along
with ``llm_report.json``. ``--dry-run`` checks inputs and prints the plan without calling the model.

The prompt is ``forecaster.prompts`` at the current PROMPT_VERSION; it is recorded on every row.
Ollama runs at temperature ``--temperature``, so samples differ; record the Ollama version and model
digest (``ollama show qwen3:8b``) in the report by passing ``--model-digest``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_sft_seed import describe, load_train_tasks, sha256  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster.policies import LLMPolicy  # noqa: E402
from implied.forecaster.prompts import PROMPT_VERSION  # noqa: E402
from implied.forecaster.rl import balance_sft_rows, build_sft_rows, write_dataset  # noqa: E402
from implied.forecaster.splits import TRAIN_V1_SFT_DIR, TRAIN_V1_TASKS_DIR  # noqa: E402
from implied.forecaster.world import World  # noqa: E402


def merge(seed_rows, llm_rows):
    """One row per task: the higher reward wins (ties keep the seed row)."""
    best = {}
    for r in list(seed_rows) + list(llm_rows):
        k = r.get("task_id") or r["prompt"][1]["content"]
        if k not in best or r["reward"] > best[k]["reward"]:
            best[k] = r
    return list(best.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--tasks", default=TRAIN_V1_TASKS_DIR)
    ap.add_argument("--seed-file", default=os.path.join(TRAIN_V1_SFT_DIR, "seed_heuristic_only.jsonl"))
    ap.add_argument("--out", default=TRAIN_V1_SFT_DIR)
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--base-url", default="ollama")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N train tasks (0 = all)")
    ap.add_argument("--balance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-digest", default="", help="from `ollama show qwen3:8b`, for the report")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tasks = load_train_tasks(args.tasks, ["masked"])
    if args.limit:
        tasks = tasks[: args.limit]
    seed_rows = [json.loads(line) for line in open(args.seed_file, encoding="utf-8")]
    print(f"{len(tasks)} train tasks, {len(seed_rows)} seed rows, model {args.model}, n={args.n}, "
          f"prompt {PROMPT_VERSION}")
    if args.dry_run:
        return

    from implied.nl.llm import OpenAICompatibleLLM

    t0 = time.time()
    w = World(MarketStore(args.db, readonly=True))
    llm = OpenAICompatibleLLM(model=args.model, base_url=args.base_url, temperature=args.temperature)
    pol = LLMPolicy(llm, name=f"llm:{args.model}")
    llm_rows = build_sft_rows(w, tasks, [pol], n=args.n, balance=0, seed=args.seed)
    raw = os.path.join(args.out, "llm_rows.jsonl")
    write_dataset(llm_rows, raw)
    merged = balance_sft_rows(merge(seed_rows, llm_rows), args.balance, seed=args.seed)
    out = os.path.join(args.out, "seed_plus_llm.jsonl")
    write_dataset(merged, out)
    report = {
        "db_sha256": hashlib.sha256(open(args.db, "rb").read()).hexdigest(), "prompt_version": PROMPT_VERSION,
        "model": args.model, "model_digest": args.model_digest, "temperature": args.temperature, "n": args.n,
        "tasks": len(tasks), "llm_kept": len(llm_rows), "llm_yield": len(llm_rows) / max(1, len(tasks)),
        "llm_families": dict(Counter(r["family"] for r in llm_rows)),
        "llm_reward": describe([r["reward"] for r in llm_rows]),
        "merged_rows": len(merged), "merged_source": dict(Counter(r["source"] for r in merged)),
        "merged_groups": {"/".join(k): v for k, v in sorted(Counter((r["mode"], r["stratum"], r["family"]) for r in merged).items())},
        "files": {"llm_rows.jsonl": sha256(raw), "seed_plus_llm.jsonl": sha256(out),
                  os.path.basename(args.seed_file): sha256(args.seed_file)},
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "llm_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
