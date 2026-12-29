"""Time-capped qwen3:8b (Ollama) trace sampling on TRAIN tasks for the train-v1 final SFT file. RUN ON THE PC.

    python scripts/train_v1/run_traces.py --db pm.db --k 20 --n 8 --max-seconds 7200 \
        --out runs/sft/train_v1_d32/traces_k20

Step 3 of the train-v1 plan. For each train task, in a seed-0 order that interleaves the four strata (so any
prefix cut off by the deadline stays stratum-balanced), sample ``--n`` completions from qwen3:8b with the frozen
``forecaster`` prompt rendered at ``--k`` candidates. Every completion goes through ``parse_completion`` and the
executor (leak-proof ``View``); the best valid completion and all sample rewards are written, one line per task,
to ``traces.jsonl`` as soon as the task finishes. The anti-luck filter and the merge with the heuristic seed are
applied later by ``build_final_sft.py``, so this file keeps every winner for the report.

Decoding: Ollama native ``/api/chat`` with ``think: false`` (Qwen3 thinking off, as for the parent, D-33),
``format: json``, temperature 0.8, per-sample seed = sample index. The prompt text is unchanged, so
PROMPT_VERSION is unchanged. A torch job must not run at the same time (one GPU consumer).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.request
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_sft_seed import load_train_tasks  # noqa: E402
from gpu_common import check_db, sha256_file  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.gates import STRATA  # noqa: E402
from implied.forecaster.policies import parse_completion  # noqa: E402
from implied.forecaster.prompts import PROMPT_VERSION, SYSTEM, USER  # noqa: E402
from implied.forecaster.reward import baseline, reward_from_prediction  # noqa: E402
from implied.forecaster.splits import TRAIN_V1_TASKS_DIR  # noqa: E402
from implied.forecaster.tasks import build_context  # noqa: E402
from implied.forecaster.world import LeakError, World  # noqa: E402


def interleaved_order(tasks, seed: int = 0) -> list:
    """Shuffle each stratum with one seeded RNG, then round-robin across strata."""
    rng = random.Random(seed)
    per = {s: [t for t in tasks if t.stratum == s] for s in STRATA}
    for s in STRATA:
        rng.shuffle(per[s])
    out = []
    for i in range(max(len(v) for v in per.values())):
        out += [per[s][i] for s in STRATA if i < len(per[s])]
    return out


class OllamaChat:
    def __init__(self, model: str, url: str, temperature: float, num_ctx: int, num_predict: int, timeout: float):
        self.model, self.url, self.temperature = model, url.rstrip("/"), temperature
        self.num_ctx, self.num_predict, self.timeout = num_ctx, num_predict, timeout

    def complete(self, system: str, user: str, seed: int) -> str:
        body = {"model": self.model, "stream": False, "think": False, "format": "json",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": self.temperature, "seed": seed, "num_ctx": self.num_ctx,
                            "num_predict": self.num_predict}}
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        return out["message"]["content"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--tasks", default=TRAIN_V1_TASKS_DIR)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--num-predict", type=int, default=512)
    ap.add_argument("--max-seconds", type=float, required=True, help="hard wall-clock budget")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    check_db(args.db)
    os.makedirs(args.out, exist_ok=True)
    w = World(MarketStore(args.db, readonly=True))
    ex = Executor(w)
    tasks = interleaved_order(load_train_tasks(args.tasks, ["masked"]), args.seed)
    if args.limit:
        tasks = tasks[: args.limit]
    llm = OllamaChat(args.model, args.url, args.temperature, args.num_ctx, args.num_predict, timeout=600)
    path = os.path.join(args.out, "traces.jsonl")
    done = stopped = 0
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        for t in tasks:
            if time.time() - t0 > args.max_seconds:
                stopped = 1
                break
            ctx = build_context(w, t, k=args.k)
            bp = baseline(w, t, ctx)[1]
            user = USER.format(context=ctx.render())
            samples, best = [], None
            ts = time.time()
            for i in range(args.n):
                try:
                    text = llm.complete(SYSTEM, user, seed=args.seed + i)
                except Exception as e:  # noqa: BLE001 - a server error is an invalid sample
                    samples.append({"valid": False, "reward": None, "family": None, "error": f"llm: {e}"[:200]})
                    continue
                prop = parse_completion(text, ctx)
                if prop.spec is None:
                    samples.append({"valid": False, "reward": None, "family": None, "error": prop.error[:200]})
                    continue
                try:
                    r = reward_from_prediction(t, ex.predict(prop.spec, t), bp, prop.spec)
                except LeakError:
                    raise
                except Exception as e:  # noqa: BLE001 - an execution error is an invalid sample
                    samples.append({"valid": False, "reward": None, "family": prop.spec["family"],
                                    "error": f"exec: {e}"[:200]})
                    continue
                samples.append({"valid": True, "reward": r, "family": prop.spec["family"], "error": ""})
                if best is None or r > best[1]:
                    best = (json.dumps(prop.spec), r, prop.spec["family"])
            rec = {"task_id": t.task_id, "stratum": t.stratum, "mode": t.mode, "baseline_p": bp,
                   "samples": samples, "seconds": round(time.time() - ts, 2),
                   "best": None if best is None else {"completion": best[0], "reward": best[1], "family": best[2]}}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done += 1
            if done % 10 == 0:
                print(f"{done} tasks, {time.time() - t0:.0f} s", flush=True)
    rows = [json.loads(x) for x in open(path, encoding="utf-8")]
    samples = [s for r in rows for s in r["samples"]]
    report = {"model": args.model, "k": args.k, "n": args.n, "temperature": args.temperature, "think": False,
              "prompt_version": PROMPT_VERSION, "tasks_attempted": len(rows), "tasks_available": len(tasks),
              "stopped_by_deadline": bool(stopped), "by_stratum": dict(Counter(r["stratum"] for r in rows)),
              "valid_samples": sum(s["valid"] for s in samples), "samples": len(samples),
              "winner_families": dict(Counter(r["best"]["family"] for r in rows if r["best"])),
              "positive_winners": sum(1 for r in rows if r["best"] and r["best"]["reward"] > 0),
              "seconds": round(time.time() - t0, 1), "sha256": sha256_file(path)}
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    check_db(args.db)


if __name__ == "__main__":
    main()
