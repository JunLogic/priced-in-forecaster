"""Final train-v1 G1/G2 SFT file: heuristic seed at k = 20, anti-luck-filtered LLM traces and D-34 copy rows.

    python scripts/train_v1/build_final_sft.py --db pm.db --k 20 --traces runs/sft/train_v1_d32/traces_k20/traces.jsonl \
        --model-path <Qwen3-1.7B snapshot> --out runs/sft/train_v1_d32/final_k20

TRAIN tasks only. Steps (all seed 0):

1. **Seed.** Re-run the heuristic-only seed (``build_sft_seed.py``) with the prompt rendered at ``--k`` (the
   rtx3080-1.7b preset's ``context_k``): one heuristic spec per train task, kept if its reward is > 0.
2. **LLM traces (anti-luck filter).** From ``run_traces.py`` output keep each task's best qwen3:8b completion only
   if its family is not ``prior`` or ``ensemble`` and its gain (reward) is > 0.05. The prompt is rebuilt at
   ``--k`` and the completion must re-validate and reproduce its reward.
3. **Merge.** One row per task; the higher reward wins and ties keep the heuristic row.
4. **D-7 balance.** Cap every (mode, stratum, family) group at 2x the smallest *heuristic* group. The cap comes
   from the heuristic groups because a handful of LLM rows would otherwise form a 1-2 row group and cap every
   group at 2-4 rows. Small LLM groups are kept whole.
5. **D-34 copy-nearest rows.** Train tasks not already in the file whose heuristic spec copies the nearest market
   (gain exactly 0, the reward baseline). Equal per-stratum quotas (water-filled when a stratum runs out),
   sampled with seed 0, so that copy rows are at most ``--copy-share`` (20%) of the final file. These are the
   explicit exception to the anti-luck filter (D-34).
6. Every row gets ``chat_template_kwargs = {"enable_thinking": false}`` (D-33) and a ``source``.

Writes ``sft_final.jsonl`` and ``report.json`` (rows by stratum, family and source, token-length stats with the
model's tokenizer, SHA-256). Run ``audit_leakage.py --sft`` on the result.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_sft_seed import load_train_tasks  # noqa: E402
from gpu_common import check_db, sha256_file  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.gates import STRATA  # noqa: E402
from implied.forecaster.policies import HeuristicPolicy, parse_completion  # noqa: E402
from implied.forecaster.prompts import PROMPT_VERSION, SYSTEM, USER  # noqa: E402
from implied.forecaster.reward import baseline, reward_from_prediction  # noqa: E402
from implied.forecaster.rl import write_dataset  # noqa: E402
from implied.forecaster.splits import TRAIN_V1_TASKS_DIR  # noqa: E402
from implied.forecaster.tasks import build_context  # noqa: E402
from implied.forecaster.world import LeakError, World  # noqa: E402

CHAT = {"enable_thinking": False}
EXCLUDED_LLM_FAMILIES = {"prior", "ensemble"}
MIN_LLM_GAIN = 0.05


def is_copy_nearest(spec: dict, ctx) -> bool:
    if spec.get("family") != "copy" or spec.get("complement") or spec.get("shrink") or not ctx.candidates:
        return False
    return spec["input"] == max(ctx.candidates, key=lambda c: c.similarity).market_id


def stratified_quota(available: dict, total: int) -> dict:
    """Equal per-stratum quotas summing to at most ``total``, water-filled when a stratum runs out."""
    quota = {s: 0 for s in available}
    left = total
    open_ = [s for s in sorted(available) if available[s] > 0]
    while left > 0 and open_:
        share = max(1, left // len(open_))
        for s in list(open_):
            take = min(share, available[s] - quota[s], left)
            quota[s] += take
            left -= take
            if quota[s] >= available[s]:
                open_.remove(s)
            if left == 0:
                break
    return quota


def make_row(ctx, task, text: str, reward: float, source: str) -> dict:
    return {"prompt": [{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": USER.format(context=ctx.render())}],
            "completion": [{"role": "assistant", "content": text}], "chat_template_kwargs": CHAT,
            "reward": reward, "stratum": task.stratum, "mode": task.mode, "family": json.loads(text)["family"],
            "task_id": task.task_id, "source": source, "prompt_version": PROMPT_VERSION}


def describe(x) -> dict:
    a = np.asarray(x, float)
    q = np.quantile(a, [0.5, 0.9, 0.99]) if len(a) else [None] * 3
    return {"n": int(len(a)), "mean": float(a.mean()) if len(a) else None, "p50": float(q[0]), "p90": float(q[1]),
            "p99": float(q[2]), "max": int(a.max()) if len(a) else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--tasks", default=TRAIN_V1_TASKS_DIR)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--traces", default="", help="run_traces.py traces.jsonl (omit for no LLM rows)")
    ap.add_argument("--model-path", required=True, help="tokenizer for the token-length report")
    ap.add_argument("--out", required=True)
    ap.add_argument("--balance", type=float, default=2.0)
    ap.add_argument("--copy-share", type=float, default=0.20)
    ap.add_argument("--max-completion", type=int, default=384)
    ap.add_argument("--max-prompt", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    check_db(args.db)
    os.makedirs(args.out, exist_ok=True)
    w = World(MarketStore(args.db, readonly=True))
    ex = Executor(w)
    tasks = load_train_tasks(args.tasks, ["masked"])
    by_id = {t.task_id: t for t in tasks}
    heuristic = HeuristicPolicy()

    # 1. heuristic seed at k, plus the copy-nearest pool (one pass over the train tasks)
    seed_rows, copy_pool, heur_families = [], defaultdict(list), Counter()
    for t in tasks:
        ctx = build_context(w, t, k=args.k)
        bp = baseline(w, t, ctx)[1]
        spec = heuristic.propose(ctx, 1)[0].spec
        heur_families[(t.stratum, spec["family"])] += 1
        try:
            r = reward_from_prediction(t, ex.predict(spec, t), bp, spec)
        except LeakError:
            raise
        except Exception:  # noqa: BLE001 - as rl.build_sft_rows: a heuristic spec that fails to execute yields no row
            heur_families[(t.stratum, "execution error")] += 1
            continue
        text = json.dumps(spec)
        if parse_completion(text, ctx).spec is None:
            raise ValueError(f"heuristic completion fails validation for {t.task_id}")
        if r > 0:
            seed_rows.append(make_row(ctx, t, text, r, "heuristic"))
        elif is_copy_nearest(spec, ctx):
            if r != 0.0:
                raise ValueError(f"copy-nearest gain is {r}, not 0, for {t.task_id}")
            copy_pool[t.stratum].append(make_row(ctx, t, text, 0.0, "copy-nearest"))

    # 2. LLM traces, anti-luck filter
    trace_stats = Counter()
    llm_rows = []
    winner_families = Counter()
    if args.traces:
        for line in open(args.traces, encoding="utf-8"):
            rec = json.loads(line)
            trace_stats["tasks_sampled"] += 1
            best = rec["best"]
            if best is None:
                trace_stats["no valid sample"] += 1
                continue
            winner_families[best["family"]] += 1
            if best["family"] in EXCLUDED_LLM_FAMILIES:
                trace_stats[f"dropped: {best['family']} winner"] += 1
                continue
            if not best["reward"] > MIN_LLM_GAIN:
                trace_stats["dropped: gain <= 0.05"] += 1
                continue
            t = by_id[rec["task_id"]]
            ctx = build_context(w, t, k=args.k)
            prop = parse_completion(best["completion"], ctx)
            if prop.spec is None:
                raise ValueError(f"trace completion no longer validates for {t.task_id}")
            r = reward_from_prediction(t, ex.predict(prop.spec, t), baseline(w, t, ctx)[1], prop.spec)
            if abs(r - best["reward"]) > 1e-9:
                raise ValueError(f"trace reward not reproduced for {t.task_id}: {best['reward']} vs {r}")
            llm_rows.append(make_row(ctx, t, best["completion"], r, "llm:qwen3:8b"))
            trace_stats["kept"] += 1

    # 3. merge (higher reward wins, ties keep the heuristic row)
    merged = {r["task_id"]: r for r in seed_rows}
    llm_wins = llm_new = 0
    for r in llm_rows:
        cur = merged.get(r["task_id"])
        if cur is None:
            merged[r["task_id"]] = r
            llm_new += 1
        elif r["reward"] > cur["reward"]:
            merged[r["task_id"]] = r
            llm_wins += 1
    merged_rows = [merged[k] for k in sorted(merged)]

    # 4. D-7 balance with the cap from the heuristic groups
    hgroups = Counter((r["mode"], r["stratum"], r["family"]) for r in seed_rows)
    cap = max(1, int(args.balance * min(hgroups.values())))
    rng = random.Random(args.seed)
    groups = defaultdict(list)
    for r in merged_rows:
        groups[(r["mode"], r["stratum"], r["family"])].append(r)
    balanced = []
    for key in sorted(groups):
        g = list(groups[key])
        rng.shuffle(g)
        balanced += g[:cap]

    # 5. D-34 copy-nearest rows, stratified, <= copy_share of the final file
    in_file = {r["task_id"] for r in balanced}
    pool = {s: [r for r in copy_pool.get(s, []) if r["task_id"] not in in_file] for s in STRATA}
    n_copy = math.floor(args.copy_share * len(balanced) / (1 - args.copy_share))
    quota = stratified_quota({s: len(v) for s, v in pool.items()}, n_copy)
    copies = []
    for s in STRATA:
        g = list(pool[s])
        rng.shuffle(g)
        copies += g[: quota[s]]
    final = balanced + copies
    rng.shuffle(final)
    assert len(copies) <= args.copy_share * len(final) + 1e-9
    assert len({r["task_id"] for r in final}) == len(final)

    path = os.path.join(args.out, "sft_final.jsonl")
    write_dataset(final, path)

    # 6. token lengths with the parent's tokenizer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path)
    comp_len, prompt_len = [], []
    for r in final:
        comp_len.append(len(tok(r["completion"][0]["content"], add_special_tokens=False)["input_ids"]) + 1)  # + <|im_end|>
        prompt_len.append(len(tok.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True,
                                                      return_dict=True, **CHAT)["input_ids"]))
    report = {
        "db_sha256": check_db(args.db), "prompt_version": PROMPT_VERSION, "k": args.k, "seed": args.seed,
        "rows": len(final), "sha256": sha256_file(path),
        "by_source": dict(Counter(r["source"] for r in final)),
        "by_stratum": {s: dict(Counter(r["source"] for r in final if r["stratum"] == s)) for s in STRATA},
        "by_stratum_family": {f"{s}/{f}": n for (s, f), n in sorted(Counter((r["stratum"], r["family"]) for r in final).items())},
        "copy_share": len(copies) / len(final),
        "heuristic_seed_rows_k": len(seed_rows), "heuristic_groups_k": {"/".join(k): v for k, v in sorted(hgroups.items())},
        "heuristic_families_all_tasks": {f"{s}/{f}": n for (s, f), n in sorted(heur_families.items())},
        "d7_cap": cap, "dropped_by_balance": len(merged_rows) - len(balanced),
        "llm": {**dict(trace_stats), "winner_families": dict(winner_families), "replaced_heuristic_rows": llm_wins,
                "new_tasks": llm_new, "in_final": sum(r["source"].startswith("llm") for r in final),
                "families_in_final": dict(Counter(r["family"] for r in final if r["source"].startswith("llm")))},
        "copy_nearest": {"pool": {s: len(v) for s, v in pool.items()}, "quota": quota, "target_total": n_copy},
        "completion_tokens": {**describe(comp_len), f"share_over_{args.max_completion}":
                              float(np.mean(np.asarray(comp_len) > args.max_completion))},
        "prompt_tokens": {**describe(prompt_len), f"share_over_{args.max_prompt}":
                          float(np.mean(np.asarray(prompt_len) > args.max_prompt))},
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
