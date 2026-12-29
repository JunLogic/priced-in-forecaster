"""Leakage and contamination audit for the train-v1 G1/G2 training artifacts. CPU only; pm.db read-only.

    python scripts/train_v1/audit_leakage.py --db pm.db --sft <sft.jsonl> --prompts <filter_tasks.jsonl> \
        --k 20 --dev-metadata --out runs/audit/leakage.json

Checks, for every SFT row and every GRPO prompt-filter task:

1. its task is in the train file and inside the train window (as-of and as-of + h);
2. its prompt is rebuilt byte for byte from a recording ``View``, and no price read is later than the as-of
   (``View`` raises on later reads; the audit also records the latest time actually read);
3. the prompt shows neither the target nor any hidden market id;
4. (SFT) the completion re-validates against that context, uses no target or hidden id, executes through the
   recording ``View`` with no read after the as-of, and its stored reward is reproduced. Numbers in the
   completion are compared with the realised truth (price at as-of + 7 d) to flag possible copies.

Cross-split contamination: shared events, shared target markets, exact and near-duplicate target titles
(the app's token-Jaccard rule, threshold 0.8) for train/val, and for dev with ``--dev-metadata``.
``--dev-metadata`` reads only task ids, target ids and event slugs from the reserved dev file: no truth,
no prices, no model, no scores. Truth fields are discarded at parse time.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_common import DB_SHA256, check_db, sha256_file  # noqa: E402

from implied.data import MarketStore  # noqa: E402
from implied.forecaster import world as world_mod  # noqa: E402
from implied.forecaster.executor import Executor  # noqa: E402
from implied.forecaster.gates import check_tasks_in_split  # noqa: E402
from implied.forecaster.policies import parse_completion  # noqa: E402
from implied.forecaster.prompts import SYSTEM, USER  # noqa: E402
from implied.forecaster.reward import baseline, reward_from_prediction  # noqa: E402
from implied.forecaster.rl import completion_text  # noqa: E402
from implied.forecaster.spec import spec_inputs  # noqa: E402
from implied.forecaster.splits import TRAIN_V1_TASKS_DIR  # noqa: E402
from implied.forecaster.tasks import build_context, load_tasks  # noqa: E402
from implied.forecaster.world import World  # noqa: E402

_NUM = re.compile(r"(?<![\w.])-?\d+\.\d+")
_TOK = re.compile(r"[a-z0-9]+")
_STOP = {"will", "the", "a", "an", "be", "by", "in", "of", "on", "to", "for", "at", "before", "end", "is"}


class Recorder:
    """Wrap ``View.price`` to record the latest time read relative to the task's as-of."""

    def __init__(self):
        self.reads = 0
        self.latest = None
        self._orig = world_mod.View.price
        rec = self

        def price(view, market_id, t=None):
            out = rec._orig(view, market_id, t)  # raises LeakError on t > as_of or hidden markets
            when = view.as_of if t is None else int(t)
            rec.reads += 1
            rec.latest = when if rec.latest is None else max(rec.latest, when)
            return out

        world_mod.View.price = price

    def reset(self):
        self.reads, self.latest = 0, None

    def close(self):
        world_mod.View.price = self._orig


def toks(title: str) -> set:
    return {t for t in _TOK.findall(title.lower()) if t not in _STOP}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def dev_metadata(path: str) -> list[dict]:
    """Ids and event slugs only. Truth, prices and hidden lists are dropped as each line is parsed."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out.append({"task_id": d["task_id"], "target_id": d["target_id"], "event": (d.get("meta") or {}).get("event")})
            del d
    return out


def audit_prompts(w, tasks_by_id, task_ids, k, rec, rows=None):
    """Shared checks for prompts (and, with ``rows``, SFT completions)."""
    ex = Executor(w)
    issues = defaultdict(list)
    counts = Counter()
    latest_gap = []
    numeric = Counter()
    for i, tid in enumerate(task_ids):
        t = tasks_by_id.get(tid)
        if t is None:
            issues["task not in the train file"].append(tid)
            continue
        try:
            check_tasks_in_split([t], "train")
        except PermissionError as e:
            issues["outside train window"].append(str(e))
            continue
        rec.reset()
        ctx = build_context(w, t, k=k)
        if rec.latest is not None and rec.latest > t.as_of:
            issues["prompt read after as-of"].append(tid)
        latest_gap.append(t.as_of - (rec.latest or t.as_of))
        if "truth" in ctx.task or "price_at_as_of" in (ctx.task.get("meta") or {}):
            issues["context task dict carries truth or the target's as-of price"].append(tid)
        user = USER.format(context=ctx.render())
        forbidden = {t.target_id, *t.hidden}
        shown = {c.market_id for c in ctx.candidates}
        if forbidden & shown or any(f"\n{m} |" in user for m in forbidden):
            issues["prompt shows target or hidden id"].append(tid)
        counts["prompts"] += 1
        if rows is None:
            continue
        row = rows[i]
        if row["prompt"][0]["content"] != SYSTEM or row["prompt"][1]["content"] != user:
            issues["stored prompt differs from the View rebuild"].append(tid)
        text = completion_text(row["completion"])
        prop = parse_completion(text, ctx)
        if prop.spec is None:
            issues["completion fails validation"].append(f"{tid}: {prop.error}")
            continue
        if spec_inputs(prop.spec) & forbidden:
            issues["completion uses target or hidden id"].append(tid)
        rec.reset()
        p = ex.predict(prop.spec, t)
        if rec.latest is not None and rec.latest > t.as_of:
            issues["executor read after as-of"].append(tid)
        r = reward_from_prediction(t, p, baseline(w, t, ctx)[1], prop.spec)
        if abs(r - row["reward"]) > 1e-9:
            issues["stored reward not reproduced"].append(f"{tid}: {row['reward']} vs {r}")
        for x in _NUM.findall(text):
            numeric["numbers"] += 1
            if abs(float(x) - t.truth) <= 5e-4:
                numeric["within 0.0005 of truth"] += 1
                numeric[f"field value {x}"] += 1
        counts["completions"] += 1
        counts[f"family:{prop.spec['family']}"] += 1
    return {"counts": dict(counts), "issues": {k: {"n": len(v), "examples": v[:3]} for k, v in issues.items()},
            "min_seconds_between_latest_read_and_as_of": min(latest_gap) if latest_gap else None,
            "numeric_vs_truth": dict(numeric)}


def overlap(w, splits: dict) -> dict:
    """Shared events, targets and duplicate titles between each pair of splits."""
    meta = {}
    for name, items in splits.items():
        titles = {}
        for it in items:
            m = w.markets.get(it["target_id"])
            titles[it["target_id"]] = m.title if m else ""
        meta[name] = {"events": {it["event"] or it["target_id"] for it in items},
                      "targets": {it["target_id"] for it in items}, "titles": titles}
    out = {}
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = meta[a], meta[b]
            tb = {m: toks(t) for m, t in B["titles"].items()}
            exact = near = near_other_event = 0
            examples = []
            b_titles = defaultdict(set)
            for x, tt in B["titles"].items():
                b_titles[tt].add(x)
            ev_b = {it["target_id"]: it["event"] for it in splits[b]}
            ev_a = {it["target_id"]: it["event"] for it in splits[a]}
            for m, title in A["titles"].items():
                exact += bool(b_titles.get(title, set()) - {m})  # same title on a different market
                ta = toks(title)
                hits = [x for x, tt in tb.items() if x != m and jaccard(ta, tt) >= 0.8]
                if hits:
                    near += 1
                    if any(ev_b.get(x) != ev_a.get(m) for x in hits):
                        near_other_event += 1
                        if len(examples) < 3:
                            x = next(x for x in hits if ev_b.get(x) != ev_a.get(m))
                            examples.append([title, B["titles"][x]])
            out[f"{a}&{b}"] = {
                "shared_events": len(A["events"] & B["events"]), f"{a}_events": len(A["events"]),
                f"{b}_events": len(B["events"]), f"{a}_target_markets": len(A["targets"]),
                f"{b}_target_markets": len(B["targets"]), "shared_target_markets": len(A["targets"] & B["targets"]),
                f"{a}_targets_with_same_title_other_market_in_{b}": exact,
                f"{a}_targets_with_near_duplicate_in_{b}": near,
                f"{a}_targets_with_near_duplicate_in_other_event_of_{b}": near_other_event,
                "examples_other_event": examples}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="pm.db")
    ap.add_argument("--tasks", default=TRAIN_V1_TASKS_DIR)
    ap.add_argument("--sft", action="append", default=[], help="SFT jsonl to audit (repeatable)")
    ap.add_argument("--prompts", action="append", default=[], help="GRPO filter task jsonl to audit (repeatable)")
    ap.add_argument("--k", type=int, required=True, help="context size the prompts were rendered with")
    ap.add_argument("--dev-metadata", action="store_true",
                    help="read dev task ids and event slugs only (no truth, prices or scores) for overlap counts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    check_db(args.db)
    w = World(MarketStore(args.db, readonly=True))
    train = load_tasks(os.path.join(args.tasks, "train_masked.jsonl"))
    by_id = {t.task_id: t for t in train}
    rec = Recorder()
    report = {"db_sha256": DB_SHA256, "k": args.k, "sft": {}, "prompts": {}}
    try:
        for path in args.sft:
            rows = [json.loads(line) for line in open(path, encoding="utf-8")]
            res = audit_prompts(w, by_id, [r["task_id"] for r in rows], args.k, rec, rows)
            res.update(rows=len(rows), sha256=sha256_file(path), sources=dict(Counter(r.get("source") for r in rows)))
            report["sft"][os.path.basename(path)] = res
            print(path, json.dumps(res["counts"]), json.dumps(res["issues"]), flush=True)
        for path in args.prompts:
            ids = [t.task_id for t in load_tasks(path)]
            res = audit_prompts(w, by_id, ids, args.k, rec)
            res.update(rows=len(ids), sha256=sha256_file(path))
            report["prompts"][os.path.basename(path)] = res
            print(path, json.dumps(res["counts"]), json.dumps(res["issues"]), flush=True)
    finally:
        rec.close()

    def meta(tasks):
        return [{"task_id": t.task_id, "target_id": t.target_id, "event": t.meta.get("event")} for t in tasks]

    splits = {"train": meta(train), "val": meta(load_tasks(os.path.join(args.tasks, "val_masked.jsonl")))}
    if args.dev_metadata:
        splits["dev"] = dev_metadata(os.path.join(args.tasks, "dev_masked.jsonl"))
    report["overlap"] = overlap(w, splits)
    report["seconds"] = round(time.time() - t0, 1)
    check_db(args.db)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report["overlap"], indent=1))


if __name__ == "__main__":
    main()
