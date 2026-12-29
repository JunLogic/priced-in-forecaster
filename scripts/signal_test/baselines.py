"""Build and score both clue contexts on the registered D-32 train tasks.

Run from the signal worktree with ``python -m scripts.signal_test.baselines``.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from implied.forecaster.executor import ExecError, Executor
from implied.forecaster.gates import BOOT_SEED, N_BOOT, cluster_bootstrap
from implied.forecaster.policies import HeuristicPolicy
from implied.forecaster.reward import kl
from implied.forecaster.shrinkage import STRATA, anchor_value
from implied.forecaster.splits import is_sports
from implied.forecaster.tasks import Context, build_context

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "label_bakeoff"))

import rules  # noqa: E402
from bake_common import ANSWER_KEY, LABELS, TRAIN_TASKS_SHA256, check_db, load_train, open_world, sha256  # noqa: E402

LABEL_DIR = ROOT.parent / "priced-in-label" / "eval" / "labels_v1"
OUT = ROOT / "eval" / "signal_test"
K = 20
SEED = 20261204
ARMS = ("v12_full", "v12_clues", "v12_rest", "base", "nearest_clues", "nearest_rest")
WIDE_MARGIN = 0.05
DATE_CUTS = {
    "qwen3_8b_release": "2025-04-29",
    "qwen35_9b_release": "2026-03-02",
    "qwen3_d32": "2026-01-01",
    "haiku": "2026-06-30",
    "luna": "2026-05-18",
    "terra_sol": "2026-06-01",
}


@dataclass(frozen=True)
class Label:
    kind: str
    strength: float | None
    as_of: int


def read_labels(path: Path, targets: set[str], expected_rows: int) -> dict:
    rows = {}
    line_no = 0
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                target, candidate = row["target_id"], row["candidate_id"]
                kind, strength, as_of = row["label"], row["strength"], row["as_of"]
                if not isinstance(target, str) or not isinstance(candidate, str) or type(as_of) is not int:
                    raise ValueError("invalid pair ID or as-of")
                if kind not in LABELS:
                    raise ValueError(f"invalid label {kind!r}")
                if kind == "CLUE" and (type(strength) not in (int, float) or not 0 <= strength <= 1):
                    raise ValueError(f"invalid clue strength {strength!r}")
                if target in targets:
                    if (target, candidate) in rows:
                        raise ValueError(f"duplicate signal pair {(target, candidate)!r}")
                    rows[target, candidate] = Label(kind, strength, as_of)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if line_no != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows, found {line_no}")
    return rows


def classify(labels: tuple[Label, ...], rule: str | None) -> tuple[bool, float | None]:
    if rule in ANSWER_KEY or any(label.kind in ANSWER_KEY for label in labels):
        return False, None
    if not any(label.kind == "CLUE" for label in labels):
        return True, None
    return True, sum(label.strength if label.kind == "CLUE" else 0 for label in labels) / len(labels)


def filter_context(world, task, full: Context, haiku: dict, terra: dict):
    clues, rest, strengths = [], [], {}
    for candidate in full.candidates:
        key = (task.target_id, candidate.market_id)
        rule = rules.label(world, *key, task.as_of)[0]
        labels = tuple(source[key] for source in (haiku, terra) if key in source)
        if any(label.as_of > task.as_of for label in labels):
            raise ValueError(f"{task.task_id}: label for {key} was derived from a later as-of date")
        if not labels and rule not in ANSWER_KEY:
            raise ValueError(f"{task.task_id}: unlabelled non-rule pair {key}")
        keep, strength = classify(labels, rule)
        if keep:
            rest.append(candidate)
        if strength is not None:
            clues.append(candidate)
            strengths[candidate.market_id] = strength
    return replace(full, candidates=clues), replace(full, candidates=rest), strengths


def nearest(ctx: Context):
    return max(ctx.candidates, key=lambda c: c.similarity, default=None)


def heuristic(executor, policy, task, ctx):
    spec = policy.propose(ctx)[0].spec
    try:
        # Hide dropped inputs at execution time as well as at proposal time.
        view = task.view(executor.w)
        hidden = set(executor.w.markets) - ctx.allowed_ids
        return executor.predict(spec, task, view=replace(view, hidden=view.hidden | hidden)), False
    except ExecError:
        candidate = nearest(ctx)
        return (candidate.price if candidate else 0.5), True


def score_task(world, executor, policy, task, haiku, terra):
    full = build_context(world, task, k=K)
    clues, rest, strengths = filter_context(world, task, full, haiku, terra)
    copied = {"clues": nearest(clues), "rest": nearest(rest)}
    base = anchor_value(policy.shrink, full)
    predictions, fallbacks = {}, {}
    for name, ctx in (("full", full), ("clues", clues), ("rest", rest)):
        predictions[f"v12_{name}"], fallbacks[f"fallback_{name}"] = heuristic(executor, policy, task, ctx)
    predictions["base"] = base
    for name, candidate in copied.items():
        predictions[f"nearest_{name}"] = candidate.price if candidate else base
    return {
        "task_id": task.task_id, "target_id": task.target_id, "as_of": full.as_of,
        "event": task.meta.get("event") or task.target_id, "stratum": task.stratum,
        "n_full": len(full.candidates), "n_clues": len(clues.candidates), "n_rest": len(rest.candidates),
        "clues": list(strengths.items()), "clues_plus_rest": [c.market_id for c in rest.candidates],
        **{f"nearest_{k}_id": c.market_id if c else None for k, c in copied.items()},
        **fallbacks, **{f"p_{k}": p for k, p in predictions.items()},
        **{f"kl_{k}": kl(task.truth, p) for k, p in predictions.items()},
    }


def agreement(haiku, terra) -> dict:
    shared = sorted(haiku.keys() & terra.keys())
    key_pairs, non_key_pairs = [], []
    for pair in shared:
        h, t = haiku[pair].kind, terra[pair].kind
        key_pairs.append((h in ANSWER_KEY, t in ANSWER_KEY))
        if h not in ANSWER_KEY and t not in ANSWER_KEY:
            non_key_pairs.append((h == "CLUE", t == "CLUE"))

    def compare(pairs):
        counts = Counter(pairs)
        both = counts[True, True]
        h_only, t_only = counts[True, False], counts[False, True]
        neither = counts[False, False]
        n = len(pairs)
        observed = (both + neither) / n
        expected = ((both + h_only) * (both + t_only) + (neither + t_only) * (neither + h_only)) / n**2
        return {"n": n, "both": both, "haiku_only": h_only, "terra_only": t_only, "neither": neither,
                "agreement": observed, "kappa": (observed - expected) / (1 - expected) if expected < 1 else None}

    return {"haiku_signal_pairs": len(haiku), "terra_signal_pairs": len(terra), "shared": len(shared),
            "answer_key": compare(key_pairs), "clue_given_both_non_key": compare(non_key_pairs)}


def ci(values, events):
    return cluster_bootstrap(values, events, n_boot=N_BOOT, seed=BOOT_SEED)


def halfwidth(interval):
    return (interval["hi"] - interval["lo"]) / 2


def summarise(rows):
    events = [row["event"] for row in rows]
    losses = {arm: np.array([row[f"kl_{arm}"] for row in rows]) for arm in ARMS}
    intervals = {arm: ci(values, events) for arm, values in losses.items()}
    iid = ci(losses["v12_full"], range(len(rows)))
    deff = (halfwidth(intervals["v12_full"]) / halfwidth(iid)) ** 2
    nearest_gains = {name: ci(losses["base"] - losses[f"nearest_{name}"], events) for name in ("clues", "rest")}
    return {
        "tasks": len(rows), "events": len(set(events)), "targets": len({r["target_id"] for r in rows}),
        "design_effect": deff, "effective_tasks": len(rows) / deff,
        "mean_candidates": {name: float(np.mean([r[f"n_{name}"] for r in rows])) for name in ("full", "clues", "rest")},
        "zero_clues": sum(row["n_clues"] == 0 for row in rows),
        "zero_rest": sum(row["n_rest"] == 0 for row in rows),
        "heuristic_fallbacks": {name: sum(r[f"fallback_{name}"] for r in rows) for name in ("full", "clues", "rest")},
        "baselines": intervals, "nearest_gain_over_base": nearest_gains,
        "wide_gain": {name: g["mean"] >= WIDE_MARGIN and g["lo"] > 0 for name, g in nearest_gains.items()},
    }


def power_proxy(rows):
    events = [row["event"] for row in rows]
    out = {"tasks": len(rows), "events": len(set(events))}
    for ref in ("base", "v12_full"):
        delta = np.array([row[f"kl_{ref}"] - row["kl_v12_clues"] for row in rows])
        se = halfwidth(ci(delta, events)) / 1.96
        out[ref] = {"paired_task_sd": float(delta.std(ddof=1)), "mean_variance": se**2,
                    "cluster_se": se, "mde_80pct": (1.96 + 0.842) * se}
    return out


def build():
    targets_path = LABEL_DIR / "signal_targets.json"
    input_paths = [targets_path, LABEL_DIR / "labels_haiku.jsonl", LABEL_DIR / "labels_terra.jsonl"]
    manifest = json.loads(targets_path.read_text(encoding="utf-8"))
    targets = set(manifest["target_ids"])
    if len(targets) != len(manifest["target_ids"]) or len(targets) != 400:
        raise ValueError("expected 400 distinct signal targets")
    haiku = read_labels(input_paths[1], targets, 47_522)
    terra = read_labels(input_paths[2], targets, 11_636)
    if haiku.keys() != terra.keys() or len(terra) != manifest["signal_pairs"]:
        raise ValueError("label files disagree on signal-pair coverage")
    tasks = [t for t in load_train(allow_excluded=True) if t.target_id in targets]  # scoring only (D-56)
    if {t.target_id for t in tasks} != targets:
        raise ValueError("some signal targets are missing from train")
    if len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("duplicate train task ID")
    world = open_world()
    try:
        policy, executor = HeuristicPolicy("v1.2"), Executor(world)
        rows = []
        for task in tasks:
            if task.mode != "masked" or task.horizon_days != 7 or task.truth is None:
                raise ValueError(f"{task.task_id}: expected a scored 7-day masked task")
            if is_sports(world.markets[task.target_id]):
                raise ValueError(f"{task.task_id}: sports target in the D-48 train cohort")
            rows.append(score_task(world, executor, policy, task, haiku, terra))
    finally:
        world.store.conn.close()

    groups = {"overall": rows, **{s: [r for r in rows if r["stratum"] == s] for s in STRATA}}
    # Review highest apparent copying advantage, with stable ties and actual copied candidate IDs.
    def gain(row, variant):
        return row["kl_base"] - row[f"kl_nearest_{variant}"]

    review = []
    for row in sorted(rows, key=lambda r: (-max(gain(r, v) for v in ("clues", "rest")), r["task_id"]))[:20]:
        review.append({k: row[k] for k in ("task_id", "as_of", "target_id", "event", "stratum", "nearest_clues_id",
                                            "nearest_rest_id")} | {f"gain_{v}": gain(row, v) for v in ("clues", "rest")})
    return rows, {
        "bootstrap": {"draws": N_BOOT, "seed": BOOT_SEED, "cluster": "event"},
        "wide_nearest_gain_nats": WIDE_MARGIN, "sports_tasks": 0,
        "input_sha256": {p.name: sha256(p) for p in input_paths} | {"train_masked.jsonl": TRAIN_TASKS_SHA256},
        "agreement": agreement(haiku, terra), "groups": {k: summarise(rs) for k, rs in groups.items()},
        "nearest_review": review,
        "power": {"overall": power_proxy(rows)} | {name: {"strictly_after": cutoff, **power_proxy(
            [r for r in rows if r["as_of"] > cutoff])} for name, cutoff in DATE_CUTS.items()},
    }


def main():
    before = check_db("before baselines")
    try:
        rows, report = build()
    finally:
        after = check_db("after baselines")
    report["pm_db_sha256"] = {"before": before, "after": after}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "per_task.csv"
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **{k: json.dumps(row[k], separators=(",", ":")) for k in ("clues", "clues_plus_rest")}})
    report["per_task_sha256"] = sha256(path)
    (OUT / "baselines.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Scored {len(rows)} train tasks. Results in {OUT}")


if __name__ == "__main__":
    main()
