"""Prompt 42: cross-check the teacher's contexts against the distillation contexts, then describe HP vs HP0 on TRAIN.

    python -I -B scripts/teacher/train_describe.py

STEP 2 splits ``runs/teacher/contexts.json`` by task id and compares it with Prompt 30's contexts files and with the
prompts of ``dataset.jsonl``. STEP 3 reads the realised price at as-of + 7 d of TRAIN tasks ONLY, through Prompt 30's
``RealisedT7Reader`` (imported from the ``distill-data`` worktree), after every id was checked to be a TRAIN id. No TUNE
truth is read. Read-only on kalshi.db and pm.db. No model call.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import implied  # noqa: E402
from implied.confirm import frozen, runner  # noqa: E402
from implied.forecaster import exclusions  # noqa: E402
from implied.forecaster.gates import cluster_bootstrap  # noqa: E402
from implied.forecaster.reward import kl  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
DDATA = WORK / "priced-in-ddata"
RUNS, OUT = ROOT / "runs" / "teacher", ROOT / "eval" / "teacher"
ARMS = ("HP", "HP0")
N_BOOT, SEED = 2000, 0
LABEL = ("TRAIN, in-sample for the teacher's knowledge, memory_contaminated_possible=true, descriptive only")
SHA = {  # prefixes of the files named in the prompt / MESSAGE_FOR_ARCHITECTURE_CHAT_distill_data.md
    RUNS / "contexts.json": "3CC79329",
    DDATA / "runs" / "distill_data" / "contexts_train.json": "0CA1D486",
    DDATA / "runs" / "distill_data" / "contexts_tune.json": "6ECDC4C4",
    DDATA / "runs" / "distill_data" / "dataset.jsonl": "35DBC72B",
}


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ STEP 2 (pure)
def compare_split(teacher: dict, other: dict, b: dict) -> dict:
    """Counts of differences between the teacher's rows of one split and the distillation context rows."""
    both = sorted(set(teacher) & set(other))
    diffs: dict = {k: [] for k in ("clue_list", "b", "prompt_HP", "prompt_HP0", "any_field")}
    for t in both:
        x, y = teacher[t], other[t]
        bx, by = b[x["stratum"]], b[y["stratum"]]
        if x["clues"] != y["clues"]:
            diffs["clue_list"].append(t)
        if bx != by:
            diffs["b"].append(t)
        for arm in ARMS:
            if frozen.task_message(arm, x, bx) != frozen.task_message(arm, y, by):
                diffs[f"prompt_{arm}"].append(t)
        if {k: v for k, v in x.items() if k != "split"} != {k: v for k, v in y.items() if k != "split"}:
            diffs["any_field"].append(t)
    return {"teacher_rows": len(teacher), "other_rows": len(other), "common": len(both),
            "only_teacher": len(set(teacher) - set(other)), "only_other": len(set(other) - set(teacher)),
            "differences": {k: {"n": len(v), "examples": v[:3]} for k, v in diffs.items()}}


def clue_set(prompt: str):
    """(question, sorted clue triples with whitespace folded) of one rendered HP message."""
    body = json.loads(prompt[prompt.index("\n\n{") + 2:])
    fold = lambda s: " ".join(str(s).split())  # noqa: E731
    return fold(body["question"]), sorted((fold(c["question"]), c["price"], c["strength"]) for c in body["clues"])


def compare_prompts(teacher: dict, dataset: dict, b: dict) -> dict:
    """The teacher's HP message against the prompt Qwen trains on (``dataset.jsonl``), per task; and the stored b."""
    kinds: Counter = Counter()
    examples: dict = {}
    b_diff = []
    for t in sorted(set(teacher) & set(dataset)):
        mine = frozen.task_message("HP", teacher[t], b[teacher[t]["stratum"]])
        theirs = dataset[t]["prompt"]
        if dataset[t]["b"] != b[teacher[t]["stratum"]]:
            b_diff.append(t)
        if mine == theirs:
            kind = "identical"
        elif mine[:mine.index("\n\n{")] != theirs[:theirs.index("\n\n{")]:
            kind = "reference_block_differs"
        elif clue_set(mine) == clue_set(theirs):
            kind = "clue_order_or_whitespace_only"
        else:
            kind = "text_cut_or_content"
        kinds[kind] += 1
        examples.setdefault(kind, [])
        if len(examples[kind]) < 3:
            examples[kind].append(t)
    return {"common": sum(kinds.values()), "kinds": dict(kinds), "examples": examples,
            "b_differs": len(b_diff)}


# ------------------------------------------------------------------ STEP 3 (pure)
def check_train_ids(rows: dict, train_ids: set, tune_ids: set) -> None:
    """Every row whose truth is about to be read is a TRAIN task. Raises before any read otherwise."""
    bad = [t for t, r in rows.items() if r.get("split") != "train" or t not in train_ids or t in tune_ids]
    if bad:
        raise ValueError(f"{len(bad)} task(s) are not split=train, for example {sorted(bad)[:3]}")


def calibration(p: list, y: list) -> list:
    out = []
    for i in range(10):
        idx = [j for j, v in enumerate(p) if min(int(v * 10 + 1e-9), 9) == i]
        out.append({"bin": f"{i / 10:.1f}-{(i + 1) / 10:.1f}", "n": len(idx),
                    "mean_p": statistics.fmean(p[j] for j in idx) if idx else None,
                    "mean_realised": statistics.fmean(y[j] for j in idx) if idx else None})
    return out


def analyse(rows: dict, preds: dict, b: dict, truth: dict) -> dict:
    """``rows``: TRAIN context rows; ``preds``: {arm: {task id: p}}; ``b``: {stratum: B}; ``truth``: {task id: price}."""
    ids = sorted(rows)
    p = {a: [preds[a][t] for t in ids] for a in ARMS}
    p["B"] = [b[rows[t]["stratum"]] for t in ids]
    y = [truth[t] for t in ids]
    loss = {"kl": {a: [kl(yy, pp) for yy, pp in zip(y, v)] for a, v in p.items()},
            "brier": {a: [(pp - yy) ** 2 for yy, pp in zip(y, v)] for a, v in p.items()}}
    groups = {"all": range(len(ids))}
    for s in sorted({r["stratum"] for r in rows.values()}):
        groups[s] = [i for i, t in enumerate(ids) if rows[t]["stratum"] == s]
    out: dict = {"label": LABEL, "memory_contaminated_possible": True, "bootstrap": {"draws": N_BOOT, "seed": SEED,
                 "cluster": "event"}, "groups": {}}
    for name, idx in groups.items():
        events = [rows[ids[i]]["event"] for i in idx]
        g: dict = {"tasks": len(events), "events": len(set(events))}
        for metric, per in loss.items():
            diff = lambda one, two: cluster_bootstrap([per[one][i] - per[two][i] for i in idx], events,  # noqa: E731
                                                      n_boot=N_BOOT, seed=SEED)
            g[metric] = {"mean": {a: statistics.fmean(v[i] for i in idx) for a, v in per.items()},
                         "HP_minus_HP0": diff("HP", "HP0"), "HP_minus_B": diff("HP", "B"),
                         "HP0_minus_B": diff("HP0", "B")}
        out["groups"][name] = g
    out["calibration_all"] = {a: calibration(p[a], y) for a in ARMS}
    out["mean_realised"] = statistics.fmean(y)
    return out


def markdown(d: dict) -> str:
    ci = lambda c: f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"  # noqa: E731
    md = ["# Teacher forecasts against realised t+7, TRAIN only (Prompt 42)", "", f"**{d['label']}.**", "",
          "Loss against the realised price at as-of + 7 d; raw teacher p (no shrinkage); B is the stratum base rate of "
          "`b_fit.json`. Differences are first minus second (negative: the first has the lower loss), 95% CI from "
          f"{d['bootstrap']['draws']:,} event-clustered bootstrap draws, seed {d['bootstrap']['seed']}.", ""]
    for metric, title in (("kl", "KL (nats)"), ("brier", "Brier")):
        md += [f"## {title}", "", "| group | tasks | events | B | HP | HP0 | HP − HP0 | HP − B | HP0 − B |",
               "|---|---:|---:|---:|---:|---:|---|---|---|"]
        for name, g in d["groups"].items():
            m = g[metric]
            md.append(f"| {name} | {g['tasks']} | {g['events']} | {m['mean']['B']:.4f} | {m['mean']['HP']:.4f} | "
                      f"{m['mean']['HP0']:.4f} | {ci(m['HP_minus_HP0'])} | {ci(m['HP_minus_B'])} | "
                      f"{ci(m['HP0_minus_B'])} |")
        md.append("")
    md += [f"## Calibration, all TRAIN (mean realised price {d['mean_realised']:.4f})", "",
           "| p bin | HP n | HP mean p | HP mean realised | HP0 n | HP0 mean p | HP0 mean realised |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    for h, z in zip(d["calibration_all"]["HP"], d["calibration_all"]["HP0"]):
        md.append(f"| {h['bin']} | {h['n']} | {f(h['mean_p'])} | {f(h['mean_realised'])} | {z['n']} | "
                  f"{f(z['mean_p'])} | {f(z['mean_realised'])} |")
    return "\n".join(md) + "\n"


# ------------------------------------------------------------------ main
def db_hashes() -> dict:
    return {n: runner.sha256_file(WORK / n) for n in ("pm.db", "kalshi.db")}


def main() -> int:
    assert Path(implied.__file__).resolve().is_relative_to(ROOT)
    print("implied", implied.__file__)
    hashes = {}
    for path, prefix in SHA.items():
        got = runner.sha256_file(path).upper()
        if not got.startswith(prefix):
            sys.exit(f"{path}: SHA-256 {got} does not start with {prefix}")
        hashes[path.name] = got
    b = load(ROOT / "eval" / "signal_confirm" / "b_fit.json")["b"]
    teacher = load(RUNS / "contexts.json")["rows"]
    ctx = {s: load(DDATA / "runs" / "distill_data" / f"contexts_{s}.json")["rows"] for s in ("train", "tune")}
    mine = {s: {t: r for t, r in teacher.items() if r["split"] == s} for s in ctx}
    with open(DDATA / "runs" / "distill_data" / "dataset.jsonl", encoding="utf-8") as f:
        dataset = {r["task_id"]: r for r in map(json.loads, f)}
    cross = {"files_sha256": hashes, "contexts": {s: compare_split(mine[s], ctx[s], b) for s in ctx},
             "qwen_prompt": {s: compare_prompts(mine[s], dataset, b) for s in ctx}}
    print(json.dumps(cross, indent=1))

    # STEP 3: TRAIN only
    train = mine["train"]
    task_file = load(ROOT / "eval" / "kalshi_train" / "tasks_train.json")["tasks"]
    file_ids = set(task_file) if isinstance(task_file, dict) else {t["task_id"] for t in task_file}
    check_train_ids(train, set(ctx["train"]) & file_ids, set(mine["tune"]) | set(ctx["tune"]))
    if len(train) != 3621:
        sys.exit(f"{len(train)} TRAIN tasks, expected 3,621")
    exclusions.check_events((r["event"] for r in train.values()), "train describe: events")
    exclusions.check_rows(list(train.values()), "train describe: rows")
    preds = {}
    for arm in ARMS:
        recs = load(RUNS / f"forecasts_{arm}.json")["tasks"]
        preds[arm] = {t: recs[t]["p"] for t in train}

    before = db_hashes()
    print("DB before", before)
    implied.__path__.append(str(DDATA / "src" / "implied"))  # only for implied.distill, which this branch lacks
    from implied.data.kalshi_scorer import KalshiScorer
    from implied.data.kalshi_world import load_kalshi_world
    from implied.distill.build import RealisedT7Reader

    world = load_kalshi_world(str(WORK / "kalshi.db"), window=(min(r["as_of_date"] for r in train.values()),
                                                               "2026-08-31"))
    truth = RealisedT7Reader(world, KalshiScorer(str(WORK / "kalshi.db")))(train)
    mismatch = [t for t in train if abs(truth[t] - dataset[t]["target_p"]) > 1e-12]
    after = db_hashes()
    print("DB after", after)

    out = analyse(train, preds, b, truth)
    out["truth"] = {"reader": "implied.distill.build.RealisedT7Reader (distill-data worktree)",
                    "reader_sha256": runner.sha256_file(DDATA / "src" / "implied" / "distill" / "build.py"),
                    "tasks_read": len(truth), "split": "train only",
                    "differs_from_dataset_jsonl_target_p": len(mismatch)}
    out["contexts_cross_check"] = cross
    out["db_sha256"] = {"before": before, "after": after}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train_describe.json").write_bytes((json.dumps(out, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    (OUT / "train_describe.md").write_bytes(markdown(out).encode("utf-8"))
    print(markdown(out))
    print(json.dumps(out["truth"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
