"""Verify, score and report the completed frozen Qwen clue experiment."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from implied.forecaster.gates import BOOT_SEED, N_BOOT
from implied.forecaster.reward import kl
from implied.forecaster.shrinkage import STRATA

from .baselines import OUT, ROOT, SEED, check_db, ci, sha256
from .full_run import (
    ATTEMPT_LOG, ATTEMPTS, CUTOFF, DIGEST, MANIFEST, MODEL, OPTIONS, PROMPT_VERSION,
    freeze_commit, messages_for, prepare, prompt_hash, prompts, validate,
)

CONTRASTS = {
    "delta_v": ("V", "C"), "delta_b": ("B", "C"), "m_minus_c": ("M", "C"),
    "s_minus_c": ("S", "C"), "b_minus_m": ("B", "M"),
}
MEMORY_MARGIN = 0.05
BASELINE_LOSSES = {"Full": "kl_v12_full", "V": "kl_v12_clues", "B": "kl_base"}
MODEL_ARMS = ("M", "C", "S")
RESULTS = OUT / "run_qwen3_8b.json"
TASK_RESULTS = OUT / "per_task_qwen3_8b.csv"
DOC = ROOT / "docs" / "build" / "SIGNAL_TEST_RESULT.md"


def verify_log(jobs, source):
    """Recreate every request from the frozen cohort and verify its scored terminal attempt."""
    records = iter(source)
    rng = np.random.default_rng(SEED)
    rows = []
    failures = {arm: Counter() for arm in MODEL_ARMS}
    unchanged = 0
    for job in jobs:
        row = job.row.copy()
        user_prompts = dict(prompts(job, rng))
        unchanged += "S" in user_prompts and user_prompts["S"] == user_prompts["C"]
        for arm, prompt in user_prompts.items():
            expected = {
                "task_id": row["task_id"], "as_of": row["as_of"], "arm": arm, "model": MODEL,
                "digest": DIGEST, "prompt_version": PROMPT_VERSION, "seed": SEED,
                "temperature": OPTIONS["temperature"], "thinking": False,
                "prompt_sha256": prompt_hash(messages_for(prompt)),
            }
            for attempt in range(1, ATTEMPTS + 1):
                line = next(records, None)
                if line is None:
                    raise ValueError(f"incomplete attempt log at {row['task_id']} {arm}")
                rec = json.loads(line)
                if rec["attempt"] != attempt or any(rec[key] != value for key, value in expected.items()):
                    raise ValueError(f"wrong log metadata for {row['task_id']} {arm} attempt {attempt}")
                failures[arm]["requests"] += 1
                if rec["valid"]:
                    p = validate(rec["raw_reply"])
                    fallback = False
                else:
                    failures[arm]["invalid_attempts"] += 1
                    if attempt < ATTEMPTS:
                        if "p" in rec or "kl" in rec or rec["used_base_rate"]:
                            raise ValueError("nonterminal failure contains a prediction")
                        continue
                    fallback = True
                    p = float(row["p_base"])
                if rec["p"] != p or rec["used_base_rate"] != fallback or not math.isclose(
                    rec["kl"], kl(job.truth, p), rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"score mismatch for {row['task_id']} {arm}")
                failures[arm]["scheduled"] += 1
                failures[arm]["persistent_failures"] += int(fallback)
                row.update({f"p_{arm}": p, f"kl_{arm}": kl(job.truth, p),
                            f"status_{arm}": "base_rate" if fallback else "valid"})
                break
        if "S" not in user_prompts:
            row.update(p_S=row["p_C"], kl_S=row["kl_C"], status_S=f"reused_C_{row['status_C']}")
        rows.append(row)
    if next(records, None) is not None:
        raise ValueError("extra calls in the attempt log")
    metrics = ("scheduled", "requests", "invalid_attempts", "persistent_failures")
    by_arm = {arm: {key: counts[key] for key in metrics} for arm, counts in failures.items()}
    totals = sum(failures.values(), Counter())
    return rows, {
        "by_arm": by_arm, "scheduled": totals["scheduled"], "requests": totals["requests"],
        "invalid_attempts": totals["invalid_attempts"], "persistent_failures": totals["persistent_failures"],
        "shuffled_inputs_unchanged": unchanged,
        "failure_rate": totals["persistent_failures"] / totals["scheduled"],
    }


def loss(row, arm):
    return float(row[BASELINE_LOSSES.get(arm, f"kl_{arm}")])


def contrasts(rows, *, complete_only=False):
    out = {}
    for key, (lhs, rhs) in CONTRASTS.items():
        subset = [r for r in rows if key != "s_minus_c" or int(r["n_clues"]) >= 2]
        if complete_only:
            models = [arm for arm in (lhs, rhs) if arm in MODEL_ARMS]
            subset = [r for r in subset if all(r[f"status_{arm}"] == "valid" for arm in models)]
        out[key] = ci([loss(r, lhs) - loss(r, rhs) for r in subset], [r["event"] for r in subset])
    return out


def strength_group(row):
    strengths = [strength for _, strength in json.loads(row["clues"])]
    if not strengths:
        return "No clues"
    mean = math.fsum(strengths) / len(strengths)
    if mean < 0.25:
        return "<0.25"
    if mean < 0.50:
        return "0.25–<0.50"
    return "≥0.50"


def count_group(row):
    n = int(row["n_clues"])
    if n == 0:
        return "0"
    if n <= 5:
        return "1–5"
    if n <= 15:
        return "6–15"
    return "16+"


def secondary_group(rows):
    return {
        "tasks": len(rows), "events": len({r["event"] for r in rows}),
        "mean_kl": {arm: float(np.mean([loss(r, arm) for r in rows])) if rows else None
                    for arm in ("Full", "V", "B", "M", "C", "S")},
        "contrasts": contrasts(rows),
    }


def analyses(rows, jobs):
    overall = secondary_group(rows)
    primary = overall["contrasts"]
    memory = primary["b_minus_m"]
    review = []
    questions = {job.row["task_id"]: job.question for job in jobs}
    for row in sorted(rows, key=lambda r: (loss(r, "M") - loss(r, "B"), r["task_id"]))[:20]:
        review.append({
            "task_id": row["task_id"], "as_of": row["as_of"], "question": questions[row["task_id"]],
            "event": row["event"], "stratum": row["stratum"], "p_M": row["p_M"], "p_B": float(row["p_base"]),
            "kl_M": loss(row, "M"), "kl_B": loss(row, "B"), "b_minus_m": loss(row, "B") - loss(row, "M"),
        })
    return {
        "cohort": {
            "as_of_on_or_after": CUTOFF, "tasks": len(rows), "events": len({r["event"] for r in rows}),
            "targets": len({r["target_id"] for r in rows}), "zero_clues": sum(r["n_clues"] == "0" for r in rows),
            "one_clue": sum(r["n_clues"] == "1" for r in rows), "shuffle_tasks": primary["s_minus_c"]["n"],
            "sports_tasks": 0, "smoke_tasks_included": 5,
        },
        "overall": overall,
        "decision": "GO" if all(primary[k]["lo"] > 0 for k in ("delta_v", "delta_b")) else "NO-GO",
        "complete_pairs": contrasts(rows, complete_only=True),
        "memory_screen": {"flagged": memory["mean"] >= MEMORY_MARGIN and memory["lo"] > 0,
                          "threshold": MEMORY_MARGIN, "gain_b_minus_m": memory, "review": review},
        "secondary": {
            "stratum": {s: secondary_group([r for r in rows if r["stratum"] == s]) for s in STRATA},
            "clue_count": {s: secondary_group([r for r in rows if count_group(r) == s])
                           for s in ("0", "1–5", "6–15", "16+")},
            "mean_strength": {s: secondary_group([r for r in rows if strength_group(r) == s])
                              for s in ("No clues", "<0.25", "0.25–<0.50", "≥0.50")},
        },
    }


def interval(r):
    return f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]" if r["n"] else "—"


def secondary_table(groups):
    table = [
        "| Group | Tasks | Events | Full v1.2 | V | B | M | C | S | Δ_V [95% CI] | Δ_B [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, g in groups.items():
        means = [f"{val:.4f}" if val is not None else "—" for val in g["mean_kl"].values()]
        cells = [name, str(g["tasks"]), str(g["events"]), *means,
                 interval(g["contrasts"]["delta_v"]), interval(g["contrasts"]["delta_b"])]
        table.append("| " + " | ".join(cells) + " |")
    return "\n".join(table)


def contrast_table(results, keys):
    names = {
        "delta_v": "Δ_V = KL(V) − KL(C)", "delta_b": "Δ_B = KL(B) − KL(C)",
        "m_minus_c": "KL(M) − KL(C)", "s_minus_c": "KL(S) − KL(C), ≥2 clues",
        "b_minus_m": "KL(B) − KL(M)",
    }
    rows = ["| Contrast | Tasks | Events | Mean gain [95% CI], nats |", "|---|---:|---:|---:|"]
    for key in keys:
        r = results[key]
        rows.append(f"| {names[key]} | {r['n']:,} | {r['clusters']} | {interval(r)} |")
    return "\n".join(rows)


def markdown(report):
    cohort, run, quality = report["cohort"], report["run"], report["failure"]
    overall = report["overall"]["contrasts"]
    decision = report["decision"]
    reasons = {
        "GO": "Both primary lower bounds exceeded zero. Advance the clue arm for separate evaluation.",
        "NO-GO": "The two primary lower bounds did not both exceed zero. The frozen rule points to the text-prior route.",
    }
    arm_rows = "\n".join(
        f"| {arm} | {q['scheduled']:,} | {q['requests']:,} | {q['invalid_attempts']:,} | {q['persistent_failures']:,} |"
        for arm, q in quality["by_arm"].items()
    )
    memory = report["memory_screen"]
    flag = "flagged" if memory["flagged"] else "clear at the prespecified threshold"
    review = []
    for r in memory["review"]:
        question = " ".join(r["question"].split()).replace("|", "\\|")
        review.append(f"| `{r['task_id']}` | {question} | {r['p_M']:.3f} | {r['p_B']:.3f} | {r['b_minus_m']:+.4f} |")
    review_table = "\n".join(review)
    return f"""# Clue-only Qwen3-8B signal test result

## Primary result (implemented)

**{decision}.** {reasons[decision]}

Freeze commit `{run['freeze_commit']}`. Local `{run['model']}`, digest `{run['digest']}`, prompt `{run['prompt_version']}`. See the [frozen protocol](SIGNAL_TEST_FREEZE.md).

{contrast_table(overall, ('delta_v', 'delta_b'))}

Positive gains favor C in both primary comparisons. The paired 95% percentile intervals resample events with replacement (2,000 draws, seed 0) and take a task-weighted mean. Both lower bounds must exceed zero under the frozen intersection-union rule.

## Cohort and run integrity (implemented)

The inclusive D-32 boundary of **2026-01-01** includes **{cohort['tasks']:,} tasks**, **{cohort['events']} events**, {cohort['targets']} targets and 0% sports. The design estimate of 1,234 omitted the three January 1 tasks. All five smoke tasks remain. There are {cohort['zero_clues']} tasks with zero clues and {cohort['one_clue']} with one. S made calls on {cohort['shuffle_tasks']:,} tasks and reused C on the remaining {cohort['zero_clues'] + cohort['one_clue']}. Within-task permutation preserved the full C prompt on {quality['shuffled_inputs_unchanged']} eligible tasks, including when equal prices made swaps invisible. These tasks remain in the shuffled-control contrast.

| Arm | Scheduled task-arms | Requests including retries | Invalid attempts | Persistent failures |
|---|---:|---:|---:|---:|
{arm_rows}

Persistent failure rate **{quality['failure_rate']:.2%}** ({quality['persistent_failures']}/{quality['scheduled']:,} scheduled task-arms). Persistent failures use the stratum base rate. Scoring rebuilt the prompt hashes and verified the final probabilities and losses. The run took {run['wall_seconds'] / 60:.1f} minutes including preparation. [Local attempt log](../../runs/signal_test/run_qwen3_8b_attempts.jsonl)

The before and after `pm.db` SHA-256 matched `{run['pm_db_sha256']['before'].upper()}` for the run and scoring. The database was opened read-only by full path. [Run and analyses](../../eval/signal_test/run_qwen3_8b.json) · [Per-task losses](../../eval/signal_test/per_task_qwen3_8b.csv)

## Attribution (implemented)

{contrast_table(overall, ('m_minus_c', 's_minus_c', 'b_minus_m'))}

Positive values favor C over M or S in the first two rows and M over B in the last row. C versus M measures the contribution of the supplied clue bundle. C versus S measures the contribution of correctly pairing prices with the same questions and strengths. These comparisons carry no GO weight.

## Memory screen (implemented)

The screen was **{flag}**. The paired B minus M gain was {interval(overall['b_minus_m'])} nats. The screen requires a mean gain of at least +0.0500 with a positive lower bound. All as-of dates followed the release of the pinned Qwen3-8B weights. The 20 largest task-level M gains are below for a human check of already-determined questions and wording that might reveal outcomes.

### Top 20 M-over-B tasks

| Task ID | Question | p(M) | p(B) | KL(B) − KL(M) |
|---|---|---:|---:|---:|
{review_table}

## Secondary analyses (implemented)

The six arm columns report mean KL in nats. Full v1.2 uses the unfiltered context. S includes C reuse for tasks with fewer than two clues. The machine-readable results also contain the three paired attribution intervals per group.

### Original stratum

{secondary_table(report['secondary']['stratum'])}

### Clue count

{secondary_table(report['secondary']['clue_count'])}

### Mean clue strength

{secondary_table(report['secondary']['mean_strength'])}

## Complete-pairs sensitivity (implemented)

Each contrast uses only tasks for which the model arms involved returned valid replies after at most one retry. The primary and attribution tables above retain the frozen base-rate fallback.

{contrast_table(report['complete_pairs'], CONTRASTS)}

## Interpretation

**Implemented.** The experiment estimates retrospective seven-day target-price reconstruction on the eligible D-32 train tasks for the pinned local checkpoint. The paired intervals describe uncertainty from event-cluster resampling within this cohort. A memory-screen flag would identify cases for human review. Market text can contain as-of facts that make a question easy, and the screen by itself cannot distinguish legitimate priors from answer-revealing wording.

**Proposed.** Review the memory-screen cases and audit retained clue pairs for residual answer keys. Claims about live or held-out performance, outcome forecasting, other models or trading value require separate evidence. The original TF-IDF index uses full-snapshot metadata statistics, the frozen baselines use a train-fitted stratum prior, and the benchmark scores market prices on a retrospective train cohort.
"""


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["freeze_commit"] != freeze_commit() or sha256(ATTEMPT_LOG) != manifest["attempt_log_sha256"]:
        raise ValueError("run manifest does not match the frozen revision or attempt log")
    before = check_db("before full-run scoring")
    try:
        jobs = prepare()
        with ATTEMPT_LOG.open(encoding="utf-8") as source:
            rows, quality = verify_log(jobs, source)
        if (quality["scheduled"], quality["requests"]) != (manifest["model_arms"], manifest["requests"]):
            raise ValueError("reported run totals disagree with the verified attempts")
        report = analyses(rows, jobs)
    finally:
        after = check_db("after full-run scoring")
    report.update({
        "run": manifest, "failure": quality, "bootstrap": {"draws": N_BOOT, "seed": BOOT_SEED, "cluster": "event"},
        "scoring_pm_db_sha256": {"before": before, "after": after},
    })
    with TASK_RESULTS.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report["source_per_task_sha256"] = sha256(OUT / "per_task.csv")
    report["per_task_file"] = TASK_RESULTS.name
    report["per_task_sha256"] = sha256(TASK_RESULTS)
    RESULTS.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    DOC.write_text(markdown(report), encoding="utf-8", newline="\n")
    print(f"{report['decision']} on {len(rows):,} tasks. Score report in {Path(DOC).relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
