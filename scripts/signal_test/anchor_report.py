"""Verify both completed anchor arms and report their frozen contrasts."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter

from implied.forecaster.gates import BOOT_SEED, N_BOOT
from implied.forecaster.reward import kl
from implied.forecaster.shrinkage import STRATA

from .anchor import (
    ARMS, ATTEMPT_LOG, ATTEMPTS, FROZEN_STATS, FROZEN_TASKS, MANIFEST, SCOPE,
    anchored_messages, attempt_metadata, freeze_commit, prepare_anchor, validate,
)
from .baselines import OUT, ROOT, check_db, ci, sha256
from .run_report import count_group, interval, loss

RESULTS = OUT / "run_qwen3_8b_anchor.json"
TASK_RESULTS = OUT / "per_task_qwen3_8b_anchor.csv"
DOC = ROOT / "docs" / "build" / "SIGNAL_ANCHOR_RESULT.md"
CONTRASTS = {
    "b_minus_a": ("B", "A"), "v_minus_a": ("V", "A"), "a0_minus_a": ("A0", "A"),
    "c_minus_a": ("C", "A"), "b_minus_a0": ("B", "A0"),
}
EVIDENCE_KEYS = ("b_minus_a", "v_minus_a", "a0_minus_a")
TASK_FIELDS = (
    "task_id", "target_id", "as_of", "event", "stratum", "n_clues",
    "p_base", "kl_base", "p_v12_clues", "kl_v12_clues", "p_M", "kl_M", "p_C", "kl_C",
)


def verify_log(jobs, frozen_rows, source):
    if len(jobs) != len(frozen_rows):
        raise ValueError("frozen predictions do not cover the full cohort")
    records = iter(source)
    rows = []
    counts = {arm: Counter() for arm in ARMS}
    for job, frozen in zip(jobs, frozen_rows):
        row = {"scope": SCOPE, **{key: frozen[key] for key in TASK_FIELDS}}
        for arm in ARMS:
            expected = attempt_metadata(job, arm, anchored_messages(job, arm))
            for attempt in range(1, ATTEMPTS + 1):
                line = next(records, None)
                if line is None:
                    raise ValueError(f"incomplete attempt log at {row['task_id']} {arm}")
                record = json.loads(line)
                if record["attempt"] != attempt or any(record[key] != value for key, value in expected.items()):
                    raise ValueError(f"wrong metadata for {row['task_id']} {arm} attempt {attempt}")
                counts[arm]["requests"] += 1
                if not record["valid"]:
                    counts[arm]["invalid_attempts"] += 1
                    if attempt < ATTEMPTS:
                        if "p" in record or "kl" in record or record["used_base_rate"]:
                            raise ValueError("nonterminal failure contains a prediction")
                        continue
                fallback = not record["valid"]
                p = float(row["p_base"]) if fallback else validate(record["raw_reply"])
                score = kl(job.truth, p)
                if p != record["p"] or fallback != record["used_base_rate"] or not math.isclose(
                    score, record["kl"], rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"score mismatch for {row['task_id']} {arm}")
                counts[arm]["scheduled"] += 1
                counts[arm]["persistent_failures"] += int(fallback)
                row.update({f"p_{arm}": p, f"kl_{arm}": score, f"status_{arm}": "base_rate" if fallback else "valid"})
                break
        rows.append(row)
    if next(records, None) is not None:
        raise ValueError("extra calls in the anchor attempt log")
    totals = sum(counts.values(), Counter())
    metrics = ("scheduled", "requests", "invalid_attempts", "persistent_failures")
    return rows, {
        **{key: totals[key] for key in metrics},
        "by_arm": {arm: {key: counts[arm][key] for key in metrics} for arm in ARMS},
        "failure_rate": totals["persistent_failures"] / totals["scheduled"],
    }


def summary(rows):
    events = [r["event"] for r in rows]
    n = len(rows)
    return {
        "tasks": n, "events": len(set(events)),
        "mean_kl": {arm: math.fsum(loss(r, arm) for r in rows) / n if n else None
                    for arm in ("B", "V", "M", "C", "A0", "A")},
        "contrasts": {key: ci([loss(r, lhs) - loss(r, rhs) for r in rows], events)
                      for key, (lhs, rhs) in CONTRASTS.items()},
    }


def reading(contrasts):
    if all(contrasts[key]["lo"] > 0 for key in EVIDENCE_KEYS):
        return "promising, run the Kalshi confirmation"
    if all(contrasts[key]["mean"] > 0 for key in EVIDENCE_KEYS):
        return "Partial"
    return "anchoring does not rescue the clue arm at 8B zero-shot"


def distribution(rows, arm):
    p = [float(r[f"p_{arm}"]) for r in rows]
    high, low = sum(x >= 0.9 for x in p), sum(x <= 0.1 for x in p)
    return {"n": len(p), "mean": math.fsum(p) / len(p), "at_or_above_0.9": high, "at_or_below_0.1": low,
            "share_at_or_above_0.9": high / len(p), "share_at_or_below_0.1": low / len(p)}


def analyses(rows):
    overall = summary(rows)
    return {
        "overall": overall, "reading": reading(overall["contrasts"]),
        "stratum": {s: summary([r for r in rows if r["stratum"] == s]) for s in STRATA},
        "clue_count": {s: summary([r for r in rows if count_group(r) == s]) for s in ("0", "1–5", "6–15", "16+")},
        "prediction_distribution": {arm: distribution(rows, arm) for arm in ("A", "C")},
    }


def contrast_table(contrasts):
    lines = ["| Contrast | Tasks | Events | Mean gain [95% CI], nats |", "|---|---:|---:|---:|"]
    for key, (lhs, rhs) in CONTRASTS.items():
        r = contrasts[key]
        lines.append(f"| KL({lhs}) − KL({rhs}) | {r['n']:,} | {r['clusters']} | {interval(r)} |")
    return "\n".join(lines)


def secondary_table(groups):
    lines = ["| Group | Tasks | Events | B | V | M | C | A0 | A | B−A [95% CI] | V−A [95% CI] | A0−A [95% CI] |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group, data in groups.items():
        means = [f"{x:.4f}" if x is not None else "—" for x in data["mean_kl"].values()]
        gains = [interval(data["contrasts"][key]) for key in EVIDENCE_KEYS]
        lines.append("| " + " | ".join([group, str(data["tasks"]), str(data["events"]), *means, *gains]) + " |")
    return "\n".join(lines)


def distribution_table(values):
    lines = ["| Arm | Tasks | Mean prediction | Share ≥0.9 | Share ≤0.1 |", "|---|---:|---:|---:|---:|"]
    for arm, p in values.items():
        lines.append(f"| {arm} | {p['n']:,} | {p['mean']:.4f} | {p['share_at_or_above_0.9']:.2%} | "
                     f"{p['share_at_or_below_0.1']:.2%} |")
    return "\n".join(lines)


def markdown(report):
    run, quality, overall = report["run"], report["failure"], report["overall"]
    arm_rows = "\n".join(
        f"| {arm} | {q['scheduled']:,} | {q['requests']:,} | {q['invalid_attempts']} | {q['persistent_failures']} |"
        for arm, q in quality["by_arm"].items()
    )
    return f"""{SCOPE}

# Base-rate-anchored clue test result

**Exploratory reading:** {report['reading']}.

Freeze commit `{run['freeze_commit']}`. Local `{run['model']}`, digest `{run['digest']}`, prompt `{run['prompt_version']}`. The original 1,237 train tasks across 189 events were reused, including zero-clue tasks. [Frozen anchor protocol](SIGNAL_ANCHOR_FREEZE.md) · [Frozen NO-GO](SIGNAL_TEST_RESULT.md)

## Contrasts

{contrast_table(overall['contrasts'])}

Positive gains favor the arm on the right. Paired 95% event-clustered percentile intervals use 2,000 draws, seed 0, and a task-weighted mean. B is the stratum base rate, V is v1.2 on CLUES, C is the original clue arm, A0 adds the base-rate anchor to question text, and A adds the same anchor to the original clue inputs.

## Failure rate and integrity

| Arm | Scheduled task-arms | Requests including retries | Invalid attempts | Persistent failures |
|---|---:|---:|---:|---:|
{arm_rows}

Persistent failure rate **{quality['failure_rate']:.2%}** ({quality['persistent_failures']}/{quality['scheduled']:,} scheduled task-arms). Persistent failures use the exact stratum base rate. Scoring rebuilt and checked each prompt hash and terminal loss. Runtime including preparation was {run['wall_seconds'] / 60:.1f} minutes. [Exclusive attempt log](../../runs/signal_test/run_qwen3_8b_anchor_attempts.jsonl)

`pm.db` SHA-256 matched `{run['pm_db_sha256']['before'].upper()}` before and after forecasting and scoring. The database was opened by full path in SQLite read-only mode. [Machine-readable results](../../eval/signal_test/run_qwen3_8b_anchor.json) · [Per-task results](../../eval/signal_test/per_task_qwen3_8b_anchor.csv)

## Descriptive results

Arm columns report mean KL in nats. M is the text-only arm. The machine-readable report also records all five paired intervals in each group.

### Original stratum

{secondary_table(report['stratum'])}

### Clue count

{secondary_table(report['clue_count'])}

## Prediction distribution

{distribution_table(report['prediction_distribution'])}

Shares include scored base-rate fallbacks. Extreme-frequency changes describe the predictions. They do not by themselves establish calibration.

## Interpretation

B's base rates were fitted on train data that includes these tasks, so A and B both use an in-sample anchor. The result is exploratory for the pinned checkpoint on this retrospective train cohort. A separately pre-registered confirmation on fresh Kalshi events would remove the training overlap.
"""


def main():
    print(SCOPE, flush=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["freeze_commit"] != freeze_commit() or manifest["attempt_log_sha256"] != sha256(ATTEMPT_LOG):
        raise ValueError("anchor manifest differs from the frozen protocol or attempt log")
    if (sha256(FROZEN_TASKS), sha256(FROZEN_STATS)) != (
        manifest["frozen_per_task_sha256"], manifest["frozen_stats_sha256"]
    ):
        raise ValueError("frozen inputs changed after the anchor run")
    for path in (RESULTS, TASK_RESULTS, DOC):
        if path.exists():
            raise FileExistsError(path)
    before = check_db("before anchor scoring")
    try:
        jobs, frozen_rows = prepare_anchor()
        with ATTEMPT_LOG.open(encoding="utf-8") as source:
            rows, quality = verify_log(jobs, frozen_rows, source)
        if (quality["scheduled"], quality["requests"]) != (manifest["model_arms"], manifest["requests"]):
            raise ValueError("manifest totals disagree with the replayed attempt log")
        report = {"scope": SCOPE, **analyses(rows), "failure": quality, "run": manifest}
    finally:
        after = check_db("after anchor scoring")
    report.update({
        "bootstrap": {"draws": N_BOOT, "seed": BOOT_SEED, "cluster": "event"},
        "scoring_pm_db_sha256": {"before": before, "after": after},
        "per_task_file": TASK_RESULTS.name,
    })
    document = markdown(report)
    with TASK_RESULTS.open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report["per_task_sha256"] = sha256(TASK_RESULTS)
    with RESULTS.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with DOC.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(document)
    print(report["reading"], flush=True)


if __name__ == "__main__":
    main()
