"""Score the completed paired thinking run without making any model calls."""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime

import numpy as np

from implied.forecaster.gates import BOOT_SEED, N_BOOT
from implied.forecaster.reward import kl
from implied.forecaster.shrinkage import STRATA, shrink_prob
from spikes.mc.mc_common import event_folds, kl_vec

from .baselines import OUT, ROOT, SEED, check_db, ci, sha256
from .run_report import count_group, interval, loss
from .run_think import frozen_config, replay, schedule, timing_budget
from .think_common import ATTEMPT_LOG, DONE, SCOPE, TIMING, cohort_jobs

RESULTS = OUT / "run_qwen3_8b_think.json"
PER_TASK = OUT / "per_task_qwen3_8b_think.csv"
DOC = ROOT / "docs" / "build" / "SIGNAL_THINK_RESULT.md"
FIELDS = (
    "task_id", "target_id", "as_of", "event", "stratum", "n_clues", "p_base", "kl_base",
    "p_v12_clues", "kl_v12_clues", "p_C", "kl_C", "p_A", "kl_A", "p_A0", "kl_A0",
)
RAW = {"b_minus_p": ("B", "P"), "v_minus_p": ("V", "P"), "p0_minus_p": ("P0", "P"), "a_minus_p": ("A", "P")}
T_RAW = {"t_minus_p": ("T", "P"), "b_minus_t": ("B", "T")}
SHRUNK = {"b_minus_shrunk_p": ("B", "shrunk_P"), "shrunk_p0_minus_shrunk_p": ("shrunk_P0", "shrunk_P")}
MOVE = 0.02


def paired(rows, definitions):
    events = [r["event"] for r in rows]
    return {key: ci([loss(r, lhs) - loss(r, rhs) for r in rows], events) for key, (lhs, rhs) in definitions.items()}


def cross_fit(rows, truth, folds):
    """Fit P and P0 separately and emit held-out predictions only."""
    events = np.array([r["event"] for r in rows])
    base = np.array([float(r["p_base"]) for r in rows])
    grid = np.arange(101) / 100
    fit = {arm: [] for arm in ("P", "P0")}
    for arm in fit:
        p = np.array([r[f"p_{arm}"] for r in rows])
        for fold in range(5):
            test = folds == fold
            train = ~test
            if not test.any() or set(events[test]) & set(events[train]):
                raise ValueError("empty fold or an event spans training and scoring")
            candidates = shrink_prob(p[train], base[train], grid[:, None], "logit")
            candidates[0] = base[train]
            candidates[-1] = p[train]
            candidates[:, p[train] == base[train]] = base[train][p[train] == base[train]]
            grid_losses = kl_vec(truth[train], candidates).mean(axis=1)
            lam = float(grid[int(np.argmin(grid_losses))])
            if lam == 0:
                held_out = base[test]
            elif lam == 1:
                held_out = p[test]
            else:
                held_out = np.where(p[test] == base[test], base[test], shrink_prob(p[test], base[test], lam, "logit"))
            for index, prediction in zip(np.flatnonzero(test), held_out):
                rows[index].update({"fold": fold, f"p_shrunk_{arm}": float(prediction),
                                    f"kl_shrunk_{arm}": kl(float(truth[index]), float(prediction))})
            fit[arm].append({
                "fold": fold, "lambda": lam, "train_tasks": int(train.sum()), "test_tasks": int(test.sum()),
                "train_events": len(set(events[train])), "test_events": len(set(events[test])),
            })
    return {"lambda_by_fold": fit, "contrasts": paired(rows, SHRUNK)}


def movement(rows, truth, arm):
    p = np.array([r[f"p_{arm}"] for r in rows])
    b = np.array([float(r["p_base"]) for r in rows])
    move = p - b
    selected = np.abs(move) >= MOVE - 1e-12
    correct = np.sign(move) == np.sign(truth - b)
    direction = ci(correct[selected], [r["event"] for r, use in zip(rows, selected) if use])
    return {
        "n": len(rows), "mean_p": float(p.mean()), "mean_absolute_move": float(np.abs(move).mean()),
        "moved": int(selected.sum()), "share_moved": float(selected.mean()),
        "share_at_or_above_0.9": float((p >= 0.9).mean()), "share_at_or_below_0.1": float((p <= 0.1).mean()),
        "direction": direction, "correct_on_moved": int((correct & selected).sum()),
    }


def select_examples(jobs, rows, p_entries):
    selected = {"correct": [], "wrong": []}
    entries = {r["task_id"]: r for r in p_entries}
    for job, row in zip(jobs, rows):
        b, p = float(row["p_base"]), row["p_P"]
        delta = p - b
        if abs(delta) < 1e-12:
            continue
        key = "correct" if np.sign(delta) == np.sign(job.truth - b) else "wrong"
        selected[key].append({
            "task_id": row["task_id"], "question": job.question, "as_of": row["as_of"], "base": b,
            "p_P": p, "truth": job.truth, "move": delta, "thinking": entries[row["task_id"]]["thinking"],
        })
    return {key: sorted(group, key=lambda r: (-abs(r["move"]), r["task_id"]))[:5] for key, group in selected.items()}


def exploratory(raw, shrink, direction):
    if (all(shrink[k]["lo"] > 0 for k in SHRUNK)
            or all(raw[k]["lo"] > 0 for k in ("b_minus_p", "p0_minus_p"))):
        return "promising: plan a fresh-event confirmation"
    if direction["lo"] is not None and direction["lo"] > 0.5:
        return "Directional only"
    return "no usable clue signal at 8B even with reasoning; next: Haiku 5.5 (option 2)"


def describe(rows, arms, definitions):
    return {
        "tasks": len(rows), "events": len({r["event"] for r in rows}),
        "mean_kl": {arm: math.fsum(loss(r, arm) for r in rows) / len(rows) if rows else None for arm in arms},
        "raw_contrasts": paired(rows, definitions), "shrink_contrasts": paired(rows, SHRUNK),
    }


def analyses(jobs, state, arms):
    definitions = {**RAW, **(T_RAW if "T" in arms else {})}
    loss_arms = ("B", "V", "C", "A", "A0", *arms, "shrunk_P", "shrunk_P0")
    terminal = {(r["task_id"], r["arm"]): r for r in state.finished}
    rows = []
    for job in jobs:
        row = {"scope": SCOPE, **{k: job.row[k] for k in FIELDS}}
        for arm in arms:
            entry = terminal[row["task_id"], arm]
            row.update({f"p_{arm}": entry["p"], f"kl_{arm}": kl(job.truth, entry["p"]),
                        f"status_{arm}": "valid" if entry["valid"] else "base_rate"})
        rows.append(row)
    truth = np.array([job.truth for job in jobs])
    folds = event_folds([r["event"] for r in rows], k=5, seed=SEED)
    rescue = cross_fit(rows, truth, folds)
    diagnostics = {arm: movement(rows, truth, arm) for arm in arms}
    raw = paired(rows, definitions)
    stats = {
        "scope": SCOPE, "reading": exploratory(raw, rescue["contrasts"], diagnostics["P"]["direction"]),
        "overall": describe(rows, loss_arms, definitions), "shrink_rescue": rescue, "direction": diagnostics,
        "stratum": {s: describe([r for r in rows if r["stratum"] == s], loss_arms, definitions) for s in STRATA},
        "clue_count": {s: describe([r for r in rows if count_group(r) == s], loss_arms, definitions)
                       for s in ("0", "1–5", "6–15", "16+")},
        "traces": select_examples(jobs, rows, [r for r in state.finished if r["arm"] == "P"]),
        "failures": {
            "scheduled": len(state.finished), "requests": state.requests, "invalid_attempts": state.invalid_attempts,
            "persistent_failures": state.failures, "rate": state.failures / len(state.finished),
            "by_arm": {arm: failure_counts([r for r in state.finished if r["arm"] == arm]) for arm in arms},
        },
    }
    return rows, stats


def failure_counts(entries):
    return {
        "scheduled": len(entries), "requests": sum(r["attempt"] for r in entries),
        "invalid_attempts": sum(r["attempt"] - int(r["valid"]) for r in entries),
        "persistent_failures": sum(not r["valid"] for r in entries),
    }


def contrast_table(results, definitions):
    names = {"shrunk_P": "shrunk P", "shrunk_P0": "shrunk P0"}
    lines = ["| Contrast | Tasks | Events | Mean gain [95% CI], nats |", "|---|---:|---:|---:|"]
    for key, (lhs, rhs) in definitions.items():
        r = results[key]
        lines.append(f"| KL({names.get(lhs, lhs)}) − KL({names.get(rhs, rhs)}) "
                     f"| {r['n']:,} | {r['clusters']} | {interval(r)} |")
    return "\n".join(lines)


def descriptive_table(groups, arms):
    cells = ["Group", "Tasks", "Events", *arms, "B−P [95% CI]", "B−shrunk P [95% CI]"]
    lines = ["| " + " | ".join(cells) + " |", "|" + "---|" + "---:|" * (len(cells) - 1)]
    for name, group in groups.items():
        means = [f"{group['mean_kl'][a]:.4f}" if group["mean_kl"][a] is not None else "—" for a in arms]
        gains = [interval(group["raw_contrasts"]["b_minus_p"]), interval(group["shrink_contrasts"]["b_minus_shrunk_p"])]
        lines.append("| " + " | ".join([name, str(group["tasks"]), str(group["events"]), *means, *gains]) + " |")
    return "\n".join(lines)


def diagnostic_table(values):
    lines = ["| Arm | Moved by ≥0.02 | Direction correct [95% CI], moved only | Mean prediction | Mean absolute move "
             "| Share ≥0.9 | Share ≤0.1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, item in values.items():
        d = item["direction"]
        fraction = f"{d['mean']:.1%} [{d['lo']:.1%}, {d['hi']:.1%}]" if d["n"] else "—"
        lines.append(f"| {arm} | {item['moved']:,}/{item['n']:,} ({item['share_moved']:.1%}) | {fraction} "
                     f"| {item['mean_p']:.4f} | {item['mean_absolute_move']:.4f} "
                     f"| {item['share_at_or_above_0.9']:.2%} | {item['share_at_or_below_0.1']:.2%} |")
    return "\n".join(lines)


def trace_sections(examples):
    blocks = []
    for outcome, group in examples.items():
        blocks.append(f"### Largest {outcome} moves ({len(group)})")
        for r in group:
            body = r["thinking"] or "(The reply contained no separate thinking text.)"
            count = max((len(m) for m in re.findall(r"`+", body)), default=0)
            fence = "`" * max(3, count + 1)
            blocks.append(f"**{r['question']}**\n\n"
                          f"`{r['task_id']}` · B {r['base']:.4f} · P {r['p_P']:.4f} · "
                          f"truth {r['truth']:.4f} · move {r['move']:+.4f}\n\n{fence}text\n{body}\n{fence}")
    return "\n\n".join(blocks)


def markdown(report):
    run, timing, budget = report["run"], report["timing_probe"], report["timing_budget"]
    period = datetime.fromisoformat(run["finished_utc"]) - datetime.fromisoformat(run["started_utc"])
    arms = run["config"]["arms"]
    definitions = {**RAW, **(T_RAW if "T" in arms else {})}
    failure = report["failures"]
    fail_rows = "\n".join(f"| {arm} | {r['scheduled']:,} | {r['requests']:,} | {r['invalid_attempts']:,} | "
                          f"{r['persistent_failures']:,} |" for arm, r in failure["by_arm"].items())
    fits = report["shrink_rescue"]["lambda_by_fold"]
    fold_rows = "\n".join(f"| {p['fold'] + 1} | {p['train_tasks']} / {p['train_events']} | "
                          f"{p['test_tasks']} / {p['test_events']} | {p['lambda']:.2f} | {p0['lambda']:.2f} |"
                          for p, p0 in zip(fits["P"], fits["P0"]))
    display_arms = ("B", "V", "C", "A", "A0", *arms, "shrunk_P", "shrunk_P0")
    return f"""{SCOPE}

# Qwen3-8B thinking clue test result

**Exploratory reading:** {report['reading']}.

Freeze commit `{run['config']['freeze_commit']}`. On {run['tasks']:,} train tasks from {report['overall']['events']} events, the executed arms were {', '.join(arms)}. The cap was {budget['token_cap']:,} combined thinking and output tokens. The pre-cohort ten-call timing probe averaged {math.fsum(r['seconds'] for r in timing['probe_calls']) / 10:.2f} seconds and {math.fsum(r['thinking_tokens'] for r in timing['probe_calls']) / 10:.1f} re-tokenized thinking tokens. Elapsed cohort time was {period.total_seconds() / 3600:.2f} hours, with {run['model_wall_seconds'] / 3600:.2f} hours inside timed requests. [Frozen protocol and timing](SIGNAL_THINK_FREEZE.md)

## Failure rate

| Arm | Scheduled task-arms | Requests | Invalid attempts | Persistent failures |
|---|---:|---:|---:|---:|
{fail_rows}

Persistent failure rate **{failure['rate']:.2%}** ({failure['persistent_failures']:,}/{failure['scheduled']:,}). Persistent failures use the exact task base rate. [Local attempt log](../../runs/signal_test/run_qwen3_8b_think_attempts.jsonl)

## Raw contrasts

{contrast_table(report['overall']['raw_contrasts'], definitions)}

Positive gains favor the right-hand arm. All confidence intervals resample whole events with 2,000 draws, seed 0, and use task-weighted means.

## Cross-fitted shrink rescue

{contrast_table(report['shrink_rescue']['contrasts'], SHRUNK)}

| Fold | Fit tasks / events | Held-out tasks / events | λ for P | λ for P0 |
|---:|---:|---:|---:|---:|
{fold_rows}

## Direction and prediction distribution

{diagnostic_table(report['direction'])}

Direction counts sign agreement with `truth − B` only when the forecast moves at least 0.02 from B. Persistent failures are included in distribution summaries at their fallback values.

## Descriptive results

Mean KL is in nats. The machine-readable report has the additional paired intervals by group.

### Original stratum

{descriptive_table(report['stratum'], display_arms)}

### Clue count

{descriptive_table(report['clue_count'], display_arms)}

## Example P thinking traces

Traces are replies from the pinned local checkpoint on these historical market questions. Ranking uses the largest absolute moves within the direction-match and direction-mismatch groups.

{trace_sections(report['traces'])}

## Integrity and interpretation

The `pm.db` SHA-256 matched `{run['pm_db_sha256']['before'].upper()}` before and after forecasting and scoring. B's rates are in-sample. The λ estimates use held-out events within this train cohort, while the shrink rescue was designed post-hoc. Any positive finding needs fresh-event confirmation. [Machine-readable results](../../eval/signal_test/run_qwen3_8b_think.json) · [Per-task losses](../../eval/signal_test/per_task_qwen3_8b_think.csv)
"""


def main():
    print(SCOPE, flush=True)
    if not DONE.is_file():
        raise SystemExit(f"Waiting for the worker to complete: {DONE}")
    run = json.loads(DONE.read_text(encoding="utf-8"))
    config = frozen_config()
    if run["config"] != config or sha256(ATTEMPT_LOG) != run["attempt_log_sha256"]:
        raise ValueError("completion record disagrees with the frozen protocol or attempt log")
    for path in (RESULTS, PER_TASK, DOC):
        if path.exists():
            raise FileExistsError(path)
    before = check_db("before thinking score")
    try:
        jobs = cohort_jobs()
        plan = schedule(jobs, config["arms"])
        state = replay(plan, config)
        if (len(state.finished) != len(plan) or state.pending or
                (state.requests, state.failures, state.invalid_attempts) !=
                (run["calls"], run["failures"], run["invalid_attempts"])):
            raise ValueError("the completion record and all paired attempts must agree")
        rows, report = analyses(jobs, state, config["arms"])
    finally:
        after = check_db("after thinking score")
    timing = json.loads(TIMING.read_text(encoding="utf-8"))
    report.update(run=run, timing_probe=timing, timing_budget=timing_budget(timing),
                  bootstrap={"draws": N_BOOT, "seed": BOOT_SEED, "cluster": "event"},
                  scoring_pm_db_sha256={"before": before, "after": after})
    document = markdown(report)
    with PER_TASK.open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report.update(per_task_file=PER_TASK.name, per_task_sha256=sha256(PER_TASK))
    with RESULTS.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with DOC.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(document)
    print(report["reading"], flush=True)


if __name__ == "__main__":
    main()
