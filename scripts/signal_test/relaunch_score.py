"""Score only verified completed relaunches, using the frozen train truth."""

from __future__ import annotations

import csv
import json
import math
import re

import numpy as np

from implied.forecaster.reward import kl
from implied.forecaster.shrinkage import STRATA
from spikes.mc.mc_common import event_folds

from . import run_haiku as h
from . import run_think_v3b as q
from .baselines import OUT, ROOT, SEED, check_db, ci, sha256
from .run_report import count_group, interval
from .run_think import schedule
from .score_think import FIELDS, RAW, SHRUNK, cross_fit, exploratory, movement, paired, trace_sections
from .think_common import SCOPE, cohort_jobs

HAIKU_RAW = {k: v for k, v in RAW.items() if k != "a_minus_p"}


def done_record(worker, evidence_path, evidence_key):
    if not worker.DONE.is_file():
        raise SystemExit(f"Waiting for completion marker: {worker.DONE}")
    done = json.loads(worker.DONE.read_text(encoding="utf-8"))
    if (done["config"] != worker.config() or done["attempts_sha256"] != sha256(worker.ATTEMPTS)
            or done[evidence_key] != sha256(evidence_path)):
        raise ValueError("done marker disagrees with the freeze, attempt log or smoke artifact")
    return done


def load_qwen():
    done = done_record(q, q.CHECK, "cap_check_sha256")
    jobs = cohort_jobs()
    plan = schedule(jobs, q.ARMS)
    state = q.replay(plan, done["config"])
    if len(state.finished) != len(plan) or state.pending or state.counts != done["counts"]:
        raise ValueError("Qwen journal is incomplete or differs from the done marker")
    entries = {(r["task_id"], r["arm"]): r for r in state.finished}
    counts = {arm: {"tasks": state.counts[arm]["terminal"], "valid": state.counts[arm]["valid"],
                    "fallback": state.counts[arm]["fallback"], "length": state.counts[arm]["length"],
                    "requests": state.counts[arm]["requests"]} for arm in q.ARMS}
    return jobs, entries, counts, done


def load_haiku():
    done = done_record(h, h.SMOKE, "smoke_sha256")
    jobs = h.haiku_jobs()
    plan = h.batch_jobs(jobs)
    state = h.replay(plan, done["config"])
    if len(state.finished) != len(plan) or state.pending or state.by_arm != done["counts"]:
        raise ValueError("Haiku journal is incomplete or differs from the done marker")
    entries = {(r["task_id"], r["arm"]): r for batch in state.finished for r in batch}
    counts = {arm: {"tasks": state.by_arm[arm]["tasks"], "fallback": state.by_arm[arm]["fallback"],
                    "valid": state.by_arm[arm]["tasks"] - state.by_arm[arm]["fallback"]} for arm in h.ARMS}
    return jobs, entries, counts, done


def rows_for(jobs, entries, cloud):
    names = dict(zip(q.ARMS, h.ARMS if cloud else q.ARMS))
    rows = []
    for job in jobs:
        row = {"scope": SCOPE, **{k: job.row[k] for k in FIELDS}}
        for arm, public in names.items():
            result = entries[job.row["task_id"], public]
            p = result["p"]
            fallback = result["fallback" if cloud else "used_base_rate"]
            row.update({f"p_{arm}": p, f"kl_{arm}": kl(job.truth, p), f"fallback_{arm}": fallback})
            if cloud:
                row.update({f"position_{arm}": result["position"], f"batch_size_{arm}": result["batch_size"]})
            else:
                row[f"status_{arm}"] = result["status"]
        rows.append(row)
    return rows


def reading(raw, shrink, direction, quality, cloud):
    if any(c["fallback"] / c["tasks"] > 0.10 for c in quality.values()):
        return "inconclusive: truncation"
    read = exploratory(raw, shrink, direction)
    if cloud and read.startswith("no usable"):
        return "no usable clue signal for Haiku 5.5 zero-shot"
    return read


def examples(jobs, rows, entries, primary):
    groups = {"correct": [], "wrong": []}
    for job, row in zip(jobs, rows):
        thinking = entries[row["task_id"], primary].get("thinking")
        p, b = row["p_P"], float(row["p_base"])
        if not thinking or abs(p - b) < 1e-12:
            continue
        side = "correct" if np.sign(p - b) == np.sign(job.truth - b) else "wrong"
        groups[side].append({"task_id": row["task_id"], "question": job.question, "base": b,
                             "p_P": p, "truth": job.truth, "move": p - b, "thinking": thinking})
    return {side: sorted(rows, key=lambda r: (-abs(r["move"]), r["task_id"]))[:5] for side, rows in groups.items()}


def position(rows):
    groups = {str(i): [] for i in range(1, 6)}
    for row in rows:
        # Use relative mid-position, so the shorter last batch spans the batch.
        group = ((2 * row["position_P"] - 1) * 5) // (2 * row["batch_size_P"]) + 1
        groups[str(group)].append(row)
    return {group: {"tasks": len(items), "mean_kl": math.fsum(r["kl_P"] for r in items) / len(items) if items else None,
                    "fallbacks": sum(r["fallback_P"] for r in items),
                    "fallback_rate": sum(r["fallback_P"] for r in items) / len(items) if items else None}
            for group, items in groups.items()}


def intersections():
    if not (q.DONE.is_file() and h.DONE.is_file()):
        return None
    q_jobs, q_entries, _, _ = load_qwen()
    h_jobs, h_entries, _, _ = load_haiku()
    q_truth = {j.row["task_id"]: j.truth for j in q_jobs}
    losses = []
    for job in h_jobs:
        key = job.row["task_id"]
        if key in q_truth:
            if q_truth[key] != job.truth:
                raise ValueError("Qwen and Haiku disagree on registered truth")
            losses.append((job.row["event"], kl(job.truth, q_entries[key, "P"]["p"]),
                           kl(job.truth, h_entries[key, "HP"]["p"])))
    return {"qwen_P_mean_kl": float(np.mean([r[1] for r in losses])),
            "haiku_HP_mean_kl": float(np.mean([r[2] for r in losses])),
            "qwen_minus_haiku": ci([r[1] - r[2] for r in losses], [r[0] for r in losses])}


def summaries(rows, raw):
    return {"tasks": len(rows), "events": len({r["event"] for r in rows}),
            "means": {label: float(np.mean([float(r[key]) for r in rows])) if rows else None
                      for label, key in (("B", "kl_base"), ("V", "kl_v12_clues"), ("P", "kl_P"), ("P0", "kl_P0"),
                                         ("shrunk P", "kl_shrunk_P"), ("shrunk P0", "kl_shrunk_P0"))},
            "raw_contrasts": paired(rows, raw), "shrink_contrasts": paired(rows, SHRUNK)}


def report_for(jobs, entries, quality, done, cloud):
    rows = rows_for(jobs, entries, cloud)
    truth = np.array([j.truth for j in jobs])
    rescue = cross_fit(rows, truth, event_folds([r["event"] for r in rows], k=5, seed=SEED))
    raw_rules = HAIKU_RAW if cloud else RAW
    raw = paired(rows, raw_rules)
    diag = {arm: movement(rows, truth, arm) for arm in q.ARMS}
    report = {
        "scope": SCOPE, "run": done, "quality": quality,
        "reading": reading(raw, rescue["contrasts"], diag["P"]["direction"], quality, cloud),
        "raw": raw, "shrink": rescue, "direction": diag,
        "by_stratum": {s: summaries([r for r in rows if r["stratum"] == s], raw_rules) for s in STRATA},
        "by_clue_count": {s: summaries([r for r in rows if count_group(r) == s], raw_rules) for s in ("0", "1–5", "6–15", "16+")},
        "traces": examples(jobs, rows, entries, "HP" if cloud else "P"),
    }
    if cloud:
        report["hp_position_quintiles"] = position(rows)
    return rows, report


def table(data, cols, render):
    lines = ["| " + " | ".join(cols) + " |", "|---|" + "---:|" * (len(cols) - 1)]
    lines.extend("| " + " | ".join(map(str, render(item))) + " |" for item in data.items())
    return "\n".join(lines)


def markdown(r, cloud):
    def label(arm):
        return arm.replace("P", "HP") if cloud and arm in ("P", "P0", "shrunk P", "shrunk P0") else arm

    pairs = {
        "b_minus_p": ("B", "P"), "v_minus_p": ("V", "P"), "p0_minus_p": ("P0", "P"), "a_minus_p": ("A", "P"),
        "b_minus_shrunk_p": ("B", "shrunk P"), "shrunk_p0_minus_shrunk_p": ("shrunk P0", "shrunk P"),
    }

    def contrasts(rows):
        return table(rows, ("Contrast", "Tasks", "Events", "Mean improvement [95% CI]"), lambda item: [
            " − ".join(f"KL({label(x)})" for x in pairs[item[0]]), item[1]["n"], item[1]["clusters"], interval(item[1])
        ])

    def descriptions(rows):
        return table(rows, ("Group", "Tasks", "Events", "B", "V", label("P"), label("P0"), label("shrunk P"),
                            label("shrunk P0"), f"B−{label('P')} [95% CI]"), lambda item: [
            item[0], item[1]["tasks"], item[1]["events"],
            *[f"{item[1]['means'][a]:.4f}" if item[1]["means"][a] is not None else "—"
              for a in ("B", "V", "P", "P0", "shrunk P", "shrunk P0")],
            interval(item[1]["raw_contrasts"]["b_minus_p"]),
        ])

    def direction(item):
        arm, d = item
        v = d["direction"]
        return [label(arm), f"{d['share_moved']:.2%}",
                f"{v['mean']:.2%} [{v['lo']:.2%}, {v['hi']:.2%}]" if v["n"] else "—",
                v["n"], f"{d['mean_p']:.4f}", f"{d['mean_absolute_move']:.4f}",
                f"{d['share_at_or_above_0.9']:.2%}", f"{d['share_at_or_below_0.1']:.2%}"]

    qcols = ["Arm", "Tasks", "Valid", "Fallbacks", "Fallback rate", *([] if cloud else ["Length-truncated attempts"])]
    quality = table(r["quality"], qcols, lambda item: [item[0], item[1]["tasks"], item[1]["valid"],
                    item[1]["fallback"], f"{item[1]['fallback']/item[1]['tasks']:.2%}",
                    *([] if cloud else [item[1]["length"]])])
    folds = r["shrink"]["lambda_by_fold"]
    fold_rows = "\n".join(f"| {p['fold']+1} | {p['train_events']} | {p['test_events']} | {p['lambda']:.2f} | {p0['lambda']:.2f} |"
                          for p, p0 in zip(folds["P"], folds["P0"]))
    position_table = ""
    if cloud:
        counts = table(r["hp_position_quintiles"], ("Position quintile", "Tasks", "HP mean KL", "Fallbacks", "Fallback rate"),
                       lambda item: [item[0], item[1]["tasks"], f"{item[1]['mean_kl']:.4f}", item[1]["fallbacks"],
                                     f"{item[1]['fallback_rate']:.2%}"])
        position_table = f"\n## HP position check\n\n{counts}\n"
    intersection = r["intersection"]
    intersection_text = (
        f"On the {intersection['qwen_minus_haiku']['n']} common tasks, mean KL was "
        f"{intersection['qwen_P_mean_kl']:.4f} for Qwen P and {intersection['haiku_HP_mean_kl']:.4f} for Haiku HP. "
        f"Descriptive Qwen-minus-Haiku gain was {interval(intersection['qwen_minus_haiku'])} nats."
        if intersection else "The comparison requires two completed workers."
    )
    trace_text = trace_sections(r["traces"]) if any(r["traces"].values()) else "The CLI exposed no task reasoning traces."
    if cloud and any(r["traces"].values()):
        trace_text = trace_text.replace(" · P ", " · HP ")
    title = "Claude Haiku 5.5 clue test" if cloud else "Qwen thinking v3b clue test"
    return f"""{SCOPE}

# {title}

**Exploratory reading:** {r['reading']}.

Freeze `{r['run']['config']['freeze_commit']}`. Improvements use paired task-weighted KL in nats with event-clustered 95% percentile intervals (2,000 draws, seed 0). Positive values favor the right-hand arm. A fallback rate above 10% in either arm overrides the exploratory reading.

## Fallbacks

{quality}

## Raw contrasts

{contrasts(r['raw'])}

## Cross-fitted shrink rescue

{contrasts(r['shrink']['contrasts'])}

| Fold | Fit events | Held-out events | λ ({label('P')}) | λ ({label('P0')}) |
|---:|---:|---:|---:|---:|
{fold_rows}

## Direction and prediction distribution

{table(r['direction'], ('Arm', 'Moved ≥0.02', 'Correct direction [95% CI]', 'Moved tasks', 'Mean p', 'Mean absolute move', 'Share ≥0.9', 'Share ≤0.1'), direction)}

## By original stratum

{descriptions(r['by_stratum'])}

## By clue count

{descriptions(r['by_clue_count'])}
{position_table}
## Descriptive Qwen versus Haiku intersection

{intersection_text}

## Example reasoning traces

{trace_text}

## Integrity and interpretation

`pm.db` matched `{r['run']['pm_db_sha256']['before'].upper()}` before and after the run and scoring. B uses in-sample base rates. Shrink calibration uses whole held-out train events within this retrospectively chosen design. Any positive result needs a fresh-event confirmation.
"""


def run(cloud):
    print(SCOPE, flush=True)
    worker = h if cloud else q
    if not worker.DONE.is_file():
        raise SystemExit(f"Waiting for completion marker: {worker.DONE}")
    output = "haiku" if cloud else "qwen3_8b_think_v3b"
    doc = ROOT / "docs" / "build" / ("SIGNAL_HAIKU_RESULT.md" if cloud else "SIGNAL_THINK_V3B_RESULT.md")
    data, task_file = OUT / f"run_{output}.json", OUT / f"per_task_{output}.csv"
    for path in (doc, data, task_file):
        if path.exists():
            raise FileExistsError(path)
    before = check_db("before relaunch scoring")
    try:
        jobs, entries, quality, done = load_haiku() if cloud else load_qwen()
        rows, result = report_for(jobs, entries, quality, done, cloud)
        result["intersection"] = intersections()
    finally:
        after = check_db("after relaunch scoring")
    result["scoring_pm_db_sha256"] = {"before": before, "after": after}
    document = markdown(result, cloud)
    if cloud:
        rows = [{re.sub(r"_(P0|P)$", lambda match: "_H" + match[1], k): v for k, v in row.items()} for row in rows]
    with task_file.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result.update(per_task_file=task_file.name, per_task_sha256=sha256(task_file))
    with data.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with doc.open("x", encoding="utf-8", newline="\n") as out:
        out.write(document)
    print(result["reading"], flush=True)
