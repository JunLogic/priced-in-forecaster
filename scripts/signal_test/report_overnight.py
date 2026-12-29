"""Assemble the overnight results and handoff from the verified scoring exports."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter

from implied.forecaster.shrinkage import STRATA

from .audit_haiku_parse import AUDIT, CATEGORIES
from .baselines import OUT, ROOT, ci, sha256
from .relaunch_score import table
from .run_report import count_group, interval
from .score_haiku_amended import RESULTS as HAIKU
from .score_think import RAW, SHRUNK, paired, trace_sections
from .score_think_v3c import RESULT as QWEN
from .think_common import SCOPE, git

DOC = ROOT / "docs" / "build" / "SIGNAL_OVERNIGHT_RESULT.md"
HANDOFF = ROOT.parent / "MESSAGE_FOR_ARCHITECTURE_CHAT_signal_overnight.md"
NAMES = {**RAW, **SHRUNK}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"per-task file checksum differs for {path.name}")
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != len({r["task_id"] for r in rows}):
        raise ValueError(f"duplicated per-task result in {path.name}")
    return rows


def fallback(row, name):
    value = row[f"fallback_{name}"]
    if value not in ("True", "False"):
        raise ValueError(f"unexpected fallback indicator {value!r}")
    return value == "True"


def sensitivity(rows, baseline):
    groups = {"Complete pairs": [], "P fallback": [], "P0-only fallback": [], "All excluded": []}
    for row in rows:
        if not fallback(row, "P") and not fallback(row, "P0"):
            groups["Complete pairs"].append(row)
        else:
            groups["All excluded"].append(row)
            groups["P fallback" if fallback(row, "P") else "P0-only fallback"].append(row)
    stats = {}
    for label, subset in groups.items():
        strength = []
        for row in subset:
            ref = baseline[row["task_id"]]
            if any(row[k] != ref[k] for k in ("event", "as_of", "n_clues", "stratum")):
                raise ValueError("selection metadata differs from the frozen baseline")
            values = [s for _, s in json.loads(ref["clues"])]
            if len(values) != int(row["n_clues"]):
                raise ValueError("clue count disagrees with frozen membership")
            if values:
                strength.append(math.fsum(values) / len(values))
        stats[label] = {
            "n": len(subset), "events": len({r["event"] for r in subset}),
            "mean_clues": math.fsum(int(r["n_clues"]) for r in subset) / len(subset) if subset else None,
            "mean_strength": math.fsum(strength) / len(strength) if strength else None,
            "n_with_clues": len(strength), "clue_bins": Counter(count_group(r) for r in subset),
            "strata": Counter(r["stratum"] for r in subset), "months": Counter(r["as_of"][:7] for r in subset),
        }
    complete = groups["Complete pairs"]
    return {"raw": paired(complete, RAW), "shrink": paired(complete, SHRUNK), "groups": stats}


def intersection(qwen_rows, haiku_rows):
    qwen = {r["task_id"]: r for r in qwen_rows}
    cloud = {r["task_id"]: r for r in haiku_rows}
    ids = [r["task_id"] for r in haiku_rows if r["task_id"] in qwen]
    if not ids:
        raise ValueError("no common task IDs in the two completed runs")
    for task in ids:
        if any(qwen[task][k] != cloud[task][k] for k in ("as_of", "event", "stratum", "p_base", "kl_base")):
            raise ValueError("common-task metadata does not match")
    events = [cloud[t]["event"] for t in ids]
    q = [float(qwen[t]["kl_P"]) for t in ids]
    h = [float(cloud[t]["kl_HP"]) for t in ids]
    return {"tasks": len(ids), "events": len(set(events)), "qwen_mean_kl": math.fsum(q) / len(ids),
            "haiku_mean_kl": math.fsum(h) / len(ids), "qwen_minus_haiku": ci([a - b for a, b in zip(q, h)], events),
            "qwen_fallbacks": sum(fallback(qwen[t], "P") for t in ids),
            "haiku_fallbacks": sum(fallback(cloud[t], "HP") for t in ids)}


def arm_name(name, cloud):
    base = {"shrunk_P": "shrunk P", "shrunk_P0": "shrunk P0"}.get(name, name)
    return base.replace("P", "HP") if cloud and name in ("P", "P0", "shrunk_P", "shrunk_P0") else base


def contrast_name(key, cloud=False):
    return " − ".join(f"KL({arm_name(a, cloud)})" for a in NAMES[key])


def contrasts(data, cloud=False, strict=None):
    columns = ("Contrast", "Tasks", "Events", "Gain [95% CI]") if strict is None else (
        "Contrast", "Tasks", "Events", "Strict gain [95% CI]", "Amended gain [95% CI]"
    )
    return table(data, columns, lambda x: [contrast_name(x[0], cloud), x[1]["n"], x[1]["clusters"],
                                           *([interval(strict[x[0]])] if strict is not None else []), interval(x[1])])


def fold_table(amended, cloud=False, strict=None):
    columns = ["Fold", "Fit events", "Held-out events"]
    prefix = "Amended " if strict is not None else ""
    if strict is not None:
        columns += ["Strict λ HP", "Strict λ HP0"]
    columns += [f"{prefix}λ {arm_name(a, cloud)}" for a in ("P", "P0")]
    folds = {p["fold"] + 1: (p, p0) for p, p0 in zip(amended["P"], amended["P0"])}
    return table(folds, columns, lambda item: [
        item[0], item[1][0]["train_events"], item[1][0]["test_events"],
        *([f"{strict[a][item[0] - 1]['lambda']:.2f}" for a in ("P", "P0")] if strict is not None else []),
        *[f"{row['lambda']:.2f}" for row in item[1]],
    ])


def directions(named):
    def cell(item):
        name, row = item
        d = row["direction"]
        return [name, f"{row['moved']}/{row['n']} ({row['share_moved']:.2%})",
                f"{d['mean']:.2%} [{d['lo']:.2%}, {d['hi']:.2%}]" if d["n"] else "—",
                f"{row['mean_p']:.4f}", f"{row['mean_absolute_move']:.4f}", f"{row['share_at_or_above_0.9']:.2%}",
                f"{row['share_at_or_below_0.1']:.2%}"]
    return table(named, ("Arm", "Moved ≥0.02", "Correct on moved [95% CI]", "Mean p", "Mean absolute move",
                         "Share ≥0.9", "Share ≤0.1"), cell)


def descriptive(groups):
    return table(groups, ("Group", "Tasks", "Events", "B", "V", "P", "P0", "Shrunk P", "Shrunk P0", "B−P [95% CI]"),
                 lambda i: [i[0], i[1]["tasks"], i[1]["events"],
                            *[f"{i[1]['means'][a]:.4f}" if i[1]["means"][a] is not None else "—"
                              for a in ("B", "V", "P", "P0", "shrunk P", "shrunk P0")],
                            interval(i[1]["raw_contrasts"]["b_minus_p"])])


def selection_table(groups):
    def share(stats, key, value):
        n = stats[key][value]
        return f"{n} ({n/stats['n']:.1%})" if stats["n"] else "—"

    def numeric(stats, key):
        return f"{stats[key]:.3f}" if stats[key] is not None else "—"

    values = list(groups.values())
    rows = {
        "Tasks": [v["n"] for v in values], "Events": [v["events"] for v in values],
        "Mean clue count": [numeric(v, "mean_clues") for v in values],
        "Mean clue strength, clue-bearing tasks": [numeric(v, "mean_strength") for v in values],
        "Tasks with at least one clue": [v["n_with_clues"] for v in values],
        **{f"Stratum · {s}": [share(v, "strata", s) for v in values] for s in STRATA},
        **{f"Clues · {s}": [share(v, "clue_bins", s) for v in values] for s in ("0", "1–5", "6–15", "16+")},
        **{f"As-of month · {m}": [share(v, "months", m) for v in values]
           for m in sorted({m for v in values for m in v["months"]})},
    }
    return table(rows, ("Selection measure", *groups), lambda i: [i[0], *i[1]])


def audit_table(audit):
    cells = {f"{arm} · {attempt}": v for arm, groups in audit["by_arm_and_attempt"].items() for attempt, v in groups.items()}
    labels = ("Accepted", "Fenced valid", "Missing keys", "Extra keys", "Out of range", "Non-numeric", "Truncated/empty",
              "CLI error", "Other")
    return table(cells, ("Arm · attempt", "Calls", *labels), lambda i: [
        i[0], i[1]["validation_attempts"], *[i[1]["primary"].get(category, 0) for category in CATEGORIES]
    ])


def rate(num, den):
    return f"{num}/{den} ({num/den:.2%})"


def common_text(data):
    return (f"On {data['tasks']:,} common tasks across {data['events']} events, mean KL was "
            f"{data['qwen_mean_kl']:.4f} for Qwen P and {data['haiku_mean_kl']:.4f} for amended Haiku HP. "
            f"Paired KL(P) − KL(HP) was {interval(data['qwen_minus_haiku'])} nats. This comparison includes "
            f"{data['qwen_fallbacks']} Qwen P fallbacks and {data['haiku_fallbacks']} amended HP fallbacks "
            "and is descriptive.")


def sections(q, h, audit, selected, common):
    q_quality = table(q["quality"], ("Arm", "Tasks", "Valid", "Fallbacks", "Length-truncated attempts"), lambda i: [
        i[0], i[1]["tasks"], i[1]["valid"], rate(i[1]["fallback"], i[1]["tasks"]), i[1]["length"]
    ])
    q_section = f"""## Qwen v3c thinking

**Frozen reading:** {q['reading']}. P's fallback rate exceeded the 10% guardrail.

{q_quality}

### Raw contrasts

{contrasts(q['raw'])}

### Event-cross-fitted shrink rescue

{contrasts(q['shrink']['contrasts'])}

{fold_table(q['shrink']['lambda_by_fold'])}

### Direction and prediction distribution

{directions(q['direction'])}"""
    complete_n = selected["groups"]["Complete pairs"]["n"]
    sel = f"""### DESCRIPTIVE complete-pairs sensitivity

This subset contains {complete_n:,} tasks where both P and P0 were valid. It is selected partly on P's reasoning length, so it likely excludes harder or more clue-rich tasks. The frozen reading remains **{q['reading']}**. The shrink rows filter the existing out-of-fold predictions and keep their original fitted λ values.

{contrasts({**selected['raw'], **selected['shrink']})}

Mean strength averages each clue-bearing task's mean clue strength. Stratum, clue-bin and month percentages use the column's task count. All excluded combines the 255 P fallbacks with the additional P0-only fallbacks.

{selection_table(selected['groups'])}"""
    strict, amended = h["strict"], h["amended"]
    fallback_table = table(audit["task_validity"], ("Arm", "Strict fallbacks", "Amended fallbacks", "Amended valid first",
                                                   "Amended valid second only"), lambda i: [
        i[0], rate(i[1]["strict_fallback"], i[1]["tasks"]), rate(i[1]["amended_fallback"], i[1]["tasks"]),
        i[1]["amended_valid_first"], i[1]["amended_valid_second"],
    ])
    cloud_directions = {f"{mode} {arm_name(a, True)}": r for mode, stats in (("Strict", strict), ("Amended", amended))
                        for a, r in stats["direction"].items()}
    h_section = f"""## Haiku 5.5

**Amended frozen-rule reading:** {amended['reading']}.

**Original strict-parser reading:** {strict['reading']}. The strict guardrail was triggered by format rejections.

### Format-only audit and amendment

Amendment commit `{h['amendment_commit']}` preceded scoring. The audit found 65 fenced but otherwise valid replies and 19 strict accepts, with zero quota events.

{audit_table(audit)}

{fallback_table}

### Strict and amended raw contrasts

{contrasts(amended['raw'], cloud=True, strict=strict['raw'])}

### Strict and amended shrink rescue

{contrasts(amended['shrink']['contrasts'], cloud=True, strict=strict['shrink']['contrasts'])}

{fold_table(amended['shrink']['lambda_by_fold'], cloud=True, strict=strict['shrink']['lambda_by_fold'])}

### Direction and prediction distribution

{directions(cloud_directions)}"""
    both = f"""## Descriptive common-task comparison

{common_text(common)}"""
    return q_section, sel, h_section, both


def position_check(h):
    strict, amended = h["strict"]["hp_position_quintiles"], h["amended"]["hp_position_quintiles"]
    return table(amended, ("HP position quintile", "Tasks", "Strict mean KL", "Strict fallback",
                           "Amended mean KL", "Amended fallback"), lambda i: [
        i[0], i[1]["tasks"], f"{strict[i[0]]['mean_kl']:.4f}", f"{strict[i[0]]['fallback_rate']:.2%}",
        f"{i[1]['mean_kl']:.4f}", f"{i[1]['fallback_rate']:.2%}",
    ])


def build_documents(results_commit):
    q, h, audit = read_json(QWEN), read_json(HAIKU), read_json(AUDIT)
    if h["audit_sha256"] != sha256(AUDIT):
        raise ValueError("Haiku scoring export did not use the present audit")
    qr = load_rows(OUT / q["per_task_file"], q["per_task_sha256"])
    hr = load_rows(OUT / h["per_task_file"], h["per_task_sha256"])
    source = read_json(OUT / "baselines.json")
    baseline = {r["task_id"]: r for r in load_rows(OUT / "per_task.csv", source["per_task_sha256"])}
    selection = sensitivity(qr, baseline)
    if selection["groups"]["P fallback"]["n"] != q["quality"]["P"]["fallback"]:
        raise ValueError("complete-pairs sensitivity disagrees with Qwen fallback counts")
    q_text, sel, h_text, common = sections(q, h, audit, selection, intersection(qr, hr))
    hashes = {v.upper() for stats in (q, h) for v in stats["scoring_pm_db_sha256"].values()}
    if len(hashes) != 1:
        raise ValueError("scoring stages recorded mismatched database hashes")
    dbhash = next(iter(hashes))
    audit_link = "[Haiku audit](../../eval/signal_test/haiku_parse_audit.json)"
    report = f"""{SCOPE}

# Overnight signal runs

5 December 2026. D-32 train data only. All gains are in nats and positive values favor the right-hand arm. Paired confidence intervals resample events using 2,000 draws and seed 0. Shrink is fitted on other events in the same train cohort. Direction is sign agreement with truth minus B on moves of at least 0.02.

{q_text}

### By original stratum

{descriptive(q['by_stratum'])}

### By clue count

{descriptive(q['by_clue_count'])}

{sel}

### Frozen Qwen reasoning examples

The frozen scorer ranked absolute P moves within the correct and wrong direction groups.

{trace_sections(q['traces'])}

{h_text}

### HP position-in-batch check

Relative mid-position in each original batch determines the quintile. These comparisons are descriptive.

{position_check(h)}

{common}

## Interpretation

- The Haiku audit identifies a reply-format artifact in the strict run. The amendment recovers already generated predictions, and the two replay variants expose the size of the format effect on this cohort.
- Amended Haiku passes the exploratory rule via both shrink contrasts. The raw intervals against B and HP0 include zero.
- Qwen's frozen guardrail rules out an affirmative reading from this run. The valid-pair sensitivity describes a selected subset whose task mix is shown above.
- The Haiku amendment and cross-fitted shrink analysis are post-hoc. B was fitted in-sample, and neither run measures performance on fresh events or identifies the effect of model choice separately from prompt, batching and fallback differences.

`pm.db` matched `{dbhash}` before and after both scorers. No model calls were made while auditing or scoring. {audit_link} · [Amendment](SIGNAL_HAIKU_PARSE_AMENDMENT.md) · [Frozen Qwen report](SIGNAL_THINK_V3C_RESULT.md) · [Amended and strict Haiku JSON](../../eval/signal_test/run_haiku_amended.json)
"""
    handoff = f"""{SCOPE}

# Overnight signal scoring handoff

Amendment commit `{h['amendment_commit']}`. Results commit `{results_commit}`. [Full combined report](priced-in-signal/docs/build/SIGNAL_OVERNIGHT_RESULT.md) · [Format-only audit](priced-in-signal/eval/signal_test/haiku_parse_audit.json)

Paired mean gains below are in nats with event-clustered 95% intervals. Positive values favor the right-hand arm.

{q_text}

{sel}

{h_text}

{common}

`pm.db` SHA-256 matched `{dbhash}` before and after scoring. No model calls were made.
"""
    return report, handoff


def main():
    print(SCOPE, flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--handoff", metavar="RESULTS_COMMIT")
    args = parser.parse_args()
    commit = git("rev-parse", "--verify", f"{args.handoff}^{{commit}}") if args.handoff else None
    if commit is not None and "docs/build/SIGNAL_OVERNIGHT_RESULT.md" not in git(
        "diff-tree", "--no-commit-id", "--name-only", "-r", commit
    ).splitlines():
        raise ValueError("handoff commit must include the scored overnight report")
    text, handoff = build_documents(commit)
    path = HANDOFF if commit else DOC
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(handoff if commit else text)
    print(path, flush=True)


if __name__ == "__main__":
    main()
