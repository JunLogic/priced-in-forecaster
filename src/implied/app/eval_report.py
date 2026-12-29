"""Markdown tables for the paired calculator arms and the two fresh-window cohorts."""

from datetime import datetime, timezone

from .evaluate import ARMS, COHORTS


def interval(stats):
    if stats.get("mean") is None:
        return "—"
    return f"{stats['mean']:+.4f} [{stats['lo']:+.4f}, {stats['hi']:+.4f}]"


def rate(stats, denominator, mean_key="mean"):
    mean = stats.get(mean_key)
    if mean is None:
        return "—" if denominator == 0 else f"0/{denominator}"
    return f"{round(mean * denominator)}/{denominator} · {mean:.1%} [{stats['lo']:.1%}, {stats['hi']:.1%}]"


def spread_rate(stats):
    return rate(stats, stats["n"], "inside")


def score(value):
    return "—" if value is None else f"{value:.4f}"


def _row(cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def _aggregate(summaries):
    columns = ["Arm · system", "Coverage [95% CI]", "KL all", "KL on app answers", "SE all", "SE on app answers"]
    rows = [_row(columns), _row(["---"] * len(columns))]
    improvements = [_row(["Arm", "Baseline", "KL improvement all [95% CI]", "KL improvement answered [95% CI]"]),
                    _row(["---"] * 4)]
    checks = [_row(["Arm", "Hidden price inside range [95% CI]", "Latency median / p90 / max, ms", "Fallbacks", "Errors"]),
              _row(["---"] * 5)]
    for arm, summary in summaries.items():
        for name, current in summary["systems"].items():
            rows.append(_row([f"{ARMS[arm]} · {name}", rate(current["coverage_ci"], summary["n"]),
                              *map(score, (current["kl_all"], current["kl_on_app_answers"],
                                          current["se_all"], current["se_on_app_answers"]))]))
        app = summary["systems"].get("app")
        if not app:
            continue
        for base, stats in app["vs"].items():
            improvements.append(_row([ARMS[arm], base, interval(stats["all"]), interval(stats["answered"])]))
        lat = app["latency_ms"]
        checks.append(_row([ARMS[arm], spread_rate(app["range_calibration"]),
                            " / ".join(f"{lat[key]:.1f}" for key in ("median", "p90", "max")),
                            app["fallbacks"], app["errors"]]))
        if heuristic := summary["systems"].get("heuristic", {}).get("latency_ms"):
            checks.append(_row([f"{ARMS[arm]} · heuristic baseline", "—",
                                " / ".join(f"{heuristic[key]:.1f}" for key in ("median", "p90", "max")), "—", "—"]))
    return rows + [""] + improvements + [""] + checks


def _groups(summaries):
    lines = [_row(["Arm", "Group", "Tasks · events", "Coverage [95% CI]", "KL vs nearest [95% CI]",
                   "KL vs heuristic [95% CI]", "Hidden price inside range [95% CI]"]), _row(["---"] * 7)]
    for arm, summary in summaries.items():
        for key in ("type", "stratum"):
            for group, cell in summary[f"by_{key}"].items():
                stats = cell["coverage_ci"]
                lines.append(_row([ARMS[arm], f"{key} · {group}", f"{cell['n']} · {stats['clusters']}",
                                   rate(stats, cell["n"]), interval(cell.get("vs_nearest", {})),
                                   interval(cell.get("vs_heuristic", {})), spread_rate(cell["range_calibration"])]))
    return lines


def arm_sections(result):
    meta = result["meta"]
    split, window = meta["split"], meta["window"]
    label = {"dev": "dev (tuning data, in-sample)",
             "dev2": "dev2 (burned 1–12 November window from v1.0, tuning data)",
             "fresh": "fresh test window"}[split]
    cohorts = result.get("cohorts", {"": result["arms"]})
    lines = [f"# Evaluation · {label}", "",
             f"UTC evaluation dates {window[0]} through {window[1]}. Seed {meta['seed']}, LLM {meta['llm']}, "
             f"commit `{meta['commit']}`, prompts `{meta['prompt_version']}`, "
             f"store `{meta['store']}#{meta['store_hash']}`.", ""]
    if meta.get("sha256"):
        lines += [f"Snapshot SHA-256 `{meta['sha256']}`.", ""]
    lines += ["The target and near-duplicates are masked. KL improvement is baseline minus calculator loss. "
              "All-task losses score abstentions at nearest-market loss. Answered losses use each arm’s "
              "answered tasks. Parentheses or brackets show task counts or paired, event-clustered 95% CIs "
              "from 2,000 bootstrap draws. The heuristic baseline receives same-event grouping from evaluation "
              "metadata. The app’s fallback infers relationships from the question and visible markets.", "",
              "The primary range is the input and model spread. The 90% band (dev-fitted) adds "
              f"{meta['reconstruction_padding']:.2%} of probability on each side of it, clipped to [0, 1]; "
              "“inside range” columns score that band.", ""]
    for cohort, summaries in cohorts.items():
        summary = summaries["app"]
        if cohort:
            lines += [f"## {COHORTS[cohort]}", ""]
        lines += [f"{summary['n']} tasks across {summary['events']} events.", ""]
        if not summary["n"]:
            continue
        lines += ["### Aggregate results", "", *_aggregate(summaries), "",
                  "### By question type and stratum", "", *_groups(summaries), ""]
    return "\n".join(lines)


def select_examples(rows, arm="app_fallback", limit=5):
    def diversified(items, n):
        picked = []
        seen = set()
        for row in items:
            if row["event"] not in seen:
                picked.append(row)
                seen.add(row["event"])
            if len(picked) == n:
                return picked
        return (picked + [row for row in items if row not in picked])[:n]

    answered = [r for r in rows if r["systems"][arm]["p"] is not None]
    abstained = [r for r in rows if r["systems"][arm]["p"] is None]
    def error(row, system):
        return abs(row["truth"] - row["systems"][system]["p"])
    good = diversified(sorted(answered, key=lambda r: (error(r, arm), r["task_id"])), limit)
    bad = diversified(sorted(answered, key=lambda r: (-error(r, arm), r["task_id"])), limit - bool(abstained))
    return good, bad + sorted(abstained, key=lambda r: (-error(r, "nearest"), r["task_id"]))[:1]


def example_line(row):
    def answer(system):
        item = row["systems"][system]
        if item["p"] is None:
            return "abstained"
        band, spread = item.get("range"), item.get("spread")
        if spread and band and band != spread:
            span = f", spread {spread[0]:.2%}–{spread[1]:.2%}, 90% band (dev-fitted) {band[0]:.2%}–{band[1]:.2%}"
        elif spread or band:
            low, high = spread or band
            span = f", range {low:.2%}–{high:.2%}"
        else:
            span = ""
        return f"{item['p']:.2%} ({item['case']}{span})"

    day = datetime.fromtimestamp(row["as_of"], timezone.utc).date()
    item = row["systems"]["app_fallback"]
    return (f"- **{row['title']}** ({day} UTC). Hidden price {row['truth']:.2%}. Calculator-only "
            f"{answer('app')}. Calculator+fallback {answer('app_fallback')}. Nearest "
            f"{row['systems']['nearest']['p']:.2%}. {item.get('how') or ''}")
