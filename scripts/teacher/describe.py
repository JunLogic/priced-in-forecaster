"""Describe the Haiku teacher forecasts (Prompt 22, STEP 3). No truth, no KL, no scoring.

    python -I describe.py [--out eval/teacher]

Reads ``runs/teacher/forecasts_HP.json`` and ``forecasts_HP0.json`` (written by ``run_teacher.py --export``) and writes
``describe.json`` and ``describe.md``: parse, re-ask and fallback rates; the distribution of p per stratum; and how
far HP (with clues) and HP0 (without) agree: logit correlation and mean absolute difference. Every number is about the
teacher's own forecasts; none compares them with a realised price. All of it is memory_contaminated_possible (D-69).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs" / "teacher"
OUT = ROOT / "eval" / "teacher"
ARMS = ("HP", "HP0")
BINS = [i / 10 for i in range(11)]


def logit(p: float) -> float:
    p = min(max(p, 0.01), 0.99)
    return math.log(p / (1 - p))


def pearson(x: list, y: list):
    if len(x) < 3:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    if sx == 0 or sy == 0:
        return None
    return round(sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy), 4)


def quantiles(v: list) -> dict:
    s = sorted(v)
    q = lambda f: s[min(len(s) - 1, int(f * len(s)))]  # noqa: E731
    return {"n": len(s), "mean": round(statistics.fmean(s), 4), "sd": round(statistics.pstdev(s), 4),
            "min": s[0], "p10": q(0.1), "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "p90": q(0.9), "max": s[-1]}


def histogram(v: list) -> list:
    counts = [0] * 10
    for x in v:
        counts[min(int(x * 10), 9)] += 1
    return counts


def rates(recs: list) -> dict:
    n = len(recs)
    c = Counter(r["parse_status"] for r in recs)
    return {"tasks": n, "ok_first_reply": c["ok"], "ok_after_reask": c["ok_after_reask"],
            "fallback_base_rate": c["fallback_base_rate"], "reask_rate": round(sum(r["reask"] for r in recs) / n, 4)
            if n else None, "fallback_rate": round(c["fallback_base_rate"] / n, 4) if n else None}


def describe(forecasts: dict) -> dict:
    """``forecasts``: {arm: {task id: record}} as exported."""
    out: dict = {"memory_contaminated_possible": True, "truth_used": False, "arms": {}}
    for arm, recs in forecasts.items():
        recs = list(recs.values())
        groups = {"all": recs}
        for key in ("split", "stratum"):
            for val in sorted({r[key] for r in recs}):
                groups[f"{key}={val}"] = [r for r in recs if r[key] == val]
        out["arms"][arm] = {name: {"parse": rates(g), "p": quantiles([r["p"] for r in g]),
                                   "histogram_0.1_bins": histogram([r["p"] for r in g])}
                            for name, g in groups.items() if g}
    if all(a in forecasts for a in ARMS):
        both = sorted(set(forecasts["HP"]) & set(forecasts["HP0"]))
        agree: dict = {}
        sets = {"all": both}
        for key in ("split", "stratum"):
            for val in sorted({forecasts["HP"][t][key] for t in both}):
                sets[f"{key}={val}"] = [t for t in both if forecasts["HP"][t][key] == val]
        for name, ids in sets.items():
            if not ids:
                continue
            hp, h0 = [forecasts["HP"][t]["p"] for t in ids], [forecasts["HP0"][t]["p"] for t in ids]
            diff = [a - b for a, b in zip(hp, h0)]
            agree[name] = {"tasks": len(ids), "logit_correlation": pearson([logit(a) for a in hp], [logit(b) for b in h0]),
                           "p_correlation": pearson(hp, h0), "mean_abs_diff": round(statistics.fmean(map(abs, diff)), 4),
                           "mean_diff_hp_minus_hp0": round(statistics.fmean(diff), 4),
                           "share_equal": round(sum(d == 0 for d in diff) / len(diff), 4)}
        out["hp_vs_hp0"] = agree
    return out


def markdown(d: dict) -> str:
    md = ["# Haiku teacher forecasts: description (Prompt 22)", "",
          "All forecasts are `memory_contaminated_possible: true` (D-69). No truth, no KL, no scoring: this describes the "
          "teacher's own numbers.", ""]
    md += ["## Parse, re-ask, fallback", "", "| arm | group | tasks | ok first | ok after re-ask | fallback | re-ask rate |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for arm, groups in d["arms"].items():
        for name, g in groups.items():
            r = g["parse"]
            md.append(f"| {arm} | {name} | {r['tasks']} | {r['ok_first_reply']} | {r['ok_after_reask']} | "
                      f"{r['fallback_base_rate']} | {r['reask_rate']} |")
    md += ["", "## p distribution", "", "| arm | group | n | mean | sd | p10 | median | p90 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm, groups in d["arms"].items():
        for name, g in groups.items():
            q = g["p"]
            md.append(f"| {arm} | {name} | {q['n']} | {q['mean']} | {q['sd']} | {q['p10']} | {q['median']} | {q['p90']} |")
    if "hp_vs_hp0" in d:
        md += ["", "## HP vs HP0", "", "| group | tasks | logit corr | mean abs diff | mean diff (HP-HP0) | share equal |",
               "|---|---:|---:|---:|---:|---:|"]
        for name, a in d["hp_vs_hp0"].items():
            md.append(f"| {name} | {a['tasks']} | {a['logit_correlation']} | {a['mean_abs_diff']} | "
                      f"{a['mean_diff_hp_minus_hp0']} | {a['share_equal']} |")
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--runs", default=str(RUNS))
    args = ap.parse_args(argv)
    forecasts = {}
    for arm in ARMS:
        f = Path(args.runs) / f"forecasts_{arm}.json"
        if f.exists():
            forecasts[arm] = json.loads(f.read_text(encoding="utf-8"))["tasks"]
    if not forecasts:
        sys.exit("no forecasts exported yet")
    d = describe(forecasts)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "describe.json").write_bytes((json.dumps(d, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    (out / "describe.md").write_bytes(markdown(d).encode("utf-8"))
    print(f"wrote {out / 'describe.json'} and describe.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
