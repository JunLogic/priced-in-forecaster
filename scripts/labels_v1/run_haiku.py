"""Production labelling with Claude Haiku through ``claude -p`` (tools off): a three-variant mini-grid on the bake-off
targets, a pick by a rule fixed in advance, then every non-rule train pair with the chosen variant.

    python scripts/labels_v1/run_haiku.py              # unattended; rerun to resume
    python scripts/labels_v1/run_haiku.py --plan       # universe, signal targets and call counts; calls no model
    python scripts/labels_v1/run_haiku.py --smoke      # one grid call, written under eval/labels_v1/smoke/

Start it with ``E:\\priced-in-pc\\run_labels_haiku.ps1``.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import labels_common as lc  # noqa: E402
import run_cli  # noqa: E402
import run_haiku_batch as hb  # noqa: E402
from bake_common import SAMPLE, check_db, read_json  # noqa: E402

MODEL = hb.MODEL  # claude-haiku-5-5
LEAK_MAX, INVALID_MAX = 2, 0.02
PICK_RULE = (
    "PRE-REGISTERED PICK. Among the variants that ran to completion on the 125 bake-off targets, choose the cheapest\n"
    "in Claude tokens per pair (input including cached, plus output including thinking, over every attempt) among those\n"
    "with invalid or missing pairs after the one retry <= 2% of 500 AND answer keys leaked (labelled CLUE or\n"
    "UNRELATED) against FINAL truth <= 2 of 97. If none qualifies, use the anchor.\n"
    "Variants: anchor (10 targets per call, default effort, full format); h25-compact (25, high, compact);\n"
    "large-compact (the largest compact batch with an estimated prompt under 100,000 tokens, high). A variant whose\n"
    "thinking + labels would exceed 100,000 output tokens in one call is skipped.\n")
ANCHOR = {"per_call": 10, "effort": None, "compact": False}
H25 = {"per_call": 25, "effort": "high", "compact": True}


def call(job: lc.Job, prompt: str, cwd: str) -> dict:
    rec = hb.classify(run_cli.call_claude(MODEL, job.effort, prompt, cwd, env=hb.ENV))
    return {**rec, "model": MODEL, "effort": job.effort or "default"}


def log(paths: lc.Paths, text: str) -> None:
    os.makedirs(paths.base, exist_ok=True)
    with open(paths.pick_log, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text.rstrip()}\n\n")


def preregister(paths: lc.Paths) -> None:
    if not os.path.exists(paths.pick_log) or PICK_RULE not in open(paths.pick_log, encoding="utf-8").read():
        log(paths, PICK_RULE)


def grid_job(paths: lc.Paths, name: str, spec: dict, groups: list, ratio: float = lc.TOKENS_PER_CHAR) -> lc.Job:
    return lc.Job(tag=f"haiku-grid-{name}", variant=name, model=MODEL, groups=groups, ratio=ratio,
                  labels=os.path.join(paths.grid, f"{name}.labels.jsonl"), gate=True, **spec)


def measured_ratio(calls: list) -> float:
    """Input tokens per prompt character in measured calls (the CLI's own tokens taken off)."""
    got = sorted((lc.tokens_of(r)["input"] - lc.CLI_OVERHEAD) / r["prompt_chars"]
                 for r in calls if r["status"] == "reply" and lc.tokens_of(r))
    return got[len(got) // 2] if got else lc.TOKENS_PER_CHAR


def large_spec(paths: lc.Paths, groups: list) -> tuple[dict | None, str, float]:
    """(spec, "", ratio) for the largest compact batch, or (None, why skipped, ratio), from the 25-target calls."""
    calls = [r for r in lc.read_rows(paths.calls("haiku-grid-h25-compact")) if r["status"] == "reply"]
    ratio = measured_ratio(calls)
    used = [(lc.tokens_of(r), r["pairs"]) for r in calls if lc.tokens_of(r)]
    n = lc.largest_call(groups, ratio)
    if n <= H25["per_call"]:
        return None, f"skipped: no compact batch over 25 targets stays under 100,000 prompt tokens ({n})", ratio
    if not used:
        return None, "skipped: no measured 25-target call to judge it by", ratio
    per_pair = sum(t["output"] for t, _ in used) / sum(p for _, p in used)
    pairs = max(sum(len(g["pairs"]) for g in groups[i:i + n]) for i in range(0, len(groups), n))
    if pairs * per_pair > lc.OUTPUT_GATE:
        return None, (f"skipped: {n} targets = {pairs} pairs would need about {pairs * per_pair:,.0f} output tokens "
                      f"(thinking + labels, {per_pair:,.0f} a pair measured at 25 targets), over 100,000"), ratio
    return {"per_call": n, "effort": "high", "compact": True}, "", ratio


def pick(results: dict) -> tuple[str, str]:
    ok = [n for n, r in results.items()
          if r.get("complete") and not r.get("skipped") and "tokens_per_pair" in r
          and r["invalid_rate"] <= INVALID_MAX and r["leaked"] <= LEAK_MAX]
    if not ok:
        return "anchor", "no variant met both limits, so the anchor is used"
    best = min(ok, key=lambda n: results[n]["tokens_per_pair"])
    return best, f"cheapest of the qualifying variants ({', '.join(ok)})"


def run_grid(engine: lc.Engine, paths: lc.Paths, sample: dict) -> dict:
    """Run the mini-grid (resumable), score it, apply the pre-registered rule and store the choice."""
    path = os.path.join(paths.grid, "choice.json")
    if os.path.exists(path):
        return read_json(path)
    preregister(paths)
    groups = lc.bake_groups(sample)
    state_path = os.path.join(paths.grid, "state.json")
    state = read_json(state_path) if os.path.exists(state_path) else {"skipped": {}, "specs": {}, "ratio": None}
    for name in ("anchor", "h25-compact", "large-compact"):
        if name == "large-compact":
            if name not in state["specs"] and name not in state["skipped"]:
                spec, why, ratio = large_spec(paths, groups)
                state["ratio"] = ratio
                if spec:
                    state["specs"][name] = spec
                else:
                    state["skipped"][name] = why
                lc.write_atomic(state_path, state)
        else:
            state["specs"][name] = ANCHOR if name == "anchor" else H25
        if name in state["skipped"]:
            engine.say(f"haiku grid {name}: {state['skipped'][name]}")
            continue
        ratio = state["ratio"] if name == "large-compact" else lc.TOKENS_PER_CHAR
        try:
            engine.run(grid_job(paths, name, state["specs"][name], groups, ratio))
        except lc.Gated as g:
            state["skipped"][name] = f"skipped: {g}"
            engine.say(f"haiku grid {name}: {state['skipped'][name]}")
        lc.write_atomic(state_path, state)

    rows, results = lc.truth_of(sample), {}
    for name in ("anchor", "h25-compact", "large-compact"):
        r = lc.score(sample, rows, lc.read_rows(os.path.join(paths.grid, f"{name}.labels.jsonl")),
                     lc.read_rows(paths.calls(f"haiku-grid-{name}")))
        r.update(per_call=state["specs"].get(name, {}).get("per_call", "-"), skipped=state["skipped"].get(name))
        results[name] = r
    chosen, why = pick(results)
    ratio = measured_ratio(lc.read_rows(paths.calls(f"haiku-grid-{chosen}")))
    choice = {"variant": chosen, "why": why, **state["specs"][chosen], "ratio": ratio,
              "chosen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    text = (f"GRID SCORES (125 bake-off targets, 500 pairs, FINAL truth)\n\n{lc.score_table(results)}\n"
            f"CHOICE: {chosen} ({choice['per_call']} targets per call, effort {choice['effort'] or 'default'}, "
            f"{'compact' if choice['compact'] else 'full'} format): {why}.")
    log(paths, text)
    engine.say(text)
    lc.write_atomic(os.path.join(paths.grid, "scores.json"), results)
    note = ("" if choice["compact"] else
            "\n\nThe anchor uses the full format, so production rows carry `confidence` and **no `strength`**.")
    full = results[chosen].get("tokens_per_pair")
    cost = ("" if not full else
            f"\n\nAt the grid's rates, {lc.UNIVERSE_PAIRS:,} pairs would take about {full * lc.UNIVERSE_PAIRS / 1e6:,.0f} M "
            f"tokens and {results[chosen]['seconds_per_pair'] * lc.UNIVERSE_PAIRS / 3600:,.0f} hours of calls.")
    lc.append_message(paths, f"## Haiku mini-grid done ({time.strftime('%Y-%m-%d %H:%M')})\n\n{PICK_RULE}\n"
                      f"{lc.score_table(results)}\n**Choice: {chosen}** ({choice['per_call']} targets per call, effort "
                      f"{choice['effort'] or 'default'}): {why}.{note}{cost}")
    lc.write_atomic(path, choice)
    return choice


def production_job(paths: lc.Paths, choice: dict, signal: list, rest: list) -> lc.Job:
    inside = {g["target_id"] for g in signal}
    effort = choice["effort"] or "default"
    return lc.Job(tag="haiku-production", variant=f"{choice['variant']}-{choice['per_call']}t-{effort}", model=MODEL,
                  per_call=choice["per_call"], effort=choice["effort"], compact=choice["compact"],
                  ratio=choice["ratio"], groups=signal + rest, labels=paths.labels("haiku"),
                  phase_of=lambda t: "signal" if t in inside else "rest")


def plan(paths: lc.Paths, sample: dict) -> None:
    signal, rest = lc.load_universe(paths)
    for name, groups in (("signal", signal), ("rest", rest)):
        n = sum(len(g["pairs"]) for g in groups)
        print(f"{name}: {len({g['target_id'] for g in groups})} targets, {len(groups):,} groups, {n:,} pairs")
        for label, spec in (("anchor", ANCHOR), ("h25-compact", H25)):
            size = spec["per_call"]
            biggest = max(lc.estimate(lc.prompt_of(groups[i:i + size], spec["compact"]), lc.TOKENS_PER_CHAR)
                          for i in range(0, len(groups), size))
            print(f"  {label}: {math.ceil(len(groups) / size):,} calls, largest prompt about {biggest:,.0f} tokens")
    bake = lc.bake_groups(sample)
    print(f"largest compact batch under 100,000 prompt tokens, estimated: {lc.largest_call(bake, lc.TOKENS_PER_CHAR)} "
          "targets (recomputed from measured calls in the grid)")
    print(f"signal targets: {paths.signal}")


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_cli.TIMEOUT = 3600
    sample = read_json(SAMPLE)
    if args.plan:
        check_db("start")
        paths = lc.Paths()
        preregister(paths)
        plan(paths, sample)
        check_db("end")
        return 0
    if args.smoke:
        base = os.path.join(lc.V1, "smoke")
        paths = lc.Paths(base, base)

        def body(state):
            state["engine"] = engine = lc.Engine("haiku", paths, call)
            engine.run(grid_job(paths, "h25-compact", {**H25}, lc.bake_groups(sample)), max_calls=1)

        return lc.guarded("haiku", paths, body, os.path.join(paths.grid, "h25-compact.labels.jsonl"))
    paths = lc.Paths()

    def body(state):
        state["engine"] = engine = lc.Engine("haiku", paths, call)
        engine.progress(status="loading train pairs")
        preregister(paths)
        signal, rest = lc.load_universe(paths)
        choice = run_grid(engine, paths, sample)
        engine.say(f"haiku production: {choice['variant']} ({choice['why']})")
        engine.run(production_job(paths, choice, signal, rest))

    return lc.guarded("haiku", paths, body, paths.labels("haiku"))


if __name__ == "__main__":
    sys.exit(main())
