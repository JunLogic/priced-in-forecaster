"""Second labeller on the 400 signal-test targets: GPT-6.1 Terra through ``codex exec``, effort medium, 10 targets per
call, compact format. It first scores that format on the 125 bake-off targets against the final truth and prints it.

    python scripts/labels_v1/run_terra.py              # unattended; rerun to resume
    python scripts/labels_v1/run_terra.py --smoke      # one call, written under eval/labels_v1/smoke/

The first answered call of every start uses Codex's plain mode, whose header must show the model and ``reasoning
effort: medium``; anything else stops the runner. Later calls add ``--json`` for token counts. Start it with
``E:\\priced-in-pc\\run_labels_terra.ps1``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import labels_common as lc  # noqa: E402
import run_batch  # noqa: E402
import run_cli  # noqa: E402
from bake_common import SAMPLE, read_json  # noqa: E402

_, MODEL, EFFORT = run_cli.MODELS["terra"]  # gpt-6.1-terra, medium
PER_CALL = 10


class Codex:
    def __init__(self, say=print):
        self.checked, self.say = False, say

    def __call__(self, job: lc.Job, prompt: str, cwd: str) -> dict:
        if self.checked:
            rec = run_batch.call_json(MODEL, EFFORT, prompt, cwd)
        else:
            rec = {**run_cli.call_codex(MODEL, EFFORT, prompt, cwd), "mode": "plain"}
            if rec["status"] == "reply":
                self.checked = True
                self.say(f"header ok: model {rec['header']['model']}, reasoning effort: {rec['header']['effort']}")
        return {**rec, "model": MODEL, "effort": EFFORT}


def bake_job(paths: lc.Paths, sample: dict) -> lc.Job:
    return lc.Job(tag="terra-bakeoff-compact", variant="terra-compact-10t", model=MODEL, effort=EFFORT,
                  per_call=PER_CALL, compact=True, groups=lc.bake_groups(sample),
                  labels=os.path.join(paths.grid, "terra-compact.labels.jsonl"))


def score_bakeoff(engine: lc.Engine, paths: lc.Paths, sample: dict) -> None:
    job = bake_job(paths, sample)
    engine.run(job)
    r = lc.score(sample, lc.truth_of(sample), lc.read_rows(job.labels), lc.read_rows(paths.calls(job.tag)))
    r["per_call"] = PER_CALL
    text = lc.score_table({"terra-compact": r})
    engine.say(f"TERRA compact on the 125 bake-off targets vs FINAL truth: invalid {r['invalid']}/{r['pairs']}, "
               f"keys leaked {r['leaked']}/{r['keys']}\n{text}")
    path = os.path.join(paths.grid, "terra_score.json")
    if not os.path.exists(path):
        lc.write_atomic(path, r)
        lc.append_message(paths, f"## Terra compact format on the bake-off targets ({time.strftime('%Y-%m-%d %H:%M')})"
                          f"\n\n{text}")


def production_job(paths: lc.Paths, signal: list) -> lc.Job:
    return lc.Job(tag="terra-production", variant="terra-compact-10t-medium", model=MODEL, effort=EFFORT,
                  per_call=PER_CALL, compact=True, groups=signal, labels=paths.labels("terra"))


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_cli.TIMEOUT = 1800
    sample = read_json(SAMPLE)
    if args.smoke:
        base = os.path.join(lc.V1, "smoke")
        paths = lc.Paths(base, base)

        def body(state):
            state["engine"] = engine = lc.Engine("terra", paths, Codex())
            engine.run(bake_job(paths, sample), max_calls=1)

        return lc.guarded("terra", paths, body, os.path.join(paths.grid, "terra-compact.labels.jsonl"))
    paths = lc.Paths()

    def body(state):
        state["engine"] = engine = lc.Engine("terra", paths, Codex())
        score_bakeoff(engine, paths, sample)
        engine.progress(status="loading train pairs")
        signal, _ = lc.load_universe(paths)
        engine.run(production_job(paths, signal))

    return lc.guarded("terra", paths, body, paths.labels("terra"))


if __name__ == "__main__":
    sys.exit(main())
