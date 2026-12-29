"""Q and Q0 forecasts on the frozen Kalshi cohort with the frozen adapter. ONE run; never before the freeze.

    set CUDA_VISIBLE_DEVICES=...   (explicitly; the GPU only under the GPU gate of the prompt that runs it)
    python forecast_cohort.py --adapter <adapter dir>

Refuses, in this order, before any model is loaded: ``CUDA_VISIBLE_DEVICES`` not set explicitly; the done marker
``E:\\priced-in-pc\\qwen_cohort_done.json`` or the one-look guard ``E:\\priced-in-pc\\qwen_cohort_scored.json``
exists; ``docs/build/QWEN_KALSHI_FREEZE.md`` missing, not committed on its own, or changed since; its block lacks a
key; ``contexts.json`` or ``b_fit.json`` differ from the freeze and the FINAL table; the code's context caps differ
from the freeze's; the adapter, head or run-manifest config differ from the freeze. Then it predicts every task in
both arms (``distill.trainer.predict``, which never skips or truncates a prompt), writes
``runs/qwen_cohort/predictions.json`` and the done marker with its SHA-256. It reads no truth and imports no scorer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]

from implied.qwen_test import cohort as C  # noqa: E402
from implied.qwen_test.probe import ProbeRefused, find_manifest, require_explicit_cuda_env, sha256_file  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
CONFIRM = ROOT / "eval" / "signal_confirm"
DONE, GUARD = WORK / "qwen_cohort_done.json", WORK / "qwen_cohort_scored.json"
PREDICTIONS = ROOT / "runs" / "qwen_cohort" / "predictions.json"


def default_predict(adapter_dir, manifest: dict):
    """``distill.trainer.predict`` with the frozen config, batch size 1. Before the first forward pass of an arm,
    every prompt's token length is checked against ``max_prompt_tokens``: an over-long prompt stops the run before
    any prediction exists (the trainer would stop mid-way)."""
    from transformers import AutoTokenizer

    from implied.distill import trainer as TR

    cfg = TR.TrainConfig(**{**manifest["config"], "device": "auto"})
    tok = AutoTokenizer.from_pretrained(cfg.model_path, local_files_only=True)

    def predict(rows):
        over = [r["task_id"] for r in rows
                if len(TR.encode_row(tok, r, cfg.target_mode, with_answer=False)["ids"]) > cfg.max_prompt_tokens]
        if over:
            raise C.CohortRefused(f"{len(over)} prompts exceed max_prompt_tokens={cfg.max_prompt_tokens}, e.g. "
                                  f"{over[:3]}; no prediction was made")
        return TR.predict(cfg, adapter_dir, rows, batch_size=1)

    return predict


def run(adapter_dir, *, root=ROOT, done=DONE, guard=GUARD, predictions=PREDICTIONS, confirm=CONFIRM,
        predict_factory=default_predict, environ=None) -> dict:
    require_explicit_cuda_env(environ)
    for p in (done, guard):
        if Path(p).exists():
            raise C.CohortRefused(f"{p} exists: the Qwen cohort forecast has run")
    commit = C.freeze_commit(root)
    freeze = C.parse_freeze((Path(root) / C.FREEZE_PATH).read_text(encoding="utf-8"))
    C.check_inputs(freeze, Path(confirm) / "contexts.json", Path(confirm) / "b_fit.json")
    C.check_caps(freeze)
    hashes = C.check_adapter(adapter_dir, freeze)  # before the manifest: a wrong adapter is named as such
    manifest = find_manifest(adapter_dir)
    C.check_adapter(adapter_dir, freeze, manifest)
    if manifest["config"].get("max_prompt_tokens") != freeze["max_prompt_tokens"]:
        raise C.CohortRefused("max_prompt_tokens of the manifest differs from the freeze")
    contexts = json.loads((Path(confirm) / "contexts.json").read_text(encoding="utf-8"))["rows"]
    base = json.loads((Path(confirm) / "b_fit.json").read_text(encoding="utf-8"))["b"]
    body = C.forecast(contexts, base, predict_factory(adapter_dir, manifest))
    body["freeze_commit"] = commit
    Path(predictions).parent.mkdir(parents=True, exist_ok=True)
    Path(predictions).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    marker = {"runner": "qwen-cohort-forecast", "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "predictions_file": str(predictions), "predictions_sha256": sha256_file(predictions),
              "config_sha256": freeze["config_sha256"], "freeze_commit": commit, **hashes,
              "candidate_id": freeze["candidate_id"], "caps_descriptive": body["caps_descriptive"],
              "fallbacks": {a: sum(v["fallback"] for v in body["arms"][a].values()) for a in C.ARMS}}
    Path(done).write_text(json.dumps(marker, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return marker


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    args = ap.parse_args(argv)
    try:
        marker = run(args.adapter)
    except (C.CohortRefused, ProbeRefused) as e:
        print(f"REFUSED: {e}")
        return 2
    print(json.dumps(marker, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
