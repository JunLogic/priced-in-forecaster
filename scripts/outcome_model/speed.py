"""Real speeds of the plan's runs on this card, with made-up prompts of realistic length (plan, section 11). Run it through
the GPU queue. One part per call, so that a stop costs little:

    speed.py --part infer-4b | infer-1.7b | train-1.7b | train-4b | grpo-1.7b | grpo-4b | sample-4b | sample-1.7b | ollama

Nothing is learned here that is used later, and no real question is read. Results: <out>/<part>.json
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.outcome_model import data as D, infer as I, models as M  # noqa: E402
from implied.outcome_model.synthetic import write_dataset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--micro-tokens", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    name = f"{a.part}{a.micro_tokens or ''}"
    ds = write_dataset(out / f"synthetic-{name}", sizes=(400, 60, 10))
    train, tune = D.load_rows(ds, "train"), D.load_rows(ds, "tune")
    labels = D.load_labels(ds, "train", train)
    kind, _, size = a.part.partition("-")
    work = out / f"work-{name}"
    if work.exists():
        shutil.rmtree(work)  # this script's own scratch: a speed is measured from the start each time
    work.mkdir(parents=True)
    import torch

    if torch.cuda.is_available():
        torch.cuda.init()
    r: dict = {}
    if kind in ("infer", "sample"):
        lm, tok = M.load(size, "cuda")
        n = a.rows or (120 if kind == "infer" else 24)
        fn = I.direct if kind == "infer" else I.reasoned
        r = fn(lm, tok, tune[:n], work / "p.jsonl", label=a.part)
        x = M.read_jsonl(work / "p.jsonl")
        r["seconds_a_row"] = r["seconds_this_start"] / max(r["rows_this_start"], 1)
        r["tokens_a_prompt"] = sum(v["tokens"] for v in x) / len(x)
        r["example"] = {k: x[0][k] for k in ("p", "mass", "readable", "answers") if k in x[0]}
    elif kind == "train":
        from implied.outcome_model import trainer as T

        kw = {"micro_tokens": a.micro_tokens} if a.micro_tokens else {}
        r = T.train(T.Config(size=size, anchor="baseline", max_steps=a.steps, **kw), train, labels, work,
                    anchors={x["row_id"]: 0.4 for x in train}, label=a.part, save_every=1000)
        s = M.read_jsonl(work / "steps.jsonl")[2:]
        r["seconds_a_row"] = sum(x["seconds"] for x in s) / (16 * len(s))
        r["tokens_a_second"] = sum(x["tokens"] for x in s) / sum(x["seconds"] for x in s)
        r["tokens_a_prompt"] = sum(x["tokens"] for x in s) / (16 * len(s))
    elif kind == "grpo":
        from implied.outcome_model import grpo as G

        r = G.train(G.Config(size=size, max_questions=a.rows or 20), train, labels, work, label=a.part, save_every=1000)
        x = M.read_jsonl(work / "answers.jsonl")
        r["readable"] = sum(v["p"] is not None for v in x) / len(x)
        r["example"] = x[0]["text"]
    elif kind == "ollama":
        r = I.reasoned_ollama(tune[:a.rows or 8], work / "p.jsonl")
        r["seconds_a_row"] = r["seconds_this_start"] / max(r["rows_this_start"], 1)
        r["example"] = M.read_jsonl(work / "p.jsonl")[0]["answers"]
    else:
        raise SystemExit(f"unknown part {a.part}")
    M.write_json(out / f"{name}.json", r)
    M.progress(f"{a.part}: done, " + ", ".join(f"{k} {v:.2f}" for k, v in r.items() if isinstance(v, float)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
