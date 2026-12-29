"""M1q: the confirmation's memory probe sets through a local Qwen (base model, or base + trained adapter).

    set CUDA_VISIBLE_DEVICES=-1        (CPU)   or the GPU index, ONLY under the GPU gate of the prompt that runs it
    python probe_qwen.py --base --model <snapshot dir>                    # the no-memory reference, before training
    python probe_qwen.py --adapter <adapter dir>                          # the trained model (model from its manifest)
    python probe_qwen.py --adapter <dir> --train-events <file>            # + overlap of probe events with TRAIN

Refuses to start unless the caller set ``CUDA_VISIBLE_DEVICES`` explicitly (an unset or empty value refuses). Reads
the frozen ``eval/signal_confirm/memory_probe_sets.json`` (hash checked; question text and stated deadline only), one
item per forward pass, P(YES) from the "Yes"/"No" logits (``implied.qwen_test.probe``). Writes
``runs/qwen_probe/<label>/predictions.jsonl`` and ``done.json`` (hashes of the sets, the predictions, the model
weights and the adapter), and only then reads the outcomes, through ``KalshiScorer.outcome`` (read-only, both DB
hashes checked before and after, as ``score_probe.py``), into ``eval/qwen_test/probe_<label>.json``. For an adapter
run, if the base run exists, the paired adapter-minus-base AUC difference is added. ``--no-score`` stops after the
predictions. The probe reads nothing from the cohort.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]

from implied.qwen_test import probe as Q  # noqa: E402

WORK = Path(r"E:\priced-in-pc")
SETS_FILE = ROOT / "eval" / "signal_confirm" / "memory_probe_sets.json"
RUNS = ROOT / "runs" / "qwen_probe"
RESULTS = ROOT / "eval" / "qwen_test"
KALSHI_DB, PM_DB = WORK / "kalshi.db", WORK / "pm.db"
DB_SHA256 = {PM_DB: "1ADD9857231E88D4A045A86AD362A73C11D434C39D2D476ED58E62AEA8BE8BF5",
             KALSHI_DB: "552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106"}


def check_dbs(when: str) -> dict:
    out = {}
    for path, want in DB_SHA256.items():
        got = Q.sha256_file(path)
        if got != want:
            raise SystemExit(f"{path.name} hash {when} differs from {want}")
        out[path.name] = got
    return out


def weights_sha256(model_dir) -> dict:
    return {p.name: Q.sha256_file(p) for p in sorted(Path(model_dir).glob("*.safetensors"))}


def load(args):
    """(model, tokenizer, device, meta). The adapter run takes the model path and quantisation from the adapter's
    run manifest; an explicit --model must agree with it."""
    import torch
    from implied.distill import trainer as TR

    torch.manual_seed(0)
    device = TR._device("auto")
    meta: dict = {"device": device, "batch_size": args.batch_size}
    if args.adapter:
        from peft import PeftModel

        man = Q.find_manifest(args.adapter)
        cfg = man["config"]
        if args.model and Path(args.model).resolve() != Path(cfg["model_path"]).resolve():
            raise SystemExit(f"--model {args.model} differs from the adapter's model {cfg['model_path']}")
        lm, tok = TR.load_model(cfg["model_path"], device, bool(cfg.get("quant4")))
        model = PeftModel.from_pretrained(lm, str(args.adapter))
        if not cfg.get("quant4"):
            model = model.to(device)
        meta.update(model_path=cfg["model_path"], adapter_dir=str(args.adapter),
                    adapter_sha256=Q.sha256_file(Path(args.adapter) / "adapter_model.safetensors").lower(),
                    head_sha256=(Q.sha256_file(Path(args.adapter) / "head.pt").lower()
                                 if (Path(args.adapter) / "head.pt").exists() else None),
                    config_sha256=man.get("config_sha256"), quant4=bool(cfg.get("quant4")))
    else:
        lm, tok = TR.load_model(args.model, device, args.quant4)
        model = lm.to(device) if not args.quant4 else lm
        meta.update(model_path=str(args.model), adapter_sha256=None, head_sha256=None, quant4=bool(args.quant4))
    model.eval()
    meta["model_weights_sha256"] = weights_sha256(meta["model_path"])
    meta["readout_ids"] = list(Q.readout_ids(tok))
    import transformers

    meta["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    return model, tok, device, meta


def label_of(meta: dict) -> str:
    return "base" if not meta.get("adapter_sha256") else f"adapter_{meta['adapter_sha256'][:12]}"


def read_train_events(path) -> set:
    """A JSON list of event ids, or a distill dataset JSONL (``event_id`` of the TRAIN rows)."""
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        return set(json.loads(text))
    return {r["event_id"] for r in map(json.loads, filter(str.strip, text.splitlines())) if r.get("split") == "train"}


def run(args, *, sets_file=SETS_FILE, runs=RUNS, expected_sha=Q.SETS_SHA256, loader=load) -> tuple:
    Q.require_explicit_cuda_env()
    sets = Q.load_sets(sets_file, expected_sha)
    model, tok, device, meta = loader(args)
    label = args.label or label_of(meta)
    meta.update(label=label, test_sets=expected_sha is None)
    rows = Q.probe_rows(sets, lambda msgs: Q.p_yes(model, tok, msgs, args.batch_size, device))
    marker = Q.write_run(Path(runs) / label, rows, sets_file=sets_file, meta=meta)
    print(f"{label}: {len(rows)} predictions written; predictions sha256 {marker['predictions_sha256']}")
    return label, marker


def score(label: str, *, runs=RUNS, results=RESULTS, outcome_of=None, train_events=None, dbs=True) -> dict:
    before = check_dbs("before scoring") if dbs else None
    close = None
    if outcome_of is None:
        from implied.data.kalshi_scorer import KalshiScorer

        scorer = KalshiScorer(KALSHI_DB)
        outcome_of, close = scorer.outcome, scorer.close
    try:
        result, outcomes = Q.score_run(Path(runs) / label, outcome_of, train_events=train_events)
        if result.get("adapter_sha256") and (Path(runs) / "base" / "done.json").exists():
            result["vs_base"] = Q.compare_runs(Path(runs) / label, Path(runs) / "base", outcomes)
    finally:
        if close:
            close()
    if dbs:
        result["db_sha256_before_and_after"] = {"before": before, "after": check_dbs("after scoring")}
    Path(results).mkdir(parents=True, exist_ok=True)
    out = Path(results) / f"probe_{label}.json"
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    for name, s in result["sets"].items():
        print(f"{label} {name}: AUC {s.get('auc')} [{s.get('lo')}, {s.get('hi')}] on {s.get('scored')} items")
    print(f"M1q flag (post-cutoff lower bound > 0.65): {result['flag']}  -> {out}")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--base", action="store_true", help="the base model, no adapter (needs --model)")
    who.add_argument("--adapter", help="a trained adapter folder (adapter_model.safetensors; run_manifest.json in it or one up)")
    ap.add_argument("--model", help="the base model snapshot folder (offline hf-cache)")
    ap.add_argument("--quant4", action="store_true", help="NF4 base (CUDA only), as the trainer's --quant4")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--label", help="output label (default: base, or adapter_<sha12>)")
    ap.add_argument("--train-events", help="TRAIN events (JSON list or distill dataset JSONL) for the overlap report")
    ap.add_argument("--no-score", action="store_true")
    args = ap.parse_args(argv)
    if args.base and not args.model:
        ap.error("--base needs --model")
    try:
        label, _ = run(args)
    except Q.ProbeRefused as e:
        print(f"REFUSED: {e}")
        return 2
    if not args.no_score:
        score(label, train_events=read_train_events(args.train_events) if args.train_events else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
