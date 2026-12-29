"""Distillation trainer CLI (docs/build/DISTILL_PLAN.md). Subcommands:

    train      LoRA training (soft-label value head or text answer); resumes from the latest checkpoint in --out
    supervise  run ``train`` as a child with UTF-8 logs and restart it (max 6 attempts in all) after a crash;
               each restart resumes, and a restart of the supervisor itself continues the attempt numbering
    predict    probabilities for a dataset file from a trained adapter (TRAIN out-of-fold or TUNE inputs)
    predict-oof  a finished fold run's adapter on its own held-out TRAIN rows, form Q or Q0 ("clues":[]); no training
    lambda-q0  lambda on the K = 3 Q0-form OOF files (descriptive: D-73 registers lambda_Q0 = lambda_Q)
    predict-tune  TUNE predictions of a finished main run, with the config (readout, model, NF4, caps) read from its own
                  run_manifest.json, never from flags (Prompt 58: C2 text mode decodes the answer text); written once
    freeze-tune  hash the TUNE predictions, OOF files, dataset and TUNE contexts, check OOF provenance, and write the
                 pinned D-74 set (freeze format 2; before any TUNE truth is read)
    tune-truth   TUNE truth via the scorer gate + load_truths on the TUNE window world (implied.distill.tunetruth);
                 needs a committed format-2 freeze that matches every input; written once, with a truth record
                 (kalshi.db hash before/after), and logged. One per candidate, by the hashes in the freeze, whatever
                 the file names; needs --cleared, HEAD == origin, and C1's TUNE rows
    evaluate   TUNE report: lambda fitted on TRAIN out-of-fold predictions, KL vs B and vs v1.2, + sensitivity (D-74);
               needs a committed truth record and a committed looks log; refuses unrecorded truth and an existing
               report; every run goes to eval/qwen_train1/tune_looks.log (commit it after each look). One per
               candidate, by hash; needs --cleared and HEAD == origin
    stats      token lengths of a dataset file with the model's tokenizer (run on TRAIN rows to confirm the caps)

GPU runs only when Arjun's GPU is free: ``train``/``supervise`` check Ollama and the free VRAM first. Set
CUDA_VISIBLE_DEVICES=-1 for any CPU run (an empty value does not hide the GPU on Windows).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "train_v1")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from implied.distill import data as D  # noqa: E402

MIN_FREE_GIB = 8.5  # the 1.7B LoRA run peaked near 7.5 GiB reserved in train-v1; the card is 10 GiB


def resolve_model(name_or_path: str) -> str:
    """A snapshot directory: a path as given, or ``org/name`` looked up in the offline hf-cache."""
    if Path(name_or_path).is_dir():
        return str(Path(name_or_path))
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub")
    snaps = sorted((hub / f"models--{name_or_path.replace('/', '--')}" / "snapshots").glob("*"))
    if not snaps:
        raise SystemExit(f"{name_or_path} is not in {hub} and offline mode forbids downloading it")
    return str(snaps[-1])


def config_from(args):
    from implied.distill.trainer import TrainConfig

    return TrainConfig(
        model_path=resolve_model(args.model), data=args.data, out=args.out, target_mode=args.target_mode,
        target_source=args.target_source, seed=args.seed, lora_r=args.lora_r, lr=args.lr, head_lr=args.head_lr,
        epochs=args.epochs, max_steps=args.max_steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
        max_prompt_tokens=args.max_prompt_tokens, skip_overlong=args.skip_overlong, save_every=args.save_every,
        warmup_steps=args.warmup_steps, fold=args.fold, folds=args.folds, fold_seed=args.fold_seed,
        device=args.device, quant4=args.quant4, limit_rows=args.limit_rows, grad_checkpointing=not args.no_grad_checkpointing)


def cmd_train(args) -> int:
    from implied.distill import trainer

    cfg = config_from(args)
    device = trainer._device(cfg.device)
    if device == "cuda":
        from gpu_common import require_gpu_free
        require_gpu_free()
        info = trainer.vram_precheck(args.min_free_gib, device)
        print("VRAM pre-check passed:", json.dumps(info), flush=True)
    if device == "cuda" and sys.platform == "win32":
        from gpu_common import process_gpu_memory
        import torch
        torch.cuda.init()
        with process_gpu_memory() as proc:
            man = trainer.train(cfg)
        man["process_gpu_memory"] = proc
        from implied.distill.manifest import write_manifest
        write_manifest(man, Path(cfg.out) / "run_manifest.json")
        if proc.get("sysmem_fallback"):
            print(f"WARNING: shared GPU memory peaked at {proc['peak_shared_bytes'] / 2**20:.0f} MiB: the driver spilled "
                  "into system RAM (slow). Lower --max-prompt-tokens or use a smaller model.", flush=True)
    else:
        man = trainer.train(cfg)
    if cfg.fold >= 0:  # out-of-fold predictions for the shrink fit: the held-out events, never trained on
        rows = D.load_rows(cfg.data)
        _, held = trainer.select_rows(cfg, rows)
        preds = trainer.predict(cfg, Path(cfg.out) / "final", held)
        write_jsonl(Path(cfg.out) / f"oof_fold{cfg.fold}.jsonl", preds)
    print("adapter", man["adapter_sha256"], "head", man["head_sha256"])
    return 0


def write_jsonl(path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


MAX_ATTEMPTS = 6  # one first run plus five restarts, counted over EVERY supervisor session that has used this --out
_ATTEMPT_FILE = re.compile(r"^train\.attempt(\d+)\.log(?:\.exit)?$")


def existing_attempts(out) -> list:
    """Attempt numbers already on disk in ``out`` (train.attempt<N>.log and its .exit file), ascending."""
    out = Path(out)
    if not out.is_dir():
        return []
    return sorted({int(m.group(1)) for f in out.iterdir() if (m := _ATTEMPT_FILE.match(f.name))})


def supervise(cmd, out, runner, max_attempts: int = MAX_ATTEMPTS, say=print) -> int:
    """Run ``cmd`` up to ``max_attempts`` times in total, each attempt in its own log ``out/train.attempt<N>.log``.

    A restart after a crash (of the child or of this supervisor) continues the numbering: the next attempt is
    max(existing N) + 1, so an existing attempt log is never reopened, overwritten or "x"-collided with. Earlier attempts COUNT
    toward ``max_attempts`` (decided: the cap bounds the retries of one --out directory, so a restart loop can never run
    forever); once it is used up this returns the last known exit code without starting a child. To deliberately run again
    after the cap, move (do not delete) the old train.attempt*.log files out of the directory. A finished run (done.json) is
    never started again. ``runner(cmd, log) -> exit code`` is run_logged.run in production and a fake in tests."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done = out / "done.json"
    prior = existing_attempts(out)
    attempt = prior[-1] if prior else 0
    code = 1
    if prior and not done.exists():
        exit_file = out / f"train.attempt{attempt}.log.exit"
        try:
            code = int(exit_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            code = 1  # the earlier supervisor died mid-attempt: no exit code was written
    if prior:
        say(f"restart: attempts {prior} already in {out}; continuing at {attempt + 1} of {max_attempts}", flush=True)
    ran = 0
    while not done.exists() and attempt < max_attempts:
        attempt += 1
        code = runner(cmd, str(out / f"train.attempt{attempt}.log"))
        ran += 1
        say(f"attempt {attempt}: exit {code}", flush=True)
        if code == 0 or done.exists():
            break
    if not done.exists() and not ran:
        say(f"no attempts left: {attempt} of {max_attempts} already used in {out} (last exit {code}); "
            "move the old train.attempt*.log files aside to run again", flush=True)
    (out / "supervisor.json").write_text(json.dumps({"attempts": attempt, "ran_this_session": ran, "max_attempts": max_attempts,
                                                     "last_exit": code, "time": time.time()}))
    return 0 if done.exists() else code


def cmd_supervise(args) -> int:
    from run_logged import run

    cmd = [sys.executable, "-B", os.path.abspath(__file__), "train", *sys.argv[2:]]
    return supervise(cmd, args.out, run)


def cmd_predict(args) -> int:
    from implied.distill import trainer

    cfg = config_from(args)
    rows = D.load_rows(args.data, require_targets=False)
    if args.split:
        rows = [r for r in rows if r["split"] == args.split]
    if args.split == "train" and cfg.fold >= 0:
        _, rows = trainer.select_rows(cfg, rows)
    preds = trainer.predict(cfg, args.adapter, rows)
    write_jsonl(args.pred_out, preds)
    print(len(preds), "predictions;", sum(p["fallback"] for p in preds), "fallbacks")
    return 0


def cmd_predict_oof(args) -> int:
    """The fold run's own adapter on its own held-out rows (config, data and fold from its run_manifest.json)."""
    from implied.distill import trainer

    run = Path(args.fold_run)
    man = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    k = man["config"]["fold"]
    out = Path(args.pred_out) if args.pred_out else run / f"oof_{'q0_' if args.form == 'Q0' else ''}fold{k}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; predictions are written once")
    preds, cfg = trainer.predict_oof(run, args.form, args.device)
    write_jsonl(out, preds)
    print(len(preds), f"{args.form} out-of-fold predictions of fold {cfg.fold} ->", out,
          sum(p["fallback"] for p in preds), "fallbacks")
    return 0


def cmd_lambda_q0(args) -> int:
    from implied.distill import tunetruth as TT
    from implied.distill.manifest import read_manifest, sha256_file

    if sha256_file(args.data) != read_manifest(args.main_manifest)["data_sha256"]:
        raise SystemExit(f"{args.data} is not the data file of {args.main_manifest}")
    res = TT.lambda_q0(args.main_manifest, args.oof_q0, D.load_rows(args.data))
    Path(args.report).write_text(json.dumps(res, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "oof_q0"}, indent=1, sort_keys=True))
    return 0


def cmd_predict_tune(args) -> int:
    """TUNE predictions of a finished all-TRAIN run (Prompt 58). The config comes from the run's own manifest
    (``candidate.main_run_config``: done.json, fold -1, data and adapter hashes), so the readout is the trained one:
    soft = value head, text = greedy answer text with fallback b (D-71, D-73). The TUNE rows are those of the run's data
    file. Predictions and a prediction manifest (adapter hash, fallback rate, GPU memory) are each written once."""
    from implied.distill import candidate as CD, trainer
    from implied.distill.manifest import git_commit, sha256_file, write_manifest

    out = Path(args.pred_out)
    man_out = out.parent / "tune_pred_manifest.json"
    for f in (out, man_out):
        if f.exists():
            raise SystemExit(f"{f} exists: TUNE predictions are written once")
    cfg, man = CD.main_run_config(args.run, args.device)
    _, tune_rows = CD.tune_rows_of(cfg.data)
    device = trainer._device(cfg.device)
    proc = None
    if device == "cuda":
        from gpu_common import require_gpu_free
        require_gpu_free()
        print("VRAM pre-check passed:", json.dumps(trainer.vram_precheck(args.min_free_gib, device)), flush=True)
    t0 = time.time()
    if device == "cuda" and sys.platform == "win32":
        from gpu_common import process_gpu_memory
        import torch
        torch.cuda.init()
        with process_gpu_memory() as proc:
            preds = trainer.predict(cfg, Path(args.run) / "final", tune_rows)
    else:
        preds = trainer.predict(cfg, Path(args.run) / "final", tune_rows)
    if sorted(p["task_id"] for p in preds) != sorted(r["task_id"] for r in tune_rows):
        raise SystemExit("the predictions do not cover exactly the TUNE rows")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    write_jsonl(tmp, preds)
    tmp.replace(out)
    fb = sum(bool(p["fallback"]) for p in preds)
    rec = {"what": "TUNE predictions (Prompt 58 predict-tune); no truth read", "run": str(args.run),
           "run_manifest_sha256": sha256_file(Path(args.run) / "run_manifest.json"),
           "adapter_sha256": man["adapter_sha256"], "head_sha256": man.get("head_sha256"),
           "config": {k: getattr(cfg, k) for k in ("model_path", "target_mode", "quant4", "max_prompt_tokens", "data")},
           "data_sha256": man["data_sha256"], "readout": "answer text (greedy, max 8 new tokens; fallback b)"
           if cfg.target_mode == "text" else "value head", "device": device, "n": len(preds), "fallbacks": fb,
           "fallback_rate": fb / max(1, len(preds)), "pred_file": str(out), "pred_sha256": sha256_file(out),
           "wall_seconds": round(time.time() - t0, 1), "process_gpu_memory": proc,
           "code_commit": git_commit(ROOT)}
    with open(man_out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True, default=str))
    print(len(preds), "TUNE predictions;", fb, "fallbacks ->", out)
    return 0


def _tune_inputs(args):
    from implied.distill import build, tunetruth as TT

    # the distill dataset holds TRAIN and TUNE in one file: one guarded read, then split (check_rows needs targets
    # on TRAIN rows only)
    if args.data == args.tune_data:
        train_rows, tune_rows = TT.split_rows(D.load_rows(args.data))
    else:
        train_rows = D.load_rows(args.data, split="train")
        tune_rows = D.load_rows(args.tune_data, split="tune", require_targets=False)
    meta = json.loads(Path(args.contexts_tune).read_text(encoding="utf-8"))
    return train_rows, tune_rows, build.load_context_rows(args.contexts_tune), meta


def cmd_freeze_tune(args) -> int:
    """Step 1 of the TUNE eval (implied.distill.tunetruth): hash the TUNE predictions and the OOF files and check
    the OOF provenance, BEFORE any TUNE truth is read."""
    from implied.distill import tunetruth as TT

    train_rows, tune_rows, ctx, _ = _tune_inputs(args)
    rec = TT.freeze_inputs(args.main_manifest, args.tune_pred, args.oof, train_rows, tune_rows, args.freeze,
                           data_path=args.data, tune_data_path=args.tune_data, contexts_path=args.contexts_tune,
                           ctx_rows=ctx, previous_freeze=args.previous_freeze)
    print(json.dumps(rec, indent=1, sort_keys=True))
    return 0


def cmd_tune_truth(args) -> int:
    """Step 2: TUNE truth through the scorer gate and load_truths on the TUNE window world (D-54 markets removed)."""
    from implied.distill import candidate as CD, tunetruth as TT

    _look_gate(args)
    TT.require_committed([args.freeze])  # the freeze is in git before any truth is read
    _, tune_rows, ctx, meta = _tune_inputs(args)
    CD.check_tune_rows(tune_rows, c1_root=args.c1_root)  # else select_final would refuse the candidate after its look
    rec = TT.record_tune_truth(ctx, meta, tune_rows, args.kalshi_db, freeze_path=args.freeze,
                               contexts_path=args.contexts_tune, tune_data_path=args.tune_data,
                               truth_path=args.tune_truth, record_path=args.truth_record, log_path=args.eval_log,
                               tune_pred_path=args.tune_pred, oof_paths=args.oof, data_path=args.data)
    print(rec["n"], "TUNE truths ->", args.tune_truth, rec["truth_sha256"], "record ->", args.truth_record)
    return 0


def cmd_evaluate(args) -> int:
    """Step 3: TUNE report (lambda on the TRAIN OOF predictions; KL vs B and vs v1.2; event-clustered bootstrap) on
    all TUNE tasks and the "sensitivity (D-74)". Refuses predictions or OOF files that changed after the freeze, a
    truth file without a matching record, and an existing report; every run is appended to --eval-log."""
    from implied.distill import tunetruth as TT

    _look_gate(args)
    # the truth record and every earlier look are committed before this look (append-only log, one commit per look)
    TT.require_committed([args.freeze, args.truth_record, args.eval_log])
    train_rows, tune_rows, ctx, _ = _tune_inputs(args)
    res = TT.evaluate_logged(train_rows, tune_rows, ctx, freeze_path=args.freeze, tune_pred_path=args.tune_pred,
                             oof_paths=args.oof, truth_path=args.tune_truth, record_path=args.truth_record,
                             contexts_path=args.contexts_tune, tune_data_path=args.tune_data, data_path=args.data,
                             report_path=args.report, log_path=args.eval_log)
    print(json.dumps({k: v for k, v in res.items() if k != "sensitivity (D-74)"}, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in res["sensitivity (D-74)"].items() if k != "excluded_task_ids"}, indent=1, sort_keys=True))
    return 0


def _check_log(args) -> None:
    """Every TUNE truth read and evaluate run goes to the one looks log (rereview_tune MUST 3)."""
    from implied.distill import tunetruth as TT

    if Path(args.eval_log).resolve() != TT.LOOKS_LOG.resolve():
        raise SystemExit(f"--eval-log must be {TT.LOOKS_LOG} (every TUNE look is counted in one log)")


def _look_gate(args) -> None:
    """The checks every command that opens TUNE truth makes itself, so running it without tune_candidate.ps1 skips none
    of them: the one log, a committed and pushed guard state, and code an independent review cleared."""
    from implied.distill import candidate as CD

    _check_log(args)
    CD.check_guard_state()
    CD.check_cleared(args.cleared)


def cmd_stats(args) -> int:
    import numpy as np
    from implied.distill import trainer

    model = resolve_model(args.model)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    rows = D.load_rows(args.data, require_targets=False)
    n = [len(trainer.encode_row(tok, r, "soft", with_answer=False)["ids"]) for r in rows]
    q = np.percentile(n, [0, 50, 90, 99, 100])
    print(json.dumps({"rows": len(n), "min": q[0], "p50": q[1], "p90": q[2], "p99": q[3], "max": q[4],
                      "over_4096": int(sum(x > 4096 for x in n)), "over_3072": int(sum(x > 3072 for x in n))}))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "supervise", "predict", "stats"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen3-1.7B", help="snapshot dir or org/name in the offline hf-cache")
        p.add_argument("--data", required=True)
        if name != "stats":
            p.add_argument("--out", default="runs/distill/run")
            p.add_argument("--target-mode", choices=("soft", "text"), default="soft")
            p.add_argument("--target-source", default="realised_t7")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--lora-r", type=int, default=16)
            p.add_argument("--lr", type=float, default=1e-4)
            p.add_argument("--head-lr", type=float, default=1e-3)
            p.add_argument("--epochs", type=float, default=2.0)
            p.add_argument("--max-steps", type=int, default=0)
            p.add_argument("--micro-batch", type=int, default=1)
            p.add_argument("--grad-accum", type=int, default=16)
            p.add_argument("--max-prompt-tokens", type=int, default=4096)
            p.add_argument("--skip-overlong", action="store_true")
            p.add_argument("--save-every", type=int, default=50)
            p.add_argument("--warmup-steps", type=int, default=10)
            p.add_argument("--fold", type=int, default=-1)
            p.add_argument("--folds", type=int, default=0)
            p.add_argument("--fold-seed", type=int, default=0)
            p.add_argument("--device", choices=("auto", "cpu"), default="auto")
            p.add_argument("--limit-rows", type=int, default=0, help="smoke tests only")
            p.add_argument("--no-grad-checkpointing", action="store_true")
            p.add_argument("--quant4", action="store_true", help="NF4 base for the 4B on 10 GiB (not yet run on the GPU)")
            p.add_argument("--min-free-gib", type=float, default=MIN_FREE_GIB)
        if name == "predict":
            p.add_argument("--adapter", required=True)
            p.add_argument("--split", choices=("train", "tune"), default="")
            p.add_argument("--pred-out", required=True)
    def tune_common(p, truth_out=False):
        p.add_argument("--data", required=True, help="dataset file with the TRAIN rows")
        p.add_argument("--tune-data", required=True)
        p.add_argument("--contexts-tune", required=True, help="the TUNE clue-only contexts (D-74 rule, window)")
        p.add_argument("--freeze", required=True, help="the inputs-freeze JSON (written by freeze-tune)")
        p.add_argument("--tune-truth", required=True, help="JSON {task_id: price at as-of + 7 d} (written by tune-truth)"
                       if not truth_out else "where to write the TUNE truth JSON; must not exist")
        p.add_argument("--truth-record", required=True, help="the truth record JSON (written once by tune-truth, "
                       "checked by evaluate); commit it")
        p.add_argument("--eval-log", default=str(ROOT / "eval" / "qwen_train1" / "tune_looks.log"),
                       help="the append-only looks log (only eval/qwen_train1/tune_looks.log is accepted); commit it "
                       "after each look")
        p.add_argument("--oof", nargs="+", required=True, help="the K = 3 oof_fold*.jsonl files (checked vs the freeze)")
        p.add_argument("--tune-pred", required=True, help="the TUNE predictions (checked vs the freeze)")
        p.add_argument("--cleared", default="", help="full 40-hex SHA of the commit an independent review cleared; "
                       "without it the command refuses")

    p = sub.add_parser("predict-oof")
    p.add_argument("--fold-run", required=True, help="a finished fold run folder (run_manifest.json, final/)")
    p.add_argument("--form", choices=("Q", "Q0"), default="Q0")
    p.add_argument("--device", choices=("auto", "cpu"), default="auto")
    p.add_argument("--pred-out", default="", help="default <fold-run>/oof_q0_fold<k>.jsonl (Q0) or oof_fold<k>.jsonl")
    p = sub.add_parser("lambda-q0")
    p.add_argument("--data", required=True, help="the data file of the main run (hash-checked)")
    p.add_argument("--main-manifest", required=True)
    p.add_argument("--oof-q0", nargs="+", required=True, help="the K = 3 oof_q0_fold<k>.jsonl files")
    p.add_argument("--report", required=True)
    p = sub.add_parser("predict-tune")
    p.add_argument("--run", required=True, help="a finished main (all-TRAIN) run folder: run_manifest.json, final/")
    p.add_argument("--pred-out", required=True, help="output JSONL; must not exist")
    p.add_argument("--device", choices=("auto", "cpu"), default="auto")
    p.add_argument("--min-free-gib", type=float, default=MIN_FREE_GIB)
    p = sub.add_parser("freeze-tune")
    p.add_argument("--data", required=True)
    p.add_argument("--tune-data", required=True)
    p.add_argument("--contexts-tune", required=True)
    p.add_argument("--main-manifest", required=True, help="run_manifest.json of the adapter that made --tune-pred")
    p.add_argument("--tune-pred", required=True)
    p.add_argument("--oof", nargs="+", required=True, help="the K = 3 oof_fold*.jsonl files")
    p.add_argument("--freeze", required=True, help="output JSON; must not exist")
    p.add_argument("--previous-freeze", default=None, help="the format-1 freeze of the same run: the new freeze is "
                   "refused unless its prediction, OOF and data hashes are identical")
    p = sub.add_parser("tune-truth")
    tune_common(p, truth_out=True)
    p.add_argument("--kalshi-db", default=r"E:\priced-in-pc\kalshi.db")
    p.add_argument("--c1-root", default=r"E:\priced-in-pc\priced-in-ddata", help="where the paths in C1's freeze point")
    p = sub.add_parser("evaluate")
    tune_common(p)
    p.add_argument("--report", required=True, help="output JSON; must not exist")
    return ap


def main() -> int:
    args = parser().parse_args()
    return {"train": cmd_train, "supervise": cmd_supervise, "predict": cmd_predict, "predict-tune": cmd_predict_tune,
            "evaluate": cmd_evaluate,
            "freeze-tune": cmd_freeze_tune, "tune-truth": cmd_tune_truth,
            "predict-oof": cmd_predict_oof, "lambda-q0": cmd_lambda_q0,
            "stats": cmd_stats}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
