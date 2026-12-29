"""Plan of the C2-C5 GPU queue (Prompt 43; run by scripts/distill/queue_c2c5.ps1, which never runs a TUNE step).

Reads the registered candidates (eval/qwen_test/candidates.json, SHA-256 pinned, D-73) and prints, as JSON, for each
of C2, C3, C4, C5 in that order: readiness (what is missing, if anything), its runtime condition, the data file, and the
exact ``train.py supervise`` command of its main run and of its K = 3 event-fold OOF runs (D-71), with C1's
hyper-parameters (scripts/distill/train.ps1 and Prompt 31's run_oof.ps1) and the registered seed and fold seed. Each run
writes to its own folder ``<runs-root>/<id>/{main,oof0,oof1,oof2}``. With ``--c1-main`` it also estimates wall time
from C1's measured seconds per step (read-only).

No command in the plan is a TUNE prediction, a TUNE truth read, a freeze or an evaluation: ``check_no_tune`` refuses it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.distill import data as D  # noqa: E402
from implied.distill.manifest import sha256_file  # noqa: E402

CANDIDATES = ROOT / "eval" / "qwen_test" / "candidates.json"
CANDIDATES_SHA256 = "3870f5974b2ec049cf4bf9e9c54cc68f79d67200a195e2f20aa9fb67c8549b94"
KPM_REPORT = ROOT / "eval" / "qwen_c2c5" / "dataset_kpm.report.json"
KALSHI_SHA256 = "35dbc72bf46a2f6e35552f8191ec02d1dd78ca9173effdc81ade992935f8b0f1"  # Prompt 30 dataset.jsonl (C1's)
ORDER = ("C2", "C3", "C4", "C5")
MIN_FREE_GIB = 8.5
SPILL_MIB = 512  # C4/C5 "when": the NF4 run fits without a shared-memory spill over 512 MiB
PY = r"E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"
HUB = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub")
# C1's hyper-parameters, exactly as scripts/distill/train.ps1 (main) and run_oof.ps1 (folds) pass them
HYPER = {"--target-source": "realised_t7", "--lora-r": "16", "--lr": "1e-4", "--head-lr": "1e-3", "--epochs": "2",
         "--micro-batch": "1", "--grad-accum": "16", "--warmup-steps": "10", "--save-every": "50"}
FORBIDDEN = ("evaluate", "tune-truth", "freeze-tune", "predict", "--split", "--tune-truth", "--tune-data", "--tune-pred")
BNB_PIP = (rf"{PY} -m pip install bitsandbytes==0.50.2", "risk: changes the shared venv every worktree uses; a wheel "
           "without a CUDA 13.x library fails only at the first GPU load. Not installed by this prompt.")


class PlanError(ValueError):
    pass


def load_candidates(path=CANDIDATES, sha=CANDIDATES_SHA256) -> dict:
    got = sha256_file(path)
    if sha and got != sha:
        raise PlanError(f"{path} hash {got} is not the registered {sha}")
    reg = json.loads(Path(path).read_text(encoding="utf-8"))
    if reg.get("status") != "registered":
        raise PlanError("candidates.json is not registered")
    note = reg["note"]
    seed, fold_seed, k = (re.search(p, note) for p in (r"\(seed (\d+)\)", r"\(fold_seed (\d+)\)", r"K = (\d+)"))
    if not (seed and fold_seed and k):
        raise PlanError("candidates.json note does not state the seed, fold seed and K")
    return {"seed": int(seed.group(1)), "fold_seed": int(fold_seed.group(1)), "k": int(k.group(1)),
            "candidates": {c["id"]: c for c in reg["candidates"]}}


def check_no_tune(args) -> None:
    bad = [a for a in args if a in FORBIDDEN]
    if bad:
        raise PlanError(f"a queue command may not hold {bad}: no TUNE step runs in the queue")


def run_args(c: dict, data: str, out: str, seed: int, fold=None, folds=None, fold_seed=None,
             min_free_gib=MIN_FREE_GIB) -> list:
    a = ["-B", r"scripts\distill\train.py", "supervise", "--model", c["model"], "--data", data, "--out", out,
         "--target-mode", c["target_mode"], "--seed", str(seed)]
    for key, val in HYPER.items():
        a += [key, val]
    a += ["--max-prompt-tokens", str(c["max_prompt_tokens"]), "--min-free-gib", str(min_free_gib)]
    if c.get("quant4"):
        a.append("--quant4")
    if fold is not None:
        a += ["--fold", str(fold), "--folds", str(folds), "--fold-seed", str(fold_seed)]
    check_no_tune(a)
    return a


def snapshot(model: str):
    snaps = sorted((HUB / f"models--{model.replace('/', '--')}" / "snapshots").glob("*"))
    return str(snaps[-1]) if snaps else None


def steps(n_rows: int, epochs=2.0, micro=1, accum=16) -> int:
    """``trainer.plan_steps`` without torch (a test checks they agree)."""
    return max(1, math.ceil(epochs * n_rows / (micro * accum)))


def fold_sizes(rows, k: int, fold_seed: int) -> dict:
    """TRAIN rows used by the main run and by each fold run (``trainer.select_rows`` without torch)."""
    train = [r for r in rows if r["split"] == "train" and r["target_source"] == "realised_t7"]
    fold_of = D.event_folds(train, k, fold_seed)
    return {"main": len(train), **{f"oof{i}": sum(fold_of[r["event_id"]] != i for r in train) for i in range(k)}}


def c1_timing(c1_main) -> dict:
    """Seconds per optimiser step of C1's main run and its fold runs, and minutes from a fold's done.json to its OOF
    file (model reload + prediction), read from their logs (read-only). Empty when C1's logs are absent."""
    out = {}
    c1_main = Path(c1_main)
    for name, d in [("main", c1_main)] + [(f"oof{k}", Path(f"{c1_main}_oof{k}")) for k in range(3)]:
        log = d / "train_log.jsonl"
        if not log.exists():
            continue
        last = json.loads([x for x in log.read_text(encoding="utf-8").splitlines() if x.strip()][-1])
        out[name] = {"steps": last["step"], "of": last["of"], "s_per_step": round(last["elapsed_s"] / last["step"], 2)}
        oof = d / f"oof_fold{name[-1]}.jsonl"
        if name != "main" and oof.exists() and (d / "done.json").exists():
            out[name]["oof_predict_min"] = round((oof.stat().st_mtime - (d / "done.json").stat().st_mtime) / 60, 1)
    return out


def estimate(c: dict, sizes: dict, timing: dict) -> dict:
    if c.get("quant4") or c["params_b"] != 1.7:
        return {"minutes": None, "why": "unknown: no 4B NF4 run has been measured (C1's s/step is the 1.7B bf16)"}
    if "main" not in timing:
        return {"minutes": None, "why": "unknown: C1's log is not there"}
    folds = [v["s_per_step"] for k, v in timing.items() if k != "main"]
    fold_sps = sum(folds) / len(folds) if folds else timing["main"]["s_per_step"]
    pred = [v["oof_predict_min"] for k, v in timing.items() if k != "main" and "oof_predict_min" in v]
    pred_min = max(pred) if pred else 2.0
    st = {k: steps(n) for k, n in sizes.items()}
    mins = st["main"] * timing["main"]["s_per_step"] / 60 + sum(
        st[k] * fold_sps / 60 + pred_min for k in st if k != "main") + 1.5 * len(st)  # + ~1.5 min model load per run
    why = (f"C1: main {timing['main']['s_per_step']} s/step, folds {fold_sps:.2f} s/step, OOF predict {pred_min} min; "
           f"steps {st}")
    if c["target_mode"] == "text":
        why += "; text mode: OOF predictions decode up to 8 tokens per row (not measured, a few extra minutes per fold)"
    return {"minutes": round(mins), "why": why, "steps": st}


def readiness(c: dict, data: str, data_sha: str) -> list:
    needs = []
    caps = {"max_clues": D.MAX_CLUES, "question_chars": D.QUESTION_CHARS, "target_chars": D.TARGET_CHARS}
    if c["caps"] != caps:
        needs.append(f"caps {c['caps']} are not the module constants {caps}")
    if c["max_prompt_tokens"] != 4096:
        needs.append("max_prompt_tokens is not 4096")
    if not snapshot(c["model"]):
        needs.append(f"{c['model']} is not in the offline hf-cache {HUB} (download not allowed here)")
    if not Path(data).exists():
        needs.append(f"data {data} does not exist")
    elif sha256_file(data) != data_sha:
        needs.append(f"data {data} hash differs from {data_sha}")
    if c.get("quant4"):
        if importlib.util.find_spec("bitsandbytes") is None:
            needs.append(f"bitsandbytes missing: {BNB_PIP[0]} ({BNB_PIP[1]})")
    return needs


def plan(kalshi_data: str, kpm_data: str, runs_root: str, c1_main=None, candidates=CANDIDATES,
         candidates_sha=CANDIDATES_SHA256, kpm_report=KPM_REPORT, kalshi_sha=KALSHI_SHA256, only=ORDER) -> dict:
    reg = load_candidates(candidates, candidates_sha)
    kpm_sha = json.loads(Path(kpm_report).read_text(encoding="utf-8"))["sha256"] if Path(kpm_report).exists() else None
    timing = c1_timing(c1_main) if c1_main else {}
    rows_cache: dict = {}
    out = {"candidates_sha256": candidates_sha, "seed": reg["seed"], "fold_seed": reg["fold_seed"], "k": reg["k"],
           "min_free_gib": MIN_FREE_GIB, "spill_mib": SPILL_MIB, "c1_timing": timing, "order": list(only),
           "candidates": []}
    for cid in only:
        c = reg["candidates"][cid]
        pm = bool(c["polymarket_train"])
        data, data_sha = (kpm_data, kpm_sha) if pm else (kalshi_data, kalshi_sha)
        needs = readiness(c, data, data_sha) if data_sha else [f"no report {kpm_report}: build the C3/C5 data first "
                                                               "(scripts/distill/build_dataset_kpm.py)"]
        cond = {"C3": "Polymarket TRAIN rows land and pass the D-54 guard (checked: the concat file and its report)",
                "C4": f"every NF4 run fits without a shared-memory spill over {SPILL_MIB} MiB (watched by the queue)",
                "C5": "C3 ready and the C4 spill condition held (C4 finished with no spill)"}.get(cid, "always")
        base = Path(runs_root) / cid
        runs = [{"name": "main", "out": str(base / "main"), "args": run_args(c, data, str(base / "main"), reg["seed"])}]
        runs += [{"name": f"oof{k}", "out": str(base / f"oof{k}"),
                  "args": run_args(c, data, str(base / f"oof{k}"), reg["seed"], k, reg["k"], reg["fold_seed"])}
                 for k in range(reg["k"])]
        est = {"minutes": None, "why": "not ready"}
        if not needs:
            if data not in rows_cache:
                rows_cache[data] = fold_sizes(D.load_rows(data), reg["k"], reg["fold_seed"])
            est = estimate(c, rows_cache[data], timing)
            for r in runs:
                r["steps"] = steps(rows_cache[data][r["name"]])
        out["candidates"].append({"id": cid, "model": c["model"], "target_mode": c["target_mode"],
                                  "polymarket_train": pm, "quant4": bool(c.get("quant4")), "data": data,
                                  "data_sha256": data_sha, "ready": not needs, "needs": needs, "condition": cond,
                                  "after": ["C3", "C4"] if cid == "C5" else [], "watch_spill": bool(c.get("quant4")),
                                  "runs": runs, "estimate": est})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kalshi-data", default=r"E:\priced-in-pc\priced-in-ddata\runs\distill_data\dataset.jsonl")
    ap.add_argument("--kpm-data", default=str(ROOT / "runs" / "qwen_c" / "data" / "dataset_kpm.jsonl"))
    ap.add_argument("--runs-root", default=str(ROOT / "runs" / "qwen_c"))
    ap.add_argument("--c1-main", default=r"E:\priced-in-pc\priced-in-ddata\runs\distill_data\v1_17b_soft_realised")
    ap.add_argument("--only", nargs="+", default=list(ORDER), choices=ORDER)
    a = ap.parse_args(argv)
    only = tuple(c for c in ORDER if c in a.only)
    print(json.dumps(plan(a.kalshi_data, a.kpm_data, a.runs_root, a.c1_main, only=only), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
