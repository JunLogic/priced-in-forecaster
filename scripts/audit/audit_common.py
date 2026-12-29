"""Shared helpers for the train-data audit (docs/build/DATA_AUDIT.md). TRAIN ONLY. DESCRIPTIVE.

Rules enforced here:
- pm.db is opened read-only by full path; SHA-256 is checked before and after every script (``check_db``).
- Only the registered D-32 *train* task file is ever loaded (``load_train``); val and dev are never opened.
- Prices are read only through forecaster.world.View (``build_candidates.py``). Market.outcome is never read.
- Everything random takes a seed (bootstrap seed 0, folds seed 0).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "spikes" / "mc"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from mc_common import (STRATA, V12_BASE, V12_LAMBDA, boot_ci, cluster_draws, event_folds, kl_vec, logit,  # noqa: E402,F401
                       out_json, rho_boot, sha256_file, shrink, sigmoid)

DB_PATH = r"E:\priced-in-pc\pm.db"  # read-only, never copied or modified (byte-identical to priced-in\pm.db)
DB_SHA256 = "1add9857231e88d4a045a86ad362a73c11d434c39d2d476ed58e62aea8be8bf5"
RUNS = REPO / "runs" / "audit"   # git-ignored per-task tables
EVAL = REPO / "eval" / "audit"   # committed aggregates
SFT_PATH = r"E:\priced-in-pc\priced-in\runs\sft\train_v1_d32\final_k20\sft_final.jsonl"  # read-only
SFT_SHA256_PREFIX, SFT_SHA256_SUFFIX = "6a182663", "c379"
N_BOOT, SEED = 2000, 0


def check_db() -> str:
    got = sha256_file(DB_PATH)
    if got.lower() != DB_SHA256:
        raise SystemExit(f"{DB_PATH}: SHA-256 {got} != expected {DB_SHA256}")
    return got.upper()


def open_world():
    from implied.data import MarketStore
    from implied.forecaster.world import World

    return World(MarketStore(DB_PATH, readonly=True))


def load_train():
    """The registered train task file only (SHA-256 checked by mc_common.load_split)."""
    from mc_common import load_split

    return load_split("train")


def ci(diff, clusters) -> dict:
    """Event-clustered percentile bootstrap (gates.cluster_bootstrap: 2,000 draws, seed 0)."""
    r = boot_ci(list(diff), list(clusters))
    return {"mean": float(r["mean"]), "lo": float(r["lo"]), "hi": float(r["hi"]), "n": int(len(diff))}


def fmt(c: dict, nd: int = 3) -> str:
    return f"{c['mean']:+.{nd}f} [{c['lo']:+.{nd}f}, {c['hi']:+.{nd}f}]"
