"""The frozen forecasters of the live log, their versions and the hash that names each version.

B: per-stratum base rate (``eval/signal_confirm/b_fit.json``: Kalshi pre-September tasks, D-64e; Polymarket targets use the
pm.db train base rates that file keeps as ``sensitivity_pm_train_b``). V12: heuristic v1.2 exactly as frozen at d20cf8a.
HP / HP0: the frozen Haiku prompts of ``confirm/frozen.py`` (HP shows the labelled clues, HP0 none). P0: the market's own
price at the as-of (no change), kept as the reference every forecast must beat; it makes no forecast of its own.
No arm reads anything after the as-of.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..confirm import frozen
from ..forecaster.shrinkage import SHRINK_CONFIGS

ROOT = Path(__file__).resolve().parents[3]
B_FIT = ROOT / "eval" / "signal_confirm" / "b_fit.json"
STRATA = ("ladder", "siblings", "isolated", "hidden-event")
# git blob ids at d20cf8a (checked by scripts/shrinkage/freeze.py and again here)
FROZEN_BLOBS = {"src/implied/forecaster/shrinkage.py": "6d17a1cce2897ab18bb2ce42bbe1c60974014756",
                "src/implied/forecaster/policies.py": "ef436c37c697fde3d4d4c74a00c21dd93be2403b"}
V12_COMMIT = "d20cf8a33ce44d8054dfcf5e9d55d4e84111d957"


def git_blob_id(path) -> str:
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_v12_frozen(root: Path = ROOT) -> dict:
    got = {rel: git_blob_id(root / rel) for rel in FROZEN_BLOBS}
    bad = {rel: g for rel, g in got.items() if g != FROZEN_BLOBS[rel]}
    if bad:
        raise RuntimeError(f"heuristic v1.2 files differ from {V12_COMMIT[:7]}: {bad}")
    return got


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest().upper()


def load_b(path=B_FIT) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"kalshi": {s: float(d["b"][s]) for s in STRATA},
            "polymarket": {s: float(d["sensitivity_pm_train_b"][s]) for s in STRATA}}


def versions(b: dict) -> dict:
    """{arm: (arm_version string, description)}; the version string ends in the first 16 hex of the description's hash."""
    cfg = SHRINK_CONFIGS["v1.2"]
    desc = {
        "B": {"rule": "per-stratum base rate", "b": b},
        "V12": {"policy": "HeuristicPolicy('v1.2')", "commit": V12_COMMIT, "blobs": FROZEN_BLOBS,
                "config": {"form": cfg.form, "anchor": cfg.anchor, "scope": cfg.scope, "params": cfg.params,
                           "base_rates": cfg.base_rates}, "context": "clue-only (D-64b)", "k": 20},
        "P0": {"rule": "no change: the market price at the as-of (D-49 rule price)"},
    }
    for arm in frozen.ARMS:
        desc[arm] = {"prompt_version": frozen.PROMPT_VERSION, "model": frozen.MODEL, "effort": frozen.EFFORT,
                     "system": frozen.SYSTEM, "intro": frozen.INTRO, "reference": frozen.REFERENCE,
                     "command": frozen.command("claude.exe"), "batch": frozen.BATCH, "b": b,
                     "clues": "none" if arm == "HP0" else "labelled CLUE pairs (labels-v1 compact, Haiku)"}
    return {arm: (f"{arm}:{sha(d)[:16]}", d) for arm, d in desc.items()}


def base_rate(b: dict, venue: str, stratum: str) -> float:
    return b[venue][stratum]
