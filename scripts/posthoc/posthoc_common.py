"""Shared helpers for the post-hoc router / failure analyses. DESCRIPTIVE, not a gate (D-37: val and dev are design sets).

No model is loaded and nothing is generated: every number comes from per-task ``records.jsonl`` files the registered
scorer (``scripts/train_v1/g1g2.py score``) already wrote, plus deterministic CPU code (context builder, heuristic
policy, executor) reading pm.db read-only through ``forecaster.world.View``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "train_v1"))

from gpu_common import check_db, sha256_file  # noqa: E402,F401
from posthoc_guardrail import RULES, guard_record, load_event_map, load_records  # noqa: E402,F401

from implied.forecaster.gates import BOOT_SEED, N_BOOT, STRATA, cluster_bootstrap  # noqa: E402,F401

RECORDS = {  # (model, split) -> records written by the registered scorer (git-ignored)
    ("sft", "val"): "runs/g1g2/score_val_sft/records.jsonl",
    ("sft", "dev"): "runs/g1g2/score_dev_sft_G1/records.jsonl",
    ("grpo", "dev"): "runs/g1g2/score_dev_grpo_G2/records.jsonl",
}
MISSING = {("grpo", "val"): "GRPO (dd7ae0c2…e9b0) was only scored on dev (G2); no val records exist"}
TASK_TABLE = "runs/posthoc/task_table_{split}.jsonl"  # built by build_task_table.py (git-ignored)
SPLITS = ("val", "dev")
TIE = 1e-9
WIN = 0.01  # "beats the heuristic by > 0.01 nats"


def out_json(path: str, obj) -> None:
    p = REPO / path
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=False)
        f.write("\n")


def read_jsonl(path: str) -> list[dict]:
    with open(REPO / path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def arm_records(model: str, split: str, event_of: dict | None = None) -> list[dict] | None:
    """Per-task records for an arm, with ``d = kl_heuristic - kl_model`` (positive = model better than heuristic).

    ``nearest``: the copy-nearest baseline taken from the SFT records (``kl_model := kl_nearest``); the heuristic
    and nearest losses are identical across the scorer's records for a split (checked in build_task_table.py).
    ``sft_pguard``: SFT with the partition-only cross-event guardrail (D-39), via ``posthoc_guardrail.guard_record``.
    """
    if model == "nearest":
        base = load_records(str(REPO / RECORDS[("sft", split)]))
        recs = [dict(r, kl_model=r["kl_nearest"], p_model=r["p_nearest"]) for r in base]
    elif model == "sft_pguard":
        if event_of is None:
            raise ValueError("sft_pguard needs the event map")
        base = load_records(str(REPO / RECORDS[("sft", split)]))
        recs = [guard_record(r, event_of, RULES["partition"]) for r in base]
    else:
        if (model, split) not in RECORDS:
            return None
        recs = load_records(str(REPO / RECORDS[(model, split)]))
    for r in recs:
        r["d"] = r["kl_heuristic"] - r["kl_model"]
    return recs


def boot(values: Sequence[float], clusters: Sequence) -> dict:
    return cluster_bootstrap(list(values), list(clusters), N_BOOT, BOOT_SEED)


def db_path() -> str:
    return str(REPO / "pm.db")


def check_pm_db() -> str:
    return check_db(db_path())


def ensure_dir(path: str) -> None:
    os.makedirs(REPO / path, exist_ok=True)
