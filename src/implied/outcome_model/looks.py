"""The ledger of looks at the tuning answers: ``model_data\\looks.jsonl``, at most 30 lines (plan, sections 9 and 10).

This is the only code that joins forecasts to tuning answers. One line = one configuration with one file of forecasts. The
line holds the scores on the official rows (one per event), as made and after a two-number calibration that is
cross-fitted over five cluster folds. Scoring the same file again returns the old line and costs nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from . import calibrate, data
from .scoring import brier, paired_interval, scores

__all__ = ["LIMIT", "LEDGER", "LooksExhausted", "read", "look", "forecasts_hash", "compare"]

LIMIT = 30
LEDGER = Path(r"E:\priced-in-pc\model_data\looks.jsonl")


class LooksExhausted(RuntimeError):
    pass


def read(ledger=LEDGER) -> list:
    p = Path(ledger)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def forecasts_hash(p: Mapping[str, float]) -> str:
    return hashlib.sha256(json.dumps({k: round(float(v), 10) for k, v in p.items()}, sort_keys=True).encode()).hexdigest()


@contextmanager
def _locked(ledger: Path, wait_s: float = 60):
    lock, end = ledger.with_suffix(".lock"), time.time() + wait_s
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):
            if time.time() > end:
                raise SystemExit(f"{lock} is still there after {wait_s:.0f} s; if no other job is scoring, move it away")
            time.sleep(0.2)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        os.unlink(lock)


def look(folder, rows: list, forecasts: Mapping[str, float], config: str, rung: int, *, note: str = "",
         extra: Optional[dict] = None, ledger=LEDGER, dataset: str = "", raw: Optional[Mapping[str, float]] = None) -> dict:
    """Score one configuration on the tuning rows and write the line. ``rows`` = all tuning rows; ``forecasts`` must cover
    every official row, and may cover the others. ``dataset``: the version whose ladder this look belongs to, if the rows shown
    to the model come from another version (the headline arm). ``raw``: the same forecasts before clipping, the input of the
    cross-fitted calibration (amendment 5)."""
    ledger = Path(ledger)
    official = data.primary(rows)
    missing = [r["row_id"] for r in official if r["row_id"] not in forecasts]
    if missing:
        raise ValueError(f"{config}: {len(missing)} official tuning rows have no forecast, for example {missing[:2]}")
    pred_sha = forecasts_hash(forecasts)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with _locked(ledger):
        lines = read(ledger)
        for x in lines:
            if x["config"] == config and x["forecasts_sha256"] == pred_sha:
                return x
        if len(lines) >= LIMIT:
            raise LooksExhausted(f"all {LIMIT} looks at the tuning data are used; {config} is not scored")
        labels = data.load_labels(folder, "tune", rows)
        y = np.array([labels[r["row_id"]]["outcome"] for r in official])
        p = np.array([float(forecasts[r["row_id"]]) for r in official])
        q = calibrate.cross_fitted(official, p if raw is None else [float(raw[r["row_id"]]) for r in official], y)
        with_all = [r for r in rows if r["row_id"] in forecasts]
        line = {"look": len(lines) + 1, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "config": config, "rung": rung,
                "dataset": dataset or data.version_of(folder), "rows_version": data.version_of(folder), "forecasts_sha256": pred_sha, "data": "TUNING (not a test result)",
                "official": scores(p, y), "official_crossfit": scores(q, y), "crossfit_input": "forecasts as scored" if raw is None else "not clipped",
                "all_rows": scores([forecasts[r["row_id"]] for r in with_all],
                                   [labels[r["row_id"]]["outcome"] for r in with_all]),
                "note": note, **(extra or {})}
        with open(ledger, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(line, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return line


def compare(folder, rows: list, a: Mapping[str, float], b: Mapping[str, float]) -> dict:
    """Paired Brier difference a - b on the official tuning rows with the section 7 interval, for two forecasts that are
    both in the ledger already (so it shows nothing about a new configuration). Descriptive."""
    official = data.primary(rows)
    labels = data.load_labels(folder, "tune", rows)
    y = np.array([labels[r["row_id"]]["outcome"] for r in official], float)
    pa, pb = (np.clip([float(m[r["row_id"]]) for r in official], 0.01, 0.99) for m in (a, b))
    out = paired_interval((pa - y) ** 2 - (pb - y) ** 2, [r["cluster_id"] for r in official])
    return dict(out, brier_a=brier(pa, y), brier_b=brier(pb, y), data="TUNING, descriptive")
