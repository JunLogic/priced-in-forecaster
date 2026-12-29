"""Reads the finished dataset. Trainers, baselines and plots must go through this module.

    rows = load_rows("train")                  # with headlines
    rows = load_rows("train", news=False)      # the version without headlines (same rows, same order)
    y = load_labels("train")                   # {row_id: {"outcome": 0 or 1, "settled_ts": ..., "p7": ...}}

The answers of the test questions are locked. Only the final scorer may read them, and it must say so: ``final_look=True``. The plan
allows one look (TRAINING_PLAN.md, section 10).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATA = Path("E:/priced-in-pc/model_data/outcome-v1")
LOCKED = "test_LOCKED"
SPLITS = ("train", "tune", "test")


class LockedTestError(PermissionError):
    """Somebody other than the final scorer tried to read the test answers."""


def _open(path: Path, final_look: bool = False) -> bytes:
    path = Path(path)
    if LOCKED.lower() in {x.lower() for x in (*path.parts, *path.resolve().parts)} and final_look is not True:
        raise LockedTestError(f"{path.name} holds answers of the test questions. Only the final scorer reads it, once, with final_look=True.")
    return path.read_bytes()


def read_jsonl(path, final_look: bool = False) -> list[dict]:
    return [json.loads(x) for x in _open(Path(path), final_look).decode("utf-8").split("\n") if x]


def _check(split: str) -> str:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    return split


def load_rows(split: str, news: bool = True, data: Path = DATA) -> list[dict]:
    """The rows of a split: no outcome and no price of the question itself is in them."""
    return read_jsonl((Path(data) / "with_headlines" if news else Path(data)) / f"rows_{_check(split)}.jsonl")


def _side(kind: str, split: str, final_look: bool, data: Path) -> dict:
    folder = Path(data) / LOCKED if _check(split) == "test" else Path(data)
    return {r["row_id"]: r for r in read_jsonl(folder / f"{kind}_{split}.jsonl", final_look)}


def load_labels(split: str, final_look: bool = False, data: Path = DATA) -> dict:
    """{row_id: {outcome, settled_ts, and for training p7}}."""
    return _side("labels", split, final_look, data)


def load_yardstick(split: str, final_look: bool = False, data: Path = DATA) -> dict:
    """{row_id: {own_price, price_ts, source}}: the market's own price. Never an input to a model."""
    return _side("yardstick", split, final_look, data)


def verify_hashes(data: Path = DATA) -> list[str]:
    """Files whose SHA-256 differs from the manifest (test answers are hashed, not read)."""
    bad = []
    for folder in (Path(data), Path(data) / "with_headlines"):
        if (folder / "manifest.json").exists():
            for name, want in json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["files_sha256"].items():
                if hashlib.sha256((folder / name).read_bytes()).hexdigest() != want:
                    bad.append(str(folder / name))
    return bad
