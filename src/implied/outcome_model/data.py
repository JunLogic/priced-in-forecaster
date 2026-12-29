"""Reading the outcome dataset, with its guards. Every loader of this package goes through here.

* ``load_rows(folder, "train" | "tune")``: rows without outcomes; refuses a row that carries one.
* ``load_labels(folder, "train" | "tune")``: the answers, kept apart. There is no way to ask for the test's.
* ``load_test_rows(folder)``: test *questions* only, for the final predictions.

A file whose hash is not the one in ``manifest.json`` is refused, so a half-written dataset cannot be trained on.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Iterable, Optional, Sequence

from implied.distill.manifest import sha256_file
from implied.forecaster import exclusions

__all__ = ["DataError", "SPLITS", "load_rows", "load_labels", "load_test_rows", "load_yardstick", "check_rows",
           "manifest_hash", "hash_int", "cluster_folds", "PROMPT_FIELDS", "version_of", "primary"]

# split -> first as_of, last deadline, last day of settlement (plan, section 4)
SPLITS = {"train": (date(2025, 9, 1), date(2026, 6, 30), date(2026, 7, 7)),
          "tune": (date(2026, 7, 8), date(2026, 8, 31), date(2026, 9, 7)),
          "test": (date(2026, 9, 8), date(2026, 11, 30), date(2026, 11, 30))}
PROMPT_FIELDS = ("prompt", "prompt_nonews", "prompt_plain")
REQUIRED = ("row_id", "market_id", "event_id", "cluster_id", "split", "topic", "primary", "as_of", "deadline",
            "horizon_days", "features", "weight", *PROMPT_FIELDS)
# nothing that tells the answer may stand in a rows file (spec, section 4)
FORBIDDEN = ("outcome", "result", "own_price", "settled_ts", "settlement_ts", "expiration_value", "close_time", "p7", "label",
             "last_price")


class DataError(ValueError):
    """The dataset breaks a guard. Never catch it and go on."""


def hash_int(purpose: str, ident: str) -> int:
    """The dataset's own hash rule: SHA-256 of ``outcome-v1|purpose|id``, first 12 hex digits."""
    return int(hashlib.sha256(f"outcome-v1|{purpose}|{ident}".encode()).hexdigest()[:12], 16)


def _read_jsonl(path: Path) -> list:
    if any("locked" in part.lower() for part in Path(path).parts):
        raise DataError(f"{path}: the locked test answers are read by the final scorer only")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def manifest_hash(folder, name: str) -> Optional[str]:
    """The SHA-256 that manifest.json gives for a file of the dataset (``files_sha256``; the locked files under their folder)."""
    files = json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))["files_sha256"]
    return next((h.lower() for k, h in files.items() if k.split("/")[-1] == name), None)


def _checked(folder, name: str) -> Path:
    path = Path(folder) / name
    want = manifest_hash(folder, name)
    if want is None:
        raise DataError(f"{folder}: manifest.json has no hash for {name}")
    if sha256_file(path) != want:
        raise DataError(f"{path} is not the file the manifest describes")
    return path


def _day(text) -> date:
    return date.fromisoformat(str(text)[:10])


def check_rows(rows: Sequence[dict], split: str, where: str = "rows") -> None:
    lo, hi, _ = SPLITS[split]
    seen: set = set()
    per_event: dict = defaultdict(list)
    cluster_of: dict = {}
    for r in rows:
        rid = r.get("row_id")
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise DataError(f"{where}: {rid}: missing {missing}")
        found = [k for k in FORBIDDEN if k in r or k in r["features"]]
        if found:
            raise DataError(f"{where}: {rid}: carries {found}, which may give the answer away")
        if rid in seen:
            raise DataError(f"{where}: {rid} appears twice")
        seen.add(rid)
        if r["split"] != split:
            raise DataError(f"{where}: {rid} belongs to {r['split']}, not {split}")
        a, d = _day(r["as_of"]), _day(r["deadline"])
        if not (lo <= a < d <= hi):
            raise DataError(f"{where}: {rid}: dates {a} to {d} are outside {split} ({lo} to {hi})")
        if cluster_of.setdefault(r["event_id"], r["cluster_id"]) != r["cluster_id"]:
            raise DataError(f"{where}: event {r['event_id']} is in two clusters")
        per_event[r["event_id"]].append(r)
    for e, rs in per_event.items():
        if any(abs(float(r["weight"]) - 1 / len(rs)) > 1e-6 for r in rs):
            raise DataError(f"{where}: event {e}: the weights are not 1 / {len(rs)}")
        if sum(int(r["primary"]) for r in rs) != 1:
            raise DataError(f"{where}: event {e} does not have exactly one official row")
    exclusions.check_rows([dict(r, event=r["event_id"]) for r in rows], where)  # D-54 / D-56


def load_rows(folder, split: str) -> list:
    if split not in ("train", "tune"):
        raise DataError(f"load_rows reads train or tune, not {split!r}")
    path = _checked(folder, f"rows_{split}.jsonl")
    rows = _read_jsonl(path)
    check_rows(rows, split, str(path))
    return rows


def load_test_rows(folder) -> list:
    """The test questions (no answers), for the predictions of the final look."""
    path = _checked(folder, "rows_test.jsonl")
    rows = _read_jsonl(path)
    check_rows(rows, "test", str(path))
    return rows


def _by_id(folder, name: str, rows: Iterable[dict], complete: bool) -> dict:
    path = _checked(folder, name)
    got = {}
    for x in _read_jsonl(path):
        if x["row_id"] in got:
            raise DataError(f"{path}: {x['row_id']} appears twice")
        got[x["row_id"]] = x
    want = {r["row_id"] for r in rows}
    if set(got) - want or (complete and want - set(got)):
        raise DataError(f"{path} does not belong to these rows ({len(want - set(got))} missing, {len(set(got) - want)} extra)")
    return got


def load_labels(folder, split: str, rows: Sequence[dict]) -> dict:
    """{row_id: {"outcome": 0 or 1, "settled_ts": ..., "p7": ...}}. Training rows and tuning rows only. The tuning answers
    are for ``looks.look`` and the calibration of amendment 1; training code never asks for them."""
    if split not in ("train", "tune"):
        raise DataError("only the training and tuning answers can be read here")
    got = _by_id(folder, f"labels_{split}.jsonl", rows, complete=True)
    import datetime as dt
    limit = dt.datetime.combine(SPLITS[split][2] + dt.timedelta(days=1), dt.time(), dt.timezone.utc).timestamp()
    for rid, x in got.items():
        if x["outcome"] not in (0, 1):
            raise DataError(f"{rid}: outcome {x['outcome']!r}")
        if not x.get("settled_ts") or float(x["settled_ts"]) >= limit:
            raise DataError(f"{rid}: settled after the last day of {split}")
        if split == "tune" and x.get("p7") is not None:
            raise DataError(f"{rid}: a later price is stored for a tuning row")
    return got


def load_yardstick(folder, split: str, rows: Sequence[dict]) -> dict:
    if split not in ("train", "tune"):
        raise DataError("only the training and tuning prices can be read here")
    got = _by_id(folder, f"yardstick_{split}.jsonl", rows, complete=False)
    return {k: float(v["own_price"]) for k, v in got.items() if v.get("own_price") is not None}


def cluster_folds(rows: Sequence[dict], k: int = 5) -> dict:
    """{cluster_id: fold}. Whole clusters, in hash order, each to the fold with the fewest rows so far."""
    size: dict = defaultdict(int)
    for r in rows:
        size[r["cluster_id"]] += 1
    load, out = [0] * k, {}
    for c in sorted(size, key=lambda c: (hash_int("fold", str(c)), str(c))):
        i = min(range(k), key=lambda j: (load[j], j))
        out[c] = i
        load[i] += size[c]
    return out


def primary(rows: Sequence[dict]) -> list:
    return [r for r in rows if int(r["primary"]) == 1]


def version_of(folder) -> str:
    """Short name of a dataset build: the start of the hash over its rows files' hashes (test questions included)."""
    hs = [manifest_hash(folder, f"rows_{s}.jsonl") or "-" for s in ("train", "tune", "test")]
    return hashlib.sha256("|".join(hs).encode()).hexdigest()[:8]
