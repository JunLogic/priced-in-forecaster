"""Versioned index snapshots (D-88.1). The frozen index is snapshot ``frozen-v1`` and is never written.

A snapshot is an index file plus a small registry entry ``<root>/snapshots/<id>/snapshot.json``:
``snapshot_id``, ``index_sha256`` (SHA-256 of the whole index file), ``index_bytes``, ``manifest_sha256``,
``covered_until`` (no document of the snapshot was first seen at/after it), ``base``, leak-check result.
Runners record ``snapshot_info()`` = ``(snapshot_id, index_sha256)`` in every record, and both arms of a comparison
query the same snapshot.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from . import config as C

INDEX_NAME = "index.sqlite"


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def snapshots_dir(root: Optional[Path] = None) -> Path:
    return Path(root or C.ROOT) / "snapshots"


def meta_path(snapshot_id: str, root: Optional[Path] = None) -> Path:
    return snapshots_dir(root) / snapshot_id / "snapshot.json"


def index_path(snapshot_id: Optional[str] = None, root: Optional[Path] = None) -> Path:
    """The index file of a snapshot. ``None`` / ``frozen-v1`` is ``<root>/index.sqlite``."""
    root = Path(root or C.ROOT)
    sid = snapshot_id or C.FROZEN_SNAPSHOT_ID
    if sid == C.FROZEN_SNAPSHOT_ID:
        return root / INDEX_NAME
    p = snapshots_dir(root) / sid / INDEX_NAME
    if not meta_path(sid, root).exists():
        raise FileNotFoundError(f"unknown or unfinished snapshot {sid!r} (no {meta_path(sid, root)})")
    return p


def _write_json_atomic(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def register_frozen(root: Optional[Path] = None, *, verify: bool = False) -> dict:
    """Registry entry of the frozen index. Hashed once; later calls trust the entry while size and mtime match
    (``verify=True`` always rehashes). Only writes under ``<root>/snapshots/``; the index and manifest are only read."""
    root = Path(root or C.ROOT)
    ip = root / INDEX_NAME
    st = ip.stat()
    mp = meta_path(C.FROZEN_SNAPSHOT_ID, root)
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        if not verify and m.get("index_bytes") == st.st_size and m.get("index_mtime_ns") == st.st_mtime_ns:
            return m
        if m.get("index_sha256") and sha256_file(ip) != m["index_sha256"]:
            raise RuntimeError("the FROZEN index changed (SHA-256 differs from its registry entry): refusing to use it")
        m.update(index_bytes=st.st_size, index_mtime_ns=st.st_mtime_ns)
        _write_json_atomic(mp, m)
        return m
    mf = root / "manifest.jsonl"
    m = {"snapshot_id": C.FROZEN_SNAPSHOT_ID, "index_file": INDEX_NAME, "index_sha256": sha256_file(ip),
         "index_bytes": st.st_size, "index_mtime_ns": st.st_mtime_ns,
         "manifest_sha256": sha256_file(mf) if mf.exists() else "", "base": None, "covered_until": None,
         "note": "frozen corpus of WS-9 (stride-4 plan, as-of grid to 2026-11-30); never modified"}
    _write_json_atomic(mp, m)
    return m


def snapshot_meta(snapshot_id: Optional[str] = None, root: Optional[Path] = None, *, verify: bool = False) -> dict:
    sid = snapshot_id or C.FROZEN_SNAPSHOT_ID
    root = Path(root or C.ROOT)
    if sid == C.FROZEN_SNAPSHOT_ID:
        return register_frozen(root, verify=verify)
    mp = meta_path(sid, root)
    if not mp.exists():
        raise FileNotFoundError(f"unknown or unfinished snapshot {sid!r}")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if verify and sha256_file(index_path(sid, root)) != m["index_sha256"]:
        raise RuntimeError(f"snapshot {sid} index SHA-256 differs from its registry entry")
    return m


def snapshot_info(snapshot_id: Optional[str] = None, root: Optional[Path] = None, *, verify: bool = False) -> tuple[str, str]:
    """``(snapshot_id, index_sha256)``: what a runner records next to every forecast record that used news-search."""
    m = snapshot_meta(snapshot_id, root, verify=verify)
    return m["snapshot_id"], m["index_sha256"]


def list_snapshots(root: Optional[Path] = None) -> list[str]:
    d = snapshots_dir(root)
    return sorted(p.parent.name for p in d.glob("*/snapshot.json")) if d.exists() else []


def info_main(argv: Optional[list[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m implied.news snapshot-info")
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--verify", action="store_true", help="rehash the index file (about a minute for 7 GB)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        print(json.dumps(list_snapshots(Path(a.root))))
        return 0
    print(json.dumps(snapshot_meta(a.snapshot, Path(a.root), verify=a.verify), indent=1))
    return 0
