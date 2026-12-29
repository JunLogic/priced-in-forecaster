"""Provenance helpers (D-21): code commit and data-store hash."""

from __future__ import annotations

import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path

__all__ = ["code_commit", "commit_at", "inside_checkout", "repo_root", "store_hash"]

REPO_ROOT = Path(__file__).resolve().parents[3]


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=3)


def commit_at(root) -> str:
    """Short HEAD commit of the checkout at ``root``, with ``-dirty`` if the run might not match it.

    Dirty means a tracked file differs from HEAD anywhere in the checkout, or an *untracked* file exists
    under ``src/`` (an untracked module would otherwise change what runs without marking the run;
    review item 1, concern 2). Ignored files (``__pycache__``) do not count.
    """
    root = Path(root)
    try:
        out = _git(root, "rev-parse", "--short", "HEAD")
        if out.returncode != 0:
            return "unknown"
        tracked = _git(root, "status", "--porcelain", "--untracked-files=no").stdout.strip()
        untracked_src = _git(root, "status", "--porcelain", "--untracked-files=all", "--", "src").stdout
        untracked = any(line.startswith("??") for line in untracked_src.splitlines())
        return out.stdout.strip() + ("-dirty" if tracked or untracked else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@lru_cache(maxsize=1)
def code_commit() -> str:
    return commit_at(REPO_ROOT)


def repo_root(start=None) -> Path:
    """The git top level containing ``start`` (default: this package's checkout), else REPO_ROOT."""
    here = Path(start).resolve() if start else REPO_ROOT
    try:
        out = _git(here if here.is_dir() else here.parent, "rev-parse", "--show-toplevel")
        if out.returncode == 0 and out.stdout.strip():
            return Path(out.stdout.strip()).resolve()
    except (OSError, subprocess.SubprocessError):
        pass
    return REPO_ROOT


def inside_checkout(path, root=None) -> bool:
    """True if ``path`` (resolved, symlinks followed) lies inside the code checkout."""
    root = Path(root).resolve() if root else repo_root()
    p = Path(path).resolve()
    return p == root or root in p.parents


@lru_cache(maxsize=16)
def _hash(path: str, size: int, mtime: float) -> str:
    h = hashlib.sha256()
    h.update(f"{size}:{int(mtime)}".encode())
    with open(path, "rb") as f:  # first + last MiB: fast on a 100 MB db, changes whenever content does
        h.update(f.read(1 << 20))
        if size > 2 << 20:
            f.seek(-(1 << 20), os.SEEK_END)
            h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def store_hash(path) -> str:
    p = Path(path)
    if not p.exists():
        return "missing"
    st = p.stat()
    return _hash(str(p), st.st_size, st.st_mtime)
