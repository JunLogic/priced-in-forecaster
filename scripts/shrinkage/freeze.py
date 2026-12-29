"""Freeze guard for the v1.2 shrink (D-45): val and dev may be opened only after the choice is committed.

``assert_frozen()`` requires that docs/build/SHRINKAGE.md carries a line ``FREEZE_COMMIT: <40-hex>``, that this commit
is an ancestor of HEAD, and that ``src/implied/forecaster/shrinkage.py`` and ``policies.py`` in the working tree are
byte-identical to their versions at that commit (the frozen rule has not changed since).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOC = REPO / "docs" / "build" / "SHRINKAGE.md"
FROZEN_FILES = ("src/implied/forecaster/shrinkage.py", "src/implied/forecaster/policies.py")
_LINE = re.compile(r"^FREEZE_COMMIT:\s*`?([0-9a-f]{40})`?\s*$", re.M)


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True)


def freeze_commit() -> str:
    m = _LINE.search(DOC.read_text(encoding="utf-8")) if DOC.is_file() else None
    if not m:
        raise SystemExit(f"{DOC} has no FREEZE_COMMIT line: the shrink is not frozen, val/dev stay closed")
    return m.group(1)


def assert_frozen() -> str:
    c = freeze_commit()
    if _git("merge-base", "--is-ancestor", c, "HEAD").returncode != 0:
        raise SystemExit(f"freeze commit {c} is not an ancestor of HEAD")
    for f in FROZEN_FILES:
        at = _git("show", f"{c}:{f}")
        if at.returncode != 0 or at.stdout.replace(b"\r\n", b"\n") != (REPO / f).read_bytes().replace(b"\r\n", b"\n"):
            raise SystemExit(f"{f} differs from the frozen version at {c}")
    return c


if __name__ == "__main__":
    print(assert_frozen())
