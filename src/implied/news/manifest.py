"""Append-only manifest of downloaded files: one JSON object per line, written after every file.

Fields: name, stamp, url, status ("ok" | "missing" | "error"), bytes, sha256, fetched_at (UTC ISO, the time we
downloaded it), crawl_stamp (the GDELT 15-minute stamp: the first-seen bound of every row in the file),
last_modified (HTTP header, informational), http_status.
The latest line per name wins. A name with status "ok" or "missing" is final; "error" lines are retried.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable


def load(path: Path) -> dict[str, dict]:
    """Latest record per name. Tolerates a torn last line (a crash mid-write)."""
    out: dict[str, dict] = {}
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            out[r["name"]] = r
    return out


def append(path: Path, rec: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def total_bytes(records: Iterable[dict]) -> int:
    return sum(int(r.get("bytes") or 0) for r in records if r.get("status") == "ok")


def final_names(records: Iterable[dict]) -> set[str]:
    return {r["name"] for r in records if r.get("status") in ("ok", "missing")}
