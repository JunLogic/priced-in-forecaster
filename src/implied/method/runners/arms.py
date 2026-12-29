"""The ONE tool definition of the G0-vs-B comparison (D-88.1, runner-v0.7).

Both arms of the comparison get IDENTICAL tools: the base-rate service, the update sizes, the kalshi-tool (same denied-mode rules: the run's
``Policy``), the frozen GKG news search (past as-ofs only, titles + URLs) and arithmetic/code. Neither has live web search or
live page fetch. ``live`` (record arm "B-live") is the separate, opt-in product arm: the comparison tools plus live
WebSearch/WebFetch; it is never the comparison arm and its records say so (``runner_id`` ``frontier-live:<model>``, setup
``arm``).

``frontier.ClaudeBackend`` and ``local.LocalBackend`` both build their tool lists from :func:`tools_for`; the test
``test_fix3.py::test_g0_and_b_have_identical_tools_in_the_comparison_arm`` maps each back to these names and asserts equality.
Harness features that are not data tools stay out of the comparison: B's Read/Write/Edit of its own record file and its
``check-record`` self-check; G0 answers with the record in its reply and gets the runner's L1 repair re-ask, as B does.
"""

from __future__ import annotations

import hashlib
import subprocess
from functools import lru_cache
from pathlib import Path

__all__ = ["ARMS", "ARM_LABEL", "SHARED_TOOLS", "LIVE_TOOLS", "tools_for", "FRONTIER", "LOCAL", "news_snapshot"]

ARMS = ("comparison", "live")
ARM_LABEL = {"comparison": "comparison", "live": "B-live (live web; product arm, NOT the comparison arm)"}
SHARED_TOOLS = ("base_rate", "update_sizes", "kalshi_tool", "news_search", "code")
LIVE_TOOLS = ("web_search", "web_fetch")


def tools_for(arm: str) -> tuple:
    if arm not in ARMS:
        raise ValueError(f"arm {arm!r}: use one of {ARMS}")
    return SHARED_TOOLS + (LIVE_TOOLS if arm == "live" else ())


# abstract tool -> how each runner offers it
FRONTIER = {  # Bash allow-rule tails (after the Python path), Claude Code tool names, or MCP tool names
    "base_rate": ("mcp", ("mcp__method__base_rate",)),  # D-92.1: the runner's MCP server (tool_server.py)
    "news_search": ("mcp", ("mcp__method__news_search",)),
    "update_sizes": ("mcp", ("mcp__method__update_sizes",)),  # WS-4f
    "kalshi_tool": ("bash", ("-m implied.method kalshi-tool *",)),
    "code": ("bash", ("-c *", "- *")),
    "web_search": ("tool", ("WebSearch",)),
    "web_fetch": ("tool", ("WebFetch",)),
}
LOCAL = {  # native tool names (ollama tools field)
    "base_rate": ("base_rate",), "update_sizes": ("update_sizes",), "news_search": ("news_search",), "kalshi_tool": ("kalshi_tool",),
    "code": ("python_calc", "update_math"), "web_fetch": ("fetch_url",), "web_search": ("web_search",),
}


def _git(src: Path, *args: str) -> str | None:
    try:
        p = subprocess.run(["git", "--no-optional-locks", "-C", str(src), *args], capture_output=True, text=True, timeout=20,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


@lru_cache(maxsize=8)
def _index_sha256(path: Path, fingerprint: tuple) -> str:
    # The stat fingerprint invalidates the cached digest when a snapshot changes.
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(st) -> tuple:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def news_snapshot(src: str, root: str | None = None, index: str | None = None) -> dict:
    """Fingerprint the news checkout, corpus manifest and index used by a runner."""
    src_p = Path(src)
    root_p = Path(root) if root else None
    if root_p is None:
        try:  # the corpus root the news package uses (its config), without importing it into this process
            cfg = (src_p / "implied" / "news" / "config.py").read_text(encoding="utf-8")
            import re
            m = re.search(r'DEFAULT_ROOT\s*=\s*Path\(r?"([^"]+)"\)', cfg)
            root_p = Path(m.group(1)) if m else None
        except OSError:
            root_p = None
    idx = Path(index) if index else (root_p / "index.sqlite" if root_p else None)
    man = root_p / "manifest.jsonl" if root_p else None
    status = _git(src_p, "status", "--porcelain")
    out = {"news_src": str(src_p), "news_commit": _git(src_p, "rev-parse", "HEAD"),
           "news_dirty": None if status is None else bool(status), "corpus_root": str(root_p) if root_p else None,
           "manifest_sha256": None, "index": str(idx) if idx else None, "index_bytes": None, "index_mtime": None,
           "index_sha256": None}
    if man and man.is_file():
        out["manifest_sha256"] = hashlib.sha256(man.read_bytes()).hexdigest()
    if idx and idx.is_file():
        idx = idx.resolve()
        st = idx.stat()
        out["index_sha256"] = _index_sha256(idx, _fingerprint(st))
        if _fingerprint(idx.stat()) != _fingerprint(st):
            raise RuntimeError(f"news index changed during hashing: {idx}")
        out["index_bytes"], out["index_mtime"] = st.st_size, int(st.st_mtime)
    return out


def registered_news(snapshot_id: str, root: Path | None = None) -> tuple[str, str, dict]:
    """Resolve a registered index once, verify its bytes and return its record identity."""
    import re
    import sqlite3
    import sys

    from ...news.fastsearch import ensure_doc_table
    from ...news.snapshot import index_path, snapshot_info

    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', snapshot_id) is None:
        raise ValueError(f'invalid news snapshot id: {snapshot_id!r}')
    registered_id, expected = snapshot_info(snapshot_id, root)
    index = index_path(snapshot_id, root).resolve()
    src = Path(__file__).resolve().parents[3]
    stamp = _fingerprint(index.stat())
    actual = _index_sha256(index, stamp)
    if _fingerprint(index.stat()) != stamp:
        raise ValueError(f'news snapshot {snapshot_id} changed during hashing')
    if registered_id != snapshot_id or actual.lower() != expected.lower():
        raise ValueError(f'news snapshot {snapshot_id} differs from its registry entry')
    try:  # once per batch, not once per search (20 Dec 2026: 91 s per search, 16 of 17 runs out of time)
        ensure_doc_table(index)
    except (OSError, RuntimeError, sqlite3.Error) as e:  # the slow way would use up the Opus runs again: end before the first one
        raise RuntimeError(f'no document table file for {index} ({type(e).__name__}: {e}); start the batch again') from e
    return str(src), str(index), {'id': registered_id, 'sha256': actual}
