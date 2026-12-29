"""An append-only JSONL hash chain for the method's logs (snapshots, records, resolutions, changes, looks).

One file, one entry per line. Each entry holds the SHA-256 of the previous entry, computed with the live log's
``implied.live.db.row_hash`` (the same formula: ``sha256(prev_hash + "|" + canonical JSON of the entry's own
fields)``; the first entry links to ``GENESIS``). Nothing is ever rewritten: ``append`` opens the file in append mode
under a lock file, checks that the last line still matches its own hash, and adds lines. ``verify`` recomputes the
whole chain from the first line and names the first break. The head (seq, hash) is what a commit or a message pins:
a chain alone cannot show that its last entries were cut or that all of it was rebuilt, so ``verify`` with that pinned
head (``--expect-head SEQ:HASH``) is the real check.

Entry fields (``ENTRY_FIELDS``, all hashed): ``seq`` (1, 2, ...), ``kind`` (one of ``KINDS``), ``key`` (a caller's id,
for example ``kalshi:TICKER@20261212T060000Z``), ``written_utc`` (ISO time of the append) and ``payload`` (any JSON
object). Then ``prev_hash`` and ``row_hash``.

The bank (``implied.method.bank``) appends one ``snapshot`` entry per sampled market; runners, the resolver and the
daily updates use the other kinds later. CLI: ``python -m implied.method chain verify [--expect-head SEQ:HASH]|head <file>``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Optional, Union

from ..live.db import GENESIS, row_hash

__all__ = ["KINDS", "ENTRY_FIELDS", "GENESIS", "ChainError", "Chain", "append", "append_many", "verify", "head",
           "entries", "cli_main"]

KINDS = ("snapshot", "record", "resolution", "change", "look")
ENTRY_FIELDS = ("seq", "kind", "key", "written_utc", "payload")
LOCK_TIMEOUT_S = 60.0


class ChainError(RuntimeError):
    """The chain file is damaged (a line that does not parse or does not match its hash) or locked too long."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(entry: dict) -> str:
    return json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class Chain:
    """One chain file. Cheap to construct; every method reads the file afresh (other processes may append)."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")

    # ------------------------------------------------------------------ reading
    def _lines(self) -> Iterator[tuple[int, str]]:
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8", newline="\n") as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    yield i, line

    def entries(self, kind: Optional[str] = None) -> Iterator[dict]:
        """Every entry in order (not verified; call ``verify`` for that)."""
        for i, line in self._lines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError as err:
                raise ChainError(f"{self.path} line {i} does not parse ({err})") from err
            if kind is None or e.get("kind") == kind:
                yield e

    def _last_line(self) -> Optional[str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return None
        with open(self.path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size, block, data = f.tell(), 4096, b""
            pos = size
            while pos > 0:
                step = min(block, pos)
                pos -= step
                f.seek(pos)
                data = f.read(step) + data
                if data.rstrip(b"\n").count(b"\n") >= 1:
                    break
        if not data.endswith(b"\n"):
            raise ChainError(f"{self.path}: the last line has no newline (an interrupted write?); run verify")
        lines = [x for x in data.split(b"\n") if x.strip()]
        return lines[-1].decode("utf-8") if lines else None

    def head(self) -> tuple[int, str]:
        """(seq, row_hash) of the last entry, or (0, GENESIS). The last entry's own hash is checked."""
        line = self._last_line()
        if line is None:
            return 0, GENESIS
        try:
            e = json.loads(line)
        except json.JSONDecodeError as err:
            raise ChainError(f"{self.path}: the last line does not parse ({err}); run verify") from err
        if row_hash(e.get("prev_hash", ""), e, ENTRY_FIELDS) != e.get("row_hash"):
            raise ChainError(f"{self.path}: the last entry (seq {e.get('seq')}) does not match its hash; run verify")
        return int(e["seq"]), e["row_hash"]

    def verify(self, expect_head: Optional[tuple[int, str]] = None) -> dict:
        """Recompute the chain from the first line. ``ok`` is False at the first break; ``broken_at`` names its seq
        (or line number when the line does not parse). ``expect_head``: a (seq, hash) pinned earlier; the chain may
        have grown since, but the entry at that seq must still carry that hash."""
        r = self._verify(expect_head)
        if r["ok"] and self.path.exists() and self.path.stat().st_size:
            with open(self.path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    return {"ok": False, "rows": r["rows"], "broken_at": r["seq"],
                            "why": "no newline after the last entry (append would refuse)"}
        return r

    def _verify(self, expect_head: Optional[tuple[int, str]]) -> dict:
        prev, n, last = GENESIS, 0, 0
        want_seq, want_hash = (int(expect_head[0]), str(expect_head[1]).upper()) if expect_head else (None, None)
        counts: dict = {}
        for i, line in self._lines():
            n += 1
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                return {"ok": False, "rows": n, "broken_at": f"line {i}", "why": "line does not parse"}
            missing = [k for k in (*ENTRY_FIELDS, "prev_hash", "row_hash") if k not in e]
            if missing:
                return {"ok": False, "rows": n, "broken_at": e.get("seq", f"line {i}"), "why": f"missing {missing}"}
            extra = sorted(set(e) - {*ENTRY_FIELDS, "prev_hash", "row_hash"})
            if extra:
                return {"ok": False, "rows": n, "broken_at": e["seq"], "why": f"fields outside the hash {extra}"}
            if e["seq"] != last + 1:
                return {"ok": False, "rows": n, "broken_at": e["seq"], "why": f"seq jumps from {last} to {e['seq']}"}
            if e["prev_hash"] != prev:
                return {"ok": False, "rows": n, "broken_at": e["seq"], "why": "prev_hash does not match the previous entry"}
            if row_hash(prev, e, ENTRY_FIELDS) != e["row_hash"]:
                return {"ok": False, "rows": n, "broken_at": e["seq"], "why": "entry content does not match its hash"}
            if e["kind"] not in KINDS:
                return {"ok": False, "rows": n, "broken_at": e["seq"], "why": f"unknown kind {e['kind']!r}"}
            counts[e["kind"]] = counts.get(e["kind"], 0) + 1
            prev, last = e["row_hash"], e["seq"]
            if last == want_seq and prev.upper() != want_hash:
                return {"ok": False, "rows": n, "broken_at": last, "why": "the hash is not the expected head's"}
        if want_seq is not None and last < want_seq:
            return {"ok": False, "rows": n, "broken_at": last + 1,
                    "why": f"the chain ends at seq {last}, before the expected head {want_seq}"}
        return {"ok": True, "rows": n, "seq": last, "head": prev, "kinds": counts, "path": str(self.path)}

    # ------------------------------------------------------------------ writing
    @contextmanager
    def _locked(self, timeout: float = LOCK_TIMEOUT_S):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {_utc_now()}\n".encode())
                os.close(fd)
                break
            except (FileExistsError, PermissionError):  # Windows: access denied while another writer deletes its lock
                if time.time() - t0 > timeout:
                    raise ChainError(f"{self.lock_path} is held (another writer, or a crashed one: check its pid)")
                time.sleep(0.05)
        try:
            yield
        finally:
            for _ in range(40):
                try:
                    os.remove(self.lock_path)  # our own lock file only
                    break
                except FileNotFoundError:
                    break
                except OSError:  # Windows: another process is just trying to open it
                    time.sleep(0.05)

    def append_many(self, items: Iterable[tuple], written_utc: Optional[str] = None,
                    unique_keys: bool = False) -> list[dict]:
        """Append ``(kind, payload)`` or ``(kind, payload, key)`` items in one locked write. Returns the entries.
        ``unique_keys``: refuse (``ChainError``, nothing written) if a (kind, key) is in the chain already."""
        items = list(items)
        written_utc = written_utc or _utc_now()
        prepared = []
        for it in items:
            it = tuple(it)
            kind, payload, key = (it + (None,)) if len(it) == 2 else it
            if kind not in KINDS:
                raise ValueError(f"unknown chain entry kind {kind!r}; one of {KINDS}")
            if not isinstance(payload, dict):
                raise TypeError("a chain payload is a JSON object (dict)")
            json.dumps(payload, allow_nan=False)  # NaN/inf would not round-trip
            prepared.append((kind, payload, key))
        out = []
        with self._locked():
            seq, prev = self.head()
            if unique_keys:
                have = {(e["kind"], e["key"]) for e in self.entries()}
                new = [(kind, key) for kind, _, key in prepared]
                twice = [x for i, x in enumerate(new) if x in have or x in new[:i]]
                if twice:
                    raise ChainError(f"{self.path}: already in the chain: {twice[:3]} ({len(twice)} keys)")
            lines = []
            for kind, payload, key in prepared:
                seq += 1
                e = {"seq": seq, "kind": kind, "key": key, "written_utc": written_utc,
                     "payload": json.loads(json.dumps(payload))}  # store exactly what will be read back
                e["prev_hash"] = prev
                e["row_hash"] = row_hash(prev, e, ENTRY_FIELDS)
                lines.append(_canonical(e) + "\n")
                out.append(e)
                prev = e["row_hash"]
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.write("".join(lines))
                f.flush()
                os.fsync(f.fileno())
        return out

    def append(self, kind: str, payload: dict, key: Optional[str] = None, written_utc: Optional[str] = None) -> dict:
        return self.append_many([(kind, payload, key)], written_utc)[0]


# ------------------------------------------------------------------ module-level helpers
def append(path, kind: str, payload: dict, key: Optional[str] = None) -> dict:
    return Chain(path).append(kind, payload, key)


def append_many(path, items: Iterable[tuple]) -> list[dict]:
    return Chain(path).append_many(items)


def verify(path, expect_head: Optional[tuple[int, str]] = None) -> dict:
    return Chain(path).verify(expect_head)


def head(path) -> tuple[int, str]:
    return Chain(path).head()


def entries(path, kind: Optional[str] = None) -> Iterator[dict]:
    return Chain(path).entries(kind)


def cli_main(argv: Optional[list] = None) -> int:
    """``chain verify <file> [--expect-head SEQ:HASH]`` (exit 1 on a break) and ``chain head <file>``; JSON to
    stdout."""
    ap = argparse.ArgumentParser(prog="python -m implied.method chain", description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("verify", "head"))
    ap.add_argument("path")
    ap.add_argument("--expect-head", metavar="SEQ:HASH", help="verify: a head noted earlier (in git or a message)")
    a = ap.parse_args(argv)
    if a.action == "verify":
        expect = None
        if a.expect_head:
            seq, _, h = a.expect_head.partition(":")
            if not seq.isdigit() or not re.fullmatch(r"[0-9a-fA-F]{64}", h):
                ap.error("--expect-head wants SEQ:HASH, as `chain head` prints them (the full 64-digit hash)")
            expect = (int(seq), h)
        r = verify(a.path, expect)
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    try:
        seq, h = head(a.path)
    except ChainError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps({"ok": True, "seq": seq, "head": h, "path": a.path}))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
