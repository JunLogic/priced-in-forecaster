"""Sequential, resumable, capped downloader of GDELT GKG 15-minute files.

* one request at a time, ``SPACING_S`` apart; back off on 429/5xx;
* before EVERY file: running total + reserve must stay <= CAP_BYTES and free space must stay >= MIN_FREE_BYTES,
  otherwise it stops cleanly (status ``cap``/``disk``) with the manifest intact;
* the manifest line is written (and fsynced) after every file; a rerun skips finished names;
* a file named ``STOP`` in the root, or a lock file naming another live PID, stops/prevents a run.

Only the stamp in the file name (GDELT's processing slot) is used as the first-seen time downstream.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from . import config as C
from . import manifest as M
from .plan import PlanItem, build_plan, plan_hash

OpenFn = Callable[[str], tuple]  # url -> (http_status, headers dict, body bytes)


def _utcnow() -> str:
    return datetime.now(C.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def http_get(url: str, timeout: float = 120.0) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": C.USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, b""


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import subprocess
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class Downloader:
    def __init__(self, root: Path, plan: Optional[list[PlanItem]] = None, *, cap_bytes: int = C.CAP_BYTES,
                 min_free: int = C.MIN_FREE_BYTES, spacing: float = C.SPACING_S, fetch: OpenFn = http_get,
                 sleep: Callable[[float], None] = time.sleep, free_fn: Callable[[Path], int] = None,
                 max_files: Optional[int] = None, reserve: int = C.RESERVE_BYTES,
                 manifest_name: str = "manifest.jsonl", log_name: str = "download.log",
                 lock_name: str = "download.lock", stop_name: str = "STOP"):
        self.root = Path(root)
        self.plan = plan if plan is not None else build_plan()
        self.cap, self.min_free, self.spacing = cap_bytes, min_free, spacing
        self.fetch, self.sleep, self.max_files, self.reserve = fetch, sleep, max_files, reserve
        self.free_fn = free_fn or (lambda p: shutil.disk_usage(p).free)
        self.manifest_path = self.root / manifest_name
        self.log_path = self.root / log_name
        self.lock_name, self.stop_name = lock_name, stop_name
        self.gkg_dir = self.root / "gkg"

    def log(self, msg: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        line = f"{_utcnow()} {msg}"
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def path_for(self, item: PlanItem) -> Path:
        return self.gkg_dir / item.stamp[:8] / item.name

    def _fetch_with_backoff(self, url: str) -> tuple[int, dict, bytes]:
        for attempt in range(5):
            try:
                st, hd, body = self.fetch(url)
            except Exception as e:  # network error: back off and retry
                self.log(f"network error {type(e).__name__}: {e} (attempt {attempt + 1})")
                st, hd, body = -1, {}, b""
            if st == 200 or st == 404:
                return st, hd, body
            wait = min(600.0, 15.0 * 2 ** attempt)
            self.log(f"HTTP {st} for {url}; sleeping {wait:.0f}s")
            self.sleep(wait)
        return st, hd, body

    def run(self) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root / self.lock_name
        if lock.exists():
            try:
                other = int(lock.read_text().split()[0])
            except (ValueError, IndexError):
                other = 0
            if other and other != os.getpid() and pid_alive(other):
                self.log(f"another downloader is running (PID {other}); exiting")
                return {"status": "locked", "pid": other}
        lock.write_text(f"{os.getpid()} {_utcnow()}\n")
        try:
            return self._run()
        finally:
            try:
                lock.unlink()
            except OSError:
                pass

    def _run(self) -> dict:
        records = M.load(self.manifest_path)
        done = M.final_names(records.values())
        total = M.total_bytes(records.values())
        n_ok = sum(1 for r in records.values() if r["status"] == "ok")
        ph = plan_hash(self.plan)
        self.log(f"start: plan {len(self.plan)} files (sha256 {ph[:12]}), done {len(done)}, ok {n_ok}, "
                 f"{total / 1e9:.2f} GB of cap {self.cap / 1e9:.0f} GB")
        status, fetched, consecutive_err = "complete", 0, 0
        for item in self.plan:
            if item.name in done:
                continue
            if (self.root / self.stop_name).exists():
                status = "stopped"
                self.log("STOP file found; stopping")
                break
            if total + self.reserve > self.cap:
                status = "cap"
                self.log(f"cap: {total / 1e9:.2f} GB + reserve would exceed {self.cap / 1e9:.0f} GB; stopping cleanly")
                break
            free = self.free_fn(self.root)
            if free - self.reserve < self.min_free:
                status = "disk"
                self.log(f"disk: {free / 1e9:.1f} GB free would drop below {self.min_free / 1e9:.0f} GB; stopping")
                break
            if self.max_files is not None and fetched >= self.max_files:
                status = "max_files"
                break
            st, hd, body = self._fetch_with_backoff(item.url)
            rec = {"name": item.name, "stamp": item.stamp, "url": item.url, "crawl_stamp": item.stamp,
                   "fetched_at": _utcnow(), "http_status": st, "last_modified": hd.get("last-modified", ""),
                   "plan_as_of": item.as_of, "plan_j": item.j}
            if st == 200:
                want = hd.get("content-length")
                if want is not None and int(want) != len(body):
                    rec.update(status="error", bytes=len(body), sha256="", error="short body")
                else:
                    p = self.path_for(item)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    tmp = p.with_suffix(".part")
                    tmp.write_bytes(body)
                    os.replace(tmp, p)
                    rec.update(status="ok", bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
                    total += len(body)
                    consecutive_err = 0
            elif st == 404:
                rec.update(status="missing", bytes=0, sha256="")
                consecutive_err = 0
            else:
                rec.update(status="error", bytes=0, sha256="", error=f"HTTP {st}")
                consecutive_err += 1
            M.append(self.manifest_path, rec)
            fetched += 1
            if fetched % 50 == 0:
                self.log(f"progress: {fetched} fetched this run, {total / 1e9:.2f} GB total")
            if consecutive_err >= 5:
                status = "errors"
                self.log("5 consecutive errors; stopping (rerun to resume)")
                break
            self.sleep(self.spacing)
        records = M.load(self.manifest_path)
        summary = {"status": status, "fetched": fetched, "bytes_total": M.total_bytes(records.values()),
                   "files_ok": sum(1 for r in records.values() if r["status"] == "ok"),
                   "files_missing": sum(1 for r in records.values() if r["status"] == "missing"),
                   "plan_files": len(self.plan), "plan_sha256": ph}
        self.log(f"end: {summary}")
        return summary


def cli_main(argv: Optional[list[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m implied.news download", description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--cap-gb", type=float, default=C.CAP_BYTES / 1e9)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--spacing", type=float, default=C.SPACING_S)
    a = ap.parse_args(argv)
    d = Downloader(Path(a.root), cap_bytes=int(a.cap_gb * 1e9), max_files=a.max_files, spacing=a.spacing)
    out = d.run()
    return 0 if out["status"] in ("complete", "cap", "stopped", "max_files", "locked") else 2
