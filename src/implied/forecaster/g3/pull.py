"""The December pull (§5.1, Amendment 1 A1.2, §13 item 7). One registered command, run with the frozen checkout's code:

    implied forecaster ingest --db pm-2027-01.db --closed-from 2026-12-08 --closed-to 2027-01-04
                              --events 700 --active-events 300 --min-volume 20000

working directory ``E:\\priced-in-pc`` (so the file is ``E:\\priced-in-pc\\pm-2027-01.db``), on or after
2027-01-04 00:00 UTC, holder Arjun. This module never opens the pulled file except to hash it; ``run_pull`` takes the
clock and the runner as arguments, so the tests fake both and nothing in the tests can reach Polymarket.

Order: refuse early (clock, target, stage-2 freeze and clean pushed tree, frozen ingest code, pm.db hash) -> run ->
pm.db hash again -> hash the new file -> record the hash in ``eval/TEST_LOG.md`` (before any task is built).
A crash (non-zero exit or exception): the partial file is moved aside and KEPT, the failure is logged, and the same
command may be started again into an empty target (never resumed or merged); the restart is disclosed in the record.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from . import guards as G
from .common import PM_DB_SHA256, sha256_file

TARGET_NAME = "pm-2027-01.db"
EARLIEST_UTC = datetime(2027, 1, 4, 0, 0, 0, tzinfo=timezone.utc)
INGEST_ARGS = ("forecaster", "ingest", "--db", TARGET_NAME, "--closed-from", "2026-12-08", "--closed-to", "2027-01-04",
               "--events", "700", "--active-events", "300", "--min-volume", "20000")
DEFAULT_WORKDIR = Path("E:/priced-in-pc")
LOG_NAME = "pm-2027-01.pull-log.jsonl"


class PullRefused(RuntimeError):
    """The pull script refused to run (before any network call)."""


class PullFailed(RuntimeError):
    """The pull crashed; the partial file was kept and the failure logged."""


def registered_command() -> str:
    return "implied " + " ".join(INGEST_ARGS)


@dataclass
class Outcome:
    returncode: int
    stdout: str = ""
    stderr: str = ""


Runner = Callable[[tuple, Path, Path], Outcome]  # (args, workdir, repo) -> Outcome


def default_runner(args: tuple, workdir: Path, repo: Path) -> Outcome:
    """The real thing: the frozen checkout's ``implied.cli.main`` in a child process, cwd = workdir."""
    code = f"import sys; sys.path.insert(0, {str(repo / 'src')!r}); from implied.cli import main; main(sys.argv[1:])"
    r = subprocess.run([sys.executable, "-c", code, *args], cwd=workdir, capture_output=True, text=True)
    return Outcome(r.returncode, r.stdout, r.stderr)


def utcstamp(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def failed_fetches(out: Outcome) -> dict:
    """Failed price fetches from the ingest's own report: the ``'failed': N`` of each of its two passes (stdout) and
    the count of its ``prices failed for`` lines (stderr). Both are recorded."""
    reported = sum(int(x) for x in re.findall(r"'failed':\s*(\d+)", out.stdout))
    lines = len(re.findall(r"prices failed for", out.stderr))
    return {"reported_by_ingest": reported, "stderr_lines": lines, "recorded": max(reported, lines)}


def _log(workdir: Path, entry: dict) -> None:
    with open(workdir / LOG_NAME, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _attempts(workdir: Path) -> list:
    p = workdir / LOG_NAME
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def run_pull(cfg: G.GuardConfig, *, workdir: Path = DEFAULT_WORKDIR, runner: Runner = default_runner,
             clock: Callable[[], datetime] = G.utcnow, pm_db: Optional[Path] = None, target_name: str = TARGET_NAME,
             args: tuple = INGEST_ARGS, log: Callable = print) -> dict:
    workdir = Path(workdir)
    pm = Path(pm_db) if pm_db else workdir / "pm.db"
    target = workdir / target_name
    now = clock()
    if now.tzinfo is None:
        raise PullRefused("the clock must be timezone-aware UTC")
    if now < EARLIEST_UTC:
        raise PullRefused(f"it is {utcstamp(now)}: the pull runs on or after {utcstamp(EARLIEST_UTC)} (A1.2)")
    if args[args.index("--db") + 1] != target_name:
        raise PullRefused("the --db of the command must be the target file name")
    if target.name == "pm.db" or target.resolve() == pm.resolve() or sha_is_pm(target, cfg):
        raise PullRefused(f"{target} is pm.db: pm.db is never the target of a pull (§5.1)")
    if target.exists():
        raise PullRefused(f"{target} already exists: never resumed, merged or overwritten; move it aside first (§5.1)")
    G.raise_if_failed(G.check_repo_state(cfg) + G.check_file_hash("pm.db", pm, cfg.pm_db_sha256), "G3 pull")
    before = sha256_file(pm)
    attempt = len(_attempts(workdir)) + 1
    start = clock()
    try:
        out = runner(args, workdir, cfg.repo)
        err = None if out.returncode == 0 else f"exit code {out.returncode}: {(out.stderr or '')[-300:]}"
    except Exception as e:  # noqa: BLE001 - a crashed pull is logged, the partial file kept
        out, err = Outcome(-1), f"{type(e).__name__}: {e}"
    end = clock()
    after = sha256_file(pm)
    if after != before:
        raise PullRefused(f"pm.db changed during the pull ({before} -> {after}): STOP and report")
    if err is None and not target.is_file():
        err = "the command exited 0 but wrote no file"
    if err is not None:
        kept = None
        if target.exists():
            kept = target.with_name(f"{target.stem}.partial-attempt{attempt}-{start:%Y%m%dT%H%M%SZ}{target.suffix}")
            os.replace(target, kept)  # kept, never deleted, never resumed
        _log(workdir, {"attempt": attempt, "status": "failed", "start_utc": utcstamp(start), "end_utc": utcstamp(end),
                       "error": err, "partial_file": str(kept) if kept else None, "pm_db_sha256": after})
        raise PullFailed(f"pull attempt {attempt} failed: {err}. Partial file kept at {kept}. The same command may be "
                         "started again into an empty target; the restart is disclosed (§5.1, A1.3).")
    sha = sha256_file(target)
    ff = failed_fetches(out)
    earlier = [a for a in _attempts(workdir) if a["status"] == "failed"]
    note = ""
    if earlier:
        note = ("RESTART: attempt %d after %d crashed attempt(s); partial file(s) kept: %s." %
                (attempt, len(earlier), ", ".join(str(a["partial_file"]) for a in earlier)))
    entry = {"attempt": attempt, "status": "ok", "command": registered_command(), "start_utc": utcstamp(start),
             "end_utc": utcstamp(end), "sha256": sha, "failed_price_fetches": ff, "pm_db_sha256_before": before,
             "pm_db_sha256_after": after, "restart_note": note or None}
    _log(workdir, entry)
    G.record_snapshot(cfg, sha, start_utc=utcstamp(start), end_utc=utcstamp(end), failed_fetches=ff["recorded"],
                      note=f"Attempt {attempt}. pm.db SHA-256 unchanged ({after[:16]}). {note}".strip())
    log(f"snapshot {target} SHA-256 {sha}\nrecorded in {cfg.test_log}: COMMIT AND PUSH IT before building any task.")
    return entry


def sha_is_pm(target: Path, cfg: G.GuardConfig) -> bool:
    return target.is_file() and sha256_file(target) == cfg.pm_db_sha256.lower()
