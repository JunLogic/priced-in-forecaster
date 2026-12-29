"""The stage-2 guards (§7, §8.3, §13 item 6, Amendment 1 A1.3 / A1.8): every check the scorer, the builder and the pull
script must pass, and the TEST_LOG rows they write.

Reference copy of the pre-registration (A1.8): the file at the Amendment 1 commit. The text outside the freeze block
must equal it; its SHA-256 must equal the one recorded in the freeze block; the stage-1 copy must have the recorded
stage-1 hash too. Pure functions of (repo, config), so tests run them on a temporary git repository.

Restart rule (§8.3, A1.3, D-62). "Statistic" = any prediction-vs-truth number. Before the first one the scorer writes a
durable marker (``STATISTICS_STARTED.json`` next to the run's output AND a ``statistics started`` row in the G3 execution
log of ``eval/TEST_LOG.md``). If either exists the scorer refuses to start again. If neither does, a crashed run may be
restarted with identical inputs (same stage-2 commit, snapshot hash and task-file hash); the crashed run's row is already
in the log, committed and pushed (HEAD == origin and a clean tree are required), and the restart gets its own row.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .common import (AMENDMENT1_COMMIT, AMENDMENT1_FILE_SHA256, BRANCH, INGEST_BLOBS, PM_DB_SHA256, PREREG, STAGE1_COMMIT,
                     STAGE1_FILE_SHA256, TEST_LOG, V12_COMMIT, V12_FILES, sha256_bytes, sha256_file)

FREEZE_START, FREEZE_END = "<!-- FREEZE-BLOCK START -->", "<!-- FREEZE-BLOCK END -->"
STAGE2_CODE_PATHS = ("src/implied/forecaster", "src/implied/data", "scripts/g3",
                     "eval/shrinkage/train_cv.json")  # unchanged since the stage-2 commit (the last is an input: decile edges)
EXEC_HEADER = "## G3 execution log"
EXEC_COLUMNS = ("date (UTC)", "commit", "event", "attempt", "stage-2 commit (12)", "snapshot SHA-256 (16)",
                "tasks SHA-256 (16)", "predictions SHA-256 (16)", "n", "note")
SNAPSHOT_HEADER = "## G3 December snapshot (registration record, not an execution row)"
BUILD_HEADER = "## G3 task build (registration record, not an execution row)"
EV_STARTED, EV_STATS, EV_DONE, EV_NOT_RUN = "scoring started", "statistics started", "scoring completed", "not run"


class GuardError(RuntimeError):
    """One or more guards failed; the message lists each."""


@dataclass(frozen=True)
class GuardConfig:
    repo: Path = field(default_factory=lambda: Path(__file__).resolve().parents[4])
    prereg: str = PREREG
    test_log: str = TEST_LOG
    branch: str = BRANCH
    remote: str = "origin"
    stage1_commit: str = STAGE1_COMMIT
    stage1_sha256: str = STAGE1_FILE_SHA256
    amendment_commit: str = AMENDMENT1_COMMIT
    amendment_sha256: str = AMENDMENT1_FILE_SHA256
    v12_commit: str = V12_COMMIT
    v12_files: tuple = V12_FILES
    ingest_blobs: tuple = tuple(INGEST_BLOBS.items())
    code_paths: tuple = STAGE2_CODE_PATHS
    pm_db_sha256: str = PM_DB_SHA256


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def git(cfg: GuardConfig, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    r = subprocess.run(["git", *args], cwd=cfg.repo, capture_output=True)
    if check and r.returncode != 0:
        raise GuardError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()}")
    return r


def _lf(b: bytes) -> bytes:
    return b.replace(b"\r\n", b"\n")


def git_show(cfg: GuardConfig, commit: str, path: str) -> Optional[bytes]:
    r = git(cfg, "show", f"{commit}:{path}")
    return _lf(r.stdout) if r.returncode == 0 else None


# ------------------------------------------------------------------ freeze block and reference text
def split_freeze_block(text: str) -> tuple[str, str, str]:
    if text.count(FREEZE_START) != 1 or text.count(FREEZE_END) != 1:
        raise GuardError("the pre-registration must have exactly one freeze block")
    a, rest = text.split(FREEZE_START)
    block, b = rest.split(FREEZE_END)
    return a, block, b


def outside_freeze_block(text: str) -> str:
    a, _, b = split_freeze_block(text.replace("\r\n", "\n"))
    return a + b


def parse_freeze_block(text: str) -> dict:
    """The commit hashes and file hashes the freeze block records (None when 'pending')."""
    _, block, _ = split_freeze_block(text)

    def grab(pat: str):
        m = re.search(pat, block, re.S)
        return m.group(1) if m else None

    return {
        "stage1_commit": grab(r"Stage 1 \(text\) commit:\s*`([0-9a-f]{40})`"),
        "stage1_sha256": grab(r"SHA-256 of this file at the stage-1 commit:\s*`([0-9a-f]{64})`"),
        "amendment_commit": grab(r"Amendment 1 commit:\s*`([0-9a-f]{40})`"),
        "amendment_sha256": grab(r"\(the reference copy\):\*\*\s*`([0-9a-f]{64})`"),
        "stage2_commit": grab(r"Stage 2 \(code\) commit:\s*`?([0-9a-f]{40})`?"),
    }


Check = tuple  # (name, ok, detail)


def check_prereg(cfg: GuardConfig) -> list[Check]:
    out: list[Check] = []
    path = cfg.repo / cfg.prereg
    if not path.is_file():
        return [("prereg file", False, f"{cfg.prereg} is missing")]
    work = path.read_bytes().decode("utf-8")
    out.append(("Status: FINAL", bool(re.search(r"^Status: FINAL\b", work, re.M)), "line 'Status: FINAL' in the file"))
    try:
        rec = parse_freeze_block(work)
    except GuardError as e:
        return out + [("freeze block", False, str(e))]
    ref = git_show(cfg, cfg.amendment_commit, cfg.prereg)
    s1 = git_show(cfg, cfg.stage1_commit, cfg.prereg)
    out.append(("reference copy exists (Amendment 1 commit)", ref is not None, cfg.amendment_commit[:12]))
    out.append(("stage-1 copy exists", s1 is not None, cfg.stage1_commit[:12]))
    if ref is not None:
        out.append(("reference copy SHA-256 == frozen constant", sha256_bytes(ref) == cfg.amendment_sha256,
                    sha256_bytes(ref)[:16]))
        out.append(("reference copy SHA-256 == freeze block", rec["amendment_sha256"] == sha256_bytes(ref),
                    str(rec["amendment_sha256"])[:16]))
        same = outside_freeze_block(work) == outside_freeze_block(ref.decode("utf-8"))
        out.append(("text outside the freeze block == Amendment 1 copy (A1.8)", same, ""))
    if s1 is not None:
        out.append(("stage-1 copy SHA-256 == freeze block", rec["stage1_sha256"] == sha256_bytes(s1) == cfg.stage1_sha256,
                    sha256_bytes(s1)[:16]))
    out.append(("freeze block names the stage-1 and Amendment 1 commits",
                rec["stage1_commit"] == cfg.stage1_commit and rec["amendment_commit"] == cfg.amendment_commit, ""))
    return out


def check_stage2_commit(cfg: GuardConfig) -> list[Check]:
    """The freeze block names the stage-2 commit; it is an ancestor of HEAD; the stage-2 code is unchanged since it."""
    work = (cfg.repo / cfg.prereg).read_bytes().decode("utf-8")
    c = parse_freeze_block(work)["stage2_commit"]
    if not c:
        return [("stage-2 commit named in the freeze block", False, "still 'pending'")]
    exists = git(cfg, "cat-file", "-e", f"{c}^{{commit}}").returncode == 0
    anc = exists and git(cfg, "merge-base", "--is-ancestor", c, "HEAD").returncode == 0
    out = [("stage-2 commit exists", exists, c[:12]), ("stage-2 commit is an ancestor of HEAD", anc, "")]
    if anc:
        d = git(cfg, "diff", "--name-only", c, "--", *cfg.code_paths)
        changed = [x for x in d.stdout.decode().split() if x]
        out.append(("stage-2 code unchanged since the stage-2 commit", not changed, ", ".join(changed[:5])))
    return out


def stage2_commit(cfg: GuardConfig) -> Optional[str]:
    return parse_freeze_block((cfg.repo / cfg.prereg).read_bytes().decode("utf-8"))["stage2_commit"]


def check_frozen_code(cfg: GuardConfig) -> list[Check]:
    """v1.2 files vs d20cf8a, and the ingest code vs the stage-1 commit (§3, §5.1, A1.8)."""
    out: list[Check] = []
    for f in cfg.v12_files:
        at = git_show(cfg, cfg.v12_commit, f)
        cur = _lf((cfg.repo / f).read_bytes()) if (cfg.repo / f).is_file() else None
        out.append((f"{f} == {cfg.v12_commit[:7]}", at is not None and at == cur, ""))
    for f, blob in cfg.ingest_blobs:
        at = git(cfg, "rev-parse", f"{cfg.stage1_commit}:{f}").stdout.decode().strip()
        shown = git_show(cfg, cfg.stage1_commit, f)
        cur = _lf((cfg.repo / f).read_bytes()) if (cfg.repo / f).is_file() else None
        out.append((f"{f}: blob at the stage-1 commit is {blob[:10]}", at == blob, at[:10]))
        out.append((f"{f} unchanged since the stage-1 commit", shown is not None and shown == cur, ""))
    return out


def check_head_equals_origin(cfg: GuardConfig) -> list[Check]:
    head = git(cfg, "rev-parse", "HEAD").stdout.decode().strip()
    r = git(cfg, "ls-remote", cfg.remote, f"refs/heads/{cfg.branch}")
    remote = r.stdout.decode().split()[0] if r.returncode == 0 and r.stdout.strip() else None
    return [(f"HEAD == {cfg.remote}/{cfg.branch}", bool(remote) and remote == head,
             f"HEAD {head[:12]}, remote {(remote or 'unreachable')[:12]}")]


def check_clean_tree(cfg: GuardConfig) -> list[Check]:
    r = git(cfg, "status", "--porcelain", "--untracked-files=no")
    dirty = r.stdout.decode().strip()
    return [("tracked tree is clean", r.returncode == 0 and not dirty, dirty.replace("\n", "; ")[:200])]


def check_file_hash(name: str, path, expected: Optional[str]) -> list[Check]:
    p = Path(path)
    if not p.is_file():
        return [(f"{name} exists", False, str(p))]
    got = sha256_file(p)
    return [(f"{name} SHA-256", bool(expected) and got.lower() == expected.lower(), f"{got[:16]} vs {(expected or '?')[:16]}")]


def raise_if_failed(checks: list[Check], what: str) -> None:
    bad = [f"  - {n}: {d}" if d else f"  - {n}" for n, ok, d in checks if not ok]
    if bad:
        raise GuardError(f"{what}: {len(bad)} guard(s) failed\n" + "\n".join(bad))


def check_repo_state(cfg: GuardConfig, *, need_stage2: bool = True, need_remote: bool = True) -> list[Check]:
    """Everything that does not depend on a snapshot: prereg, frozen code, stage-2 commit, clean tree, HEAD == origin."""
    out = check_prereg(cfg) + check_frozen_code(cfg)
    if need_stage2:
        out += check_stage2_commit(cfg)
    out += check_clean_tree(cfg)
    if need_remote:
        out += check_head_equals_origin(cfg)
    return out


# ------------------------------------------------------------------ TEST_LOG: records and execution rows
def _read_log(cfg: GuardConfig) -> str:
    p = cfg.repo / cfg.test_log
    return p.read_text(encoding="utf-8") if p.is_file() else "# Test log\n"


def _append_durable(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def _row(cells) -> str:
    return "| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in cells) + " |"


def _section_append(cfg: GuardConfig, header: str, preface: str, line: str, table: bool = False) -> None:
    text = _read_log(cfg).rstrip("\n")
    if header not in text:
        head = f"\n\n{header}\n\n{preface}" if preface else f"\n\n{header}\n"
        if table:
            head += "\n" + _row(EXEC_COLUMNS) + "\n" + _row(["---"] * len(EXEC_COLUMNS))
        text += head
    elif table and not text.endswith("|"):
        raise GuardError(f"{header!r} must be the last section of {cfg.test_log} (rows append at the end)")
    _append_durable(cfg.repo / cfg.test_log, text + "\n" + line + "\n")


def exec_rows(cfg: GuardConfig) -> list[dict]:
    """Rows of the G3 execution table (registration records elsewhere in the file are not rows)."""
    text = _read_log(cfg)
    if EXEC_HEADER not in text:
        return []
    rows = []
    for line in text.split(EXEC_HEADER, 1)[1].splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == len(EXEC_COLUMNS) and cells[2] in (EV_STARTED, EV_STATS, EV_DONE, EV_NOT_RUN):
            rows.append(dict(zip(("date", "commit", "event", "attempt", "stage2", "snapshot", "tasks", "predictions", "n", "note"),
                                 cells)))
    return rows


def append_exec_row(cfg: GuardConfig, event: str, *, attempt: int, snapshot_sha: str = "", tasks_sha: str = "",
                    predictions_sha: str = "", n: int | str = "", note: str = "", when: Optional[datetime] = None,
                    stage2: str = "") -> str:
    when = when or utcnow()
    head = git(cfg, "rev-parse", "--short", "HEAD").stdout.decode().strip()
    row = _row([f"{when:%Y-%m-%d %H:%M:%S}", head, event, attempt, stage2[:12], snapshot_sha[:16], tasks_sha[:16],
                predictions_sha[:16], n, note])
    _section_append(cfg, EXEC_HEADER, "Rows are written by `scripts/g3/score.py` (and the `not run` row by the builder "
                    "script). One look: a second row is allowed only as the restart rule of §8.3 / A1.3 allows.", row, table=True)
    return row


def append_not_run_row(cfg: GuardConfig, manifest: dict, *, when: Optional[datetime] = None) -> str:
    """§4.2: N < 800 or E < 100 -> H1 is not run, the window is not spent; a "not run" row goes into TEST_LOG."""
    return append_exec_row(cfg, EV_NOT_RUN, attempt=0, snapshot_sha=manifest["snapshot"]["sha256"],
                           tasks_sha=manifest["files"]["g3_tasks.jsonl"]["sha256"], n=manifest["n"],
                           note=f"H1 not run (§4.2): {manifest['reason']}; q={manifest['q']}, N={manifest['n']}, "
                                f"E={manifest['events']}. A new decision is needed.", when=when,
                           stage2=stage2_commit(cfg) or "")


def record_snapshot(cfg: GuardConfig, sha256: str, *, start_utc: str, end_utc: str, failed_fetches: int, note: str = "") -> None:
    """The pull script records the new file's SHA-256 here, before any task is built (§5.1)."""
    line = (f"- Snapshot SHA-256: `{sha256}`\n- Pull start (UTC): {start_utc}; end (UTC): {end_utc}; failed price fetches: "
            f"{failed_fetches}.{(' ' + note) if note else ''}\n- Commit and push this record BEFORE building any task "
            "(the builder reads it from the committed file).")
    _section_append(cfg, SNAPSHOT_HEADER, "", line)


def recorded_snapshot_sha(cfg: GuardConfig) -> Optional[str]:
    """The snapshot hash recorded in the COMMITTED TEST_LOG (HEAD), or None."""
    shown = git_show(cfg, "HEAD", cfg.test_log)
    if shown is None or SNAPSHOT_HEADER not in shown.decode("utf-8"):
        return None
    sec = shown.decode("utf-8").split(SNAPSHOT_HEADER, 1)[1]
    m = re.search(r"Snapshot SHA-256: `([0-9a-f]{64})`", sec)
    return m.group(1) if m else None


def record_build(cfg: GuardConfig, manifest: dict) -> str:
    """After the one build: log the task-file hash (run) or the "not run" row (§4.2). Returns what was written."""
    if not manifest["run"]:
        return append_not_run_row(cfg, manifest)
    line = (f"- Task file SHA-256: `{manifest['files']['g3_tasks.jsonl']['sha256']}`; truth file SHA-256: "
            f"`{manifest['files']['g3_truth.jsonl']['sha256']}`; snapshot `{manifest['snapshot']['sha256']}`.\n"
            f"- N = {manifest['n']}, E = {manifest['events']}, q = {manifest['q']}, fallback = {manifest['fallback']}, "
            f"as-of range {manifest['as_of_range']}.\n- Commit and push this record BEFORE scoring.")
    _section_append(cfg, BUILD_HEADER, "", line)
    return line


def recorded_task_hashes(cfg: GuardConfig) -> Optional[dict]:
    shown = git_show(cfg, "HEAD", cfg.test_log)
    if shown is None or BUILD_HEADER not in shown.decode("utf-8"):
        return None
    sec = shown.decode("utf-8").split(BUILD_HEADER, 1)[1]
    a, b = re.search(r"Task file SHA-256: `([0-9a-f]{64})`", sec), re.search(r"truth file SHA-256: `([0-9a-f]{64})`", sec)
    return {"tasks": a.group(1), "truth": b.group(1)} if a and b else None


# ------------------------------------------------------------------ one look, restart rule
@dataclass
class LookDecision:
    attempt: int
    restart: bool
    prior_attempts: list


def decide_look(cfg: GuardConfig, out_root: Path, *, snapshot_sha: str, tasks_sha: str) -> LookDecision:
    """One look: no earlier G3 execution row, except a restart of a run that crashed before any statistic (§8.3)."""
    rows = exec_rows(cfg)
    marker = Path(out_root) / "STATISTICS_STARTED.json"
    if marker.exists():
        raise GuardError(f"{marker} exists: statistics had started, so there is no restart (§8.3)")
    bad = [r for r in rows if r["event"] in (EV_STATS, EV_DONE, EV_NOT_RUN)]
    if bad:
        raise GuardError("the TEST_LOG already has a G3 '" + bad[0]["event"] + "' row: one look only (§7, §8.3)")
    started = [r for r in rows if r["event"] == EV_STARTED]
    stage2 = (stage2_commit(cfg) or "")[:12]
    for r in started:
        same = (r["stage2"] == stage2 and r["snapshot"] == snapshot_sha[:16] and r["tasks"] == tasks_sha[:16])
        if not same:
            raise GuardError("a restart needs identical code and hashes (no bug fix after stage 2, A1.3): the earlier "
                             f"row (attempt {r['attempt']}) has stage-2 {r['stage2']}, snapshot {r['snapshot']}, tasks {r['tasks']}")
    return LookDecision(attempt=len(started) + 1, restart=bool(started), prior_attempts=started)


def write_stats_marker(cfg: GuardConfig, out_root: Path, *, attempt: int, snapshot_sha: str, tasks_sha: str,
                       predictions_sha: str, n: int) -> Path:
    """Durable 'statistics started' marker: a file (exclusive create) AND a TEST_LOG row, written before the first
    prediction-vs-truth number is computed."""
    import json

    out_root = Path(out_root)
    marker = out_root / "STATISTICS_STARTED.json"
    body = {"event": EV_STATS, "attempt": attempt, "utc": utcnow().isoformat(), "snapshot_sha256": snapshot_sha,
            "tasks_sha256": tasks_sha, "predictions_sha256": predictions_sha, "n": n}
    with open(marker, "x", encoding="utf-8", newline="\n") as f:  # exclusive: a second marker means a second look
        json.dump(body, f, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    append_exec_row(cfg, EV_STATS, attempt=attempt, snapshot_sha=snapshot_sha, tasks_sha=tasks_sha,
                    predictions_sha=predictions_sha, n=n, note="first prediction-vs-truth number is computed after this "
                    "row; no restart from here", stage2=stage2_commit(cfg) or "")
    return marker
