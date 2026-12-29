"""weekly.ps1 (D-80): step order, failure exit codes, the late flag, dry run.

The script runs in a throwaway git repository with a local bare remote and a stub in place of python: no network, no
model, no live.db."""

import importlib.util
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from implied.live import db  # noqa: E402

spec = importlib.util.spec_from_file_location("live_weekly_tools", ROOT / "scripts" / "live" / "weekly_tools.py")
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)

SID = "20261214T230000Z"
SNAP = datetime(2026, 12, 14, 23, 0, tzinfo=timezone.utc)

STUB = r'''
import os, sys
from pathlib import Path
args = sys.argv[1:]
name = Path(args[0].replace("\\", "/")).stem
if name == "weekly_tools":
    name = args[1]
with open("calls.txt", "a") as f:
    f.write(name + " " + " ".join(args[1:]) + "\n")
if name == os.environ.get("STUB_FAIL"):
    print("stub failure", file=sys.stderr)
    sys.exit(3)
print("a line on stderr", file=sys.stderr)
if name == "snapshot":
    print('{\n "snapshot_id": "SID"\n}')
if name == "check" and os.environ.get("STUB_PROBLEM"):
    print("PROBLEM: no HP forecast is logged")
if name == "resolve":
    print('{\n "errors": 0\n}')
if name == "head":
    Path("runs/live").mkdir(parents=True, exist_ok=True)
    Path("runs/live/CHAIN_HEAD.txt").write_text("2026-12-14 seq 1 head AB\n")
'''.replace("SID", SID)


# ------------------------------------------------------------------ the late flag and the notes
def test_late_is_strictly_more_than_24_hours():
    assert not tools.is_late(SID, SNAP + timedelta(hours=24))
    assert tools.is_late(SID, SNAP + timedelta(hours=24, seconds=1))


def test_note_line_compares_across_time_zones():
    aedt = timezone(timedelta(hours=11))
    on_time = tools.note_line("s", (SNAP + timedelta(hours=1)).astimezone(aedt).isoformat(), "ok", SID)
    late = tools.note_line("s", (SNAP + timedelta(hours=30)).astimezone(aedt).isoformat(), "ok", SID)
    assert "hours_after_snapshot=1.00" in on_time and not on_time.endswith(" late")
    assert late.endswith("hours_after_snapshot=30.00 late")
    assert tools.note_line("s", "f", "failed at 'snapshot'").startswith("snapshot=none")
    # PowerShell's "o" format has seven decimals
    assert "hours_after_snapshot" in tools.note_line("s", "2026-12-15T10:30:00.1234567+11:00", "ok", SID)


def row(i, arm):
    return {"snapshot_id": SID, "snapshot_sha256": "AB" * 32, "venue": "kalshi", "market_id": f"kalshi:M{i}",
            "as_of": 1, "as_of_utc": "x", "horizon_days": 7.0, "arm": arm, "arm_version": f"{arm}:1", "p": 0.5}


def test_check_and_head_on_a_synthetic_log(tmp_path, capsys):
    path, runs = tmp_path / "live.db", tmp_path / "runs"
    con = db.connect(path)
    db.append_forecasts(con, [row(1, "B"), row(1, "P0")])
    (runs / SID).mkdir(parents=True)
    (runs / SID / "forecast_summary.json").write_text('{"labelling": {"left": 3}}', encoding="utf-8")
    got = tools.problems(con, SID, runs, no_llm=False)
    assert len(got) == 4 and "3 pairs" in got[-1]
    assert tools.problems(con, SID, runs, no_llm=True) == []
    assert tools.main(["head", "--db", str(path), "--runs-dir", str(runs)]) == 0
    assert f"seq 2 head {db.chain_head(con)[1]}" in (runs / "CHAIN_HEAD.txt").read_text()


# ------------------------------------------------------------------ the script itself
needs_powershell = pytest.mark.skipif(os.name != "nt" or not shutil.which("powershell") or not shutil.which("git"),
                                   reason="weekly.ps1 needs Windows PowerShell and git")


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    for k, v in (("user.email", "t@example.invalid"), ("user.name", "t"), ("commit.gpgsign", "false"),
                 ("core.autocrlf", "false"), ("core.hooksPath", "no-hooks")):
        git(work, "config", k, v)
    git(work, "checkout", "-q", "-b", "live-log")
    (work / "scripts" / "live").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "live" / "weekly.ps1", work / "scripts" / "live" / "weekly.ps1")
    (work / ".gitignore").write_text("runs/\ncalls.txt\n")
    git(work, "add", ".gitignore", "scripts/live/weekly.ps1")
    git(work, "commit", "-q", "-m", "base")
    git(work, "remote", "add", "origin", str(remote))
    git(work, "push", "-q", "origin", "live-log")
    (tmp_path / "stub.py").write_text(STUB)
    (tmp_path / "python.cmd").write_text(f'@"{sys.executable}" "{tmp_path / "stub.py"}" %*\n')
    return work


def weekly(repo, *args, **env):
    return subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(repo / "scripts" / "live" / "weekly.ps1"),
         "-Python", str(repo.parent / "python.cmd"), *args],
        capture_output=True, text=True, env={**os.environ, **env}, timeout=120)


def calls(repo):
    return [line.split()[0] for line in (repo / "calls.txt").read_text().splitlines()]


@needs_powershell
def test_run_order_commit_and_push(repo):
    r = weekly(repo)
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(repo) == ["snapshot", "forecast", "check", "resolve", "head", "notes"]
    text = (repo / "calls.txt").read_text()
    assert f"forecast --snapshot {SID} --limit 300" in text and "score" not in text
    assert git(repo, "log", "-1", "--format=%s").startswith("live log chain head 2")
    assert git(repo, "show", "--name-only", "--format=", "HEAD") == "runs/live/CHAIN_HEAD.txt"
    assert git(repo, "rev-parse", "HEAD") == git(repo, "rev-parse", "origin/live-log")
    # finishing the same snapshot again takes no new one and has nothing new to commit
    (repo / "calls.txt").unlink()
    n = git(repo, "rev-list", "--count", "HEAD")
    assert weekly(repo, "-Snapshot", SID).returncode == 0
    assert calls(repo)[0] == "forecast" and git(repo, "rev-list", "--count", "HEAD") == n


@needs_powershell
@pytest.mark.parametrize("step,ran", [("snapshot", ["snapshot"]), ("forecast", ["snapshot", "forecast"]),
                                      ("check", ["snapshot", "forecast", "check"]),
                                      ("resolve", ["snapshot", "forecast", "check", "resolve"])])
def test_a_failed_step_stops_the_run(repo, step, ran):
    r = weekly(repo, STUB_FAIL=step)
    assert r.returncode == 1 and "FAILED at step" in r.stdout, r.stdout + r.stderr
    assert calls(repo) == ran + ["notes"]
    assert git(repo, "rev-list", "--count", "HEAD") == "1"
    assert ("-Snapshot " + SID in r.stdout) == (step != "snapshot")


@needs_powershell
def test_a_failed_push_is_a_failure(repo):
    git(repo, "remote", "set-url", "origin", str(repo.parent / "missing.git"))
    r = weekly(repo)
    assert r.returncode == 1 and "FAILED at step 'git push'" in r.stdout, r.stdout + r.stderr


@needs_powershell
def test_incomplete_arms_still_push_the_head_and_exit_2(repo):
    r = weekly(repo, STUB_PROBLEM="1")
    assert r.returncode == 2 and "FINISHED WITH PROBLEMS" in r.stdout, r.stdout + r.stderr
    assert "--status incomplete" in (repo / "calls.txt").read_text()
    assert git(repo, "rev-parse", "HEAD") == git(repo, "rev-parse", "origin/live-log")


@needs_powershell
def test_dry_run_touches_nothing(repo):
    r = weekly(repo, "-DryRun")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (repo / "calls.txt").exists() and not (repo / "runs").exists()
    assert git(repo, "rev-list", "--count", "HEAD") == "1" and git(repo, "status", "--porcelain") == ""
    at = [r.stdout.index(f"step: {s}") for s in ("snapshot", "forecast", "verify", "resolve", "write CHAIN_HEAD",
                                                 "git add", "git commit", "git push", "run notes")]
    assert at == sorted(at) and "score.py" not in r.stdout
