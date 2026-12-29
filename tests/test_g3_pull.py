"""G3 pull script (§13 item 7): the exact A1.2 command, the clock, the target, pm.db's hash, UTC stamps, failures and the
new file's SHA-256. The clock is faked and the runner stubbed: nothing here can reach Polymarket or write the real
December file."""

import json
import re
import socket
import subprocess
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from g3_gitrepo import make_repo
from implied.forecaster.g3 import guards as G
from implied.forecaster.g3 import pull as P
from implied.forecaster.g3.common import sha256_file

ROOT = Path(__file__).resolve().parents[1]
REAL = (ROOT / "docs/build/G3_PREREG_DRAFT.md").read_text(encoding="utf-8")
LATE = datetime(2027, 1, 4, 3, 30, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any socket use or HTTP call in these tests is a bug."""
    def boom(*a, **k):
        raise AssertionError("network access attempted in a pull test")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    from implied.data.sources import polymarket
    monkeypatch.setattr(polymarket.PolymarketClient, "__init__", boom, raising=True)


class Clock:
    def __init__(self, *times):
        self.times = list(times)

    def __call__(self):
        return self.times.pop(0) if len(self.times) > 1 else self.times[0]


def fake_pm(workdir: Path) -> Path:
    p = workdir / "pm.db"
    p.write_bytes(b"pretend this is pm.db")
    return p


@pytest.fixture
def env(tmp_path):
    repo = make_repo(tmp_path)
    work = tmp_path / "pc"
    work.mkdir()
    pm = fake_pm(work)
    cfg = G.GuardConfig(**{**repo.cfg.__dict__, "pm_db_sha256": sha256_file(pm)})
    return {"repo": repo, "cfg": cfg, "work": work, "pm": pm, "tmp": tmp_path}


def stub_ok(args, workdir, repo):
    (workdir / args[args.index("--db") + 1]).write_bytes(b"synthetic december snapshot, stub")
    return P.Outcome(0, "metadata: 12 markets\n{'markets': 12, 'prices_fetched': 9, 'skipped': 0, 'failed': 2}\n"
                        "{'markets': 3, 'prices_fetched': 3, 'skipped': 0, 'failed': 1}\n",
                     "  prices failed for syn:1: 500\n  prices failed for syn:2: 500\n  prices failed for syn:3: 500\n")


def test_registered_command_is_the_amendment_1_command():
    assert P.registered_command() == ("implied forecaster ingest --db pm-2027-01.db --closed-from 2026-12-08 "
                                      "--closed-to 2027-01-04 --events 700 --active-events 300 --min-volume 20000")
    m = re.search(r"```\s*\n\s*(implied forecaster ingest --db pm-2027-01\.db --closed-from 2026-12-08 --closed-to 2027-01-04"
                  r"[^\n]*)\n\s*```", REAL.split("## Amendment 1", 1)[1])
    assert m and m.group(1).strip() == P.registered_command()  # the frozen text says the same
    old = re.search(r"(implied forecaster ingest --db pm-2027-01\.db --closed-from 2026-12-08 --closed-to 2027-01-02[^\n]*)", REAL)
    assert old and old.group(1) != P.registered_command()  # the superseded stage-1 command is NOT what runs
    assert P.TARGET_NAME == "pm-2027-01.db" and P.EARLIEST_UTC == datetime(2027, 1, 4, tzinfo=timezone.utc)


def test_the_real_ingest_cli_accepts_exactly_these_arguments():
    from implied.cli import main  # noqa: F401
    import argparse
    from implied.forecaster.cli import add_parser
    ap = argparse.ArgumentParser()
    add_parser(ap.add_subparsers(dest="cmd"))
    ns = ap.parse_args(list(P.INGEST_ARGS))
    assert (ns.action, ns.db, ns.closed_from, ns.closed_to, ns.events, ns.active_events, ns.min_volume) == \
        ("ingest", "pm-2027-01.db", "2026-12-08", "2027-01-04", 700, 300, 20000)


def test_refuses_before_2027_01_04_utc_even_one_second(env):
    called = []
    for t in (datetime(2026, 12, 8, tzinfo=timezone.utc), datetime(2027, 1, 3, 23, 59, 59, tzinfo=timezone.utc)):
        with pytest.raises(P.PullRefused, match="on or after 2027-01-04T00:00:00Z"):
            P.run_pull(env["cfg"], workdir=env["work"], runner=lambda *a: called.append(a), clock=Clock(t), pm_db=env["pm"])
    assert not called and not (env["work"] / P.TARGET_NAME).exists()
    # a clock that is not UTC-aware is refused rather than guessed
    with pytest.raises(P.PullRefused, match="timezone-aware"):
        P.run_pull(env["cfg"], workdir=env["work"], runner=stub_ok, clock=Clock(datetime(2027, 2, 1)), pm_db=env["pm"])
    # exactly at the instant is allowed
    P.run_pull(env["cfg"], workdir=env["work"], runner=stub_ok, clock=Clock(P.EARLIEST_UTC, P.EARLIEST_UTC,
               P.EARLIEST_UTC + timedelta(minutes=5)), pm_db=env["pm"], log=lambda *_: None)


def test_a_local_timezone_clock_is_converted_to_utc(env):
    melbourne = timezone(timedelta(hours=11))
    early = datetime(2027, 1, 4, 10, 59, tzinfo=melbourne)  # 4 Jan 10:59 in Melbourne = 3 Jan 23:59 UTC
    with pytest.raises(P.PullRefused):
        P.run_pull(env["cfg"], workdir=env["work"], runner=stub_ok, clock=Clock(early), pm_db=env["pm"])


def test_refuses_pm_db_as_target_and_existing_target(env):
    for name in ("pm.db",):
        with pytest.raises(P.PullRefused, match="is pm.db"):
            P.run_pull(env["cfg"], workdir=env["work"], runner=stub_ok, clock=Clock(LATE), pm_db=env["pm"], target_name=name,
                       args=tuple(a if a != P.TARGET_NAME else name for a in P.INGEST_ARGS))
    # a copy of pm.db under another name is refused by hash
    (env["work"] / "other.db").write_bytes(env["pm"].read_bytes())
    with pytest.raises(P.PullRefused, match="is pm.db"):
        P.run_pull(env["cfg"], workdir=env["work"], runner=stub_ok, clock=Clock(LATE), pm_db=env["pm"], target_name="other.db",
                   args=tuple(a if a != P.TARGET_NAME else "other.db" for a in P.INGEST_ARGS))
    (env["work"] / P.TARGET_NAME).write_bytes(b"already here")
    with pytest.raises(P.PullRefused, match="already exists"):
        P.run_pull(env["cfg"], workdir=env["work"], runner=stub_ok, clock=Clock(LATE), pm_db=env["pm"])
    assert (env["work"] / P.TARGET_NAME).read_bytes() == b"already here"  # untouched
    with pytest.raises(P.PullRefused, match="target file name"):
        P.run_pull(env["cfg"], workdir=env["work"], runner=stub_ok, clock=Clock(LATE), pm_db=env["pm"], target_name="x.db")


def test_refuses_when_the_freeze_guards_fail(env):
    # tree dirty -> refused before the runner is called
    (env["repo"].path / "src/implied/forecaster/other.py").write_text("x = 3\n")
    called = []
    with pytest.raises(G.GuardError, match="tracked tree is clean"):
        P.run_pull(env["cfg"], workdir=env["work"], runner=lambda *a: called.append(a), clock=Clock(LATE), pm_db=env["pm"])
    assert not called
    # pm.db hash wrong -> refused
    cfg = G.GuardConfig(**{**env["cfg"].__dict__, "pm_db_sha256": "0" * 64})
    import subprocess as sp
    sp.run(["git", "-C", str(env["repo"].path), "checkout", "--", "src/implied/forecaster/other.py"], check=True)
    with pytest.raises(G.GuardError, match="pm.db SHA-256"):
        P.run_pull(cfg, workdir=env["work"], runner=lambda *a: called.append(a), clock=Clock(LATE), pm_db=env["pm"])
    assert not called


def test_refuses_before_the_stage2_freeze(tmp_path):
    repo = make_repo(tmp_path, with_stage2=False)
    work = tmp_path / "pc"
    work.mkdir()
    pm = fake_pm(work)
    cfg = G.GuardConfig(**{**repo.cfg.__dict__, "pm_db_sha256": sha256_file(pm)})
    with pytest.raises(G.GuardError, match="stage-2 commit named"):
        P.run_pull(cfg, workdir=work, runner=stub_ok, clock=Clock(LATE), pm_db=pm)


def test_refuses_when_the_ingest_code_changed(env):
    env["repo"].write("src/implied/data/ingest.py", "# not the frozen ingest\n")
    with pytest.raises(G.GuardError, match="ingest.py unchanged since the stage-1 commit"):
        P.run_pull(env["cfg"], workdir=env["work"], runner=stub_ok, clock=Clock(LATE), pm_db=env["pm"])


def test_successful_pull_records_utc_times_failures_and_the_new_hash(env):
    cfg, work = env["cfg"], env["work"]
    seen = []
    runner = lambda args, wd, repo: (seen.append((args, wd, repo)), stub_ok(args, wd, repo))[1]  # noqa: E731
    t0 = datetime(2027, 1, 4, 1, 2, 3, tzinfo=timezone.utc)
    clock = Clock(t0, t0, t0 + timedelta(hours=2, minutes=1))  # now, start, end
    pm_before = sha256_file(env["pm"])
    entry = P.run_pull(cfg, workdir=work, runner=runner, clock=clock, pm_db=env["pm"], log=lambda *_: None)
    assert seen == [(P.INGEST_ARGS, work, cfg.repo)]  # the exact command, run in the working directory, frozen checkout's code
    target = work / P.TARGET_NAME
    assert entry["sha256"] == sha256_file(target) and entry["status"] == "ok"
    assert (entry["start_utc"], entry["end_utc"]) == ("2027-01-04T01:02:03Z", "2027-01-04T03:03:03Z")
    assert entry["failed_price_fetches"] == {"reported_by_ingest": 3, "stderr_lines": 3, "recorded": 3}
    assert entry["pm_db_sha256_before"] == entry["pm_db_sha256_after"] == pm_before == sha256_file(env["pm"])
    # the hash is recorded in TEST_LOG before anything else can happen
    log = (cfg.repo / cfg.test_log).read_text(encoding="utf-8")
    assert G.SNAPSHOT_HEADER in log and f"`{entry['sha256']}`" in log and "2027-01-04T01:02:03Z" in log
    assert "failed price fetches: 3" in log
    assert G.exec_rows(cfg) == []  # a registration record, not an execution row
    G.check_clean_tree(cfg)  # the pull left the record uncommitted; the builder wants it committed
    assert G.recorded_snapshot_sha(cfg) is None
    env["repo"].commit_all("record snapshot hash")
    assert G.recorded_snapshot_sha(cfg) == entry["sha256"]
    # a second pull into the same target is refused (never resumed or merged)
    with pytest.raises(P.PullRefused, match="already exists"):
        P.run_pull(cfg, workdir=work, runner=stub_ok, clock=Clock(LATE), pm_db=env["pm"])


def test_failed_price_fetch_counter_reads_both_sources():
    assert P.failed_fetches(P.Outcome(0, "{'failed': 0}\n{'failed': 4}", "")) == \
        {"reported_by_ingest": 4, "stderr_lines": 0, "recorded": 4}
    assert P.failed_fetches(P.Outcome(0, "", "prices failed for a\nprices failed for b"))["recorded"] == 2


def test_crash_keeps_the_partial_file_and_restarts_into_an_empty_target(env):
    cfg, work = env["cfg"], env["work"]
    calls = []

    def crashing(args, wd, repo):
        (wd / P.TARGET_NAME).write_bytes(b"half a snapshot")
        calls.append("crash")
        return P.Outcome(1, "metadata: 5 markets", "Traceback ... ConnectionError")

    t0 = datetime(2027, 1, 4, 6, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(P.PullFailed, match="Partial file kept"):
        P.run_pull(cfg, workdir=work, runner=crashing, clock=Clock(t0, t0, t0 + timedelta(minutes=9)), pm_db=env["pm"])
    assert not (work / P.TARGET_NAME).exists()
    partial = list(work.glob("pm-2027-01.partial-attempt1-*.db"))
    assert len(partial) == 1 and partial[0].read_bytes() == b"half a snapshot"  # kept, not deleted, not resumed
    log = [json.loads(x) for x in (work / P.LOG_NAME).read_text(encoding="utf-8").splitlines()]
    assert log[0]["status"] == "failed" and log[0]["partial_file"] == str(partial[0]) and "exit code 1" in log[0]["error"]
    assert G.recorded_snapshot_sha(cfg) is None and "G3 December snapshot" not in (cfg.repo / cfg.test_log).read_text()
    # an exception inside the runner is handled the same way (no file written this time)
    def raising(args, wd, repo):
        raise ConnectionError("network down")
    with pytest.raises(P.PullFailed, match="ConnectionError"):
        P.run_pull(cfg, workdir=work, runner=raising, clock=Clock(t0 + timedelta(hours=1)), pm_db=env["pm"])
    # the restart: same command into an empty target; the record discloses it and lists the partial files
    entry = P.run_pull(cfg, workdir=work, runner=stub_ok, clock=Clock(t0 + timedelta(hours=2)), pm_db=env["pm"],
                       log=lambda *_: None)
    assert entry["attempt"] == 3 and entry["restart_note"].startswith("RESTART: attempt 3 after 2 crashed attempt(s)")
    assert str(partial[0]) in entry["restart_note"]
    assert (work / P.TARGET_NAME).read_bytes() == b"synthetic december snapshot, stub"  # an empty target was used
    assert "RESTART: attempt 3" in (cfg.repo / cfg.test_log).read_text(encoding="utf-8")


def test_exit_zero_without_a_file_is_a_failure(env):
    with pytest.raises(P.PullFailed, match="wrote no file"):
        P.run_pull(env["cfg"], workdir=env["work"], runner=lambda *a: P.Outcome(0), clock=Clock(LATE), pm_db=env["pm"])


def test_pm_db_changed_during_the_pull_stops_everything(env):
    def tamper(args, wd, repo):
        env["pm"].write_bytes(b"changed")
        return stub_ok(args, wd, repo)
    with pytest.raises(P.PullRefused, match="pm.db changed during the pull"):
        P.run_pull(env["cfg"], workdir=env["work"], runner=tamper, clock=Clock(LATE), pm_db=env["pm"])


def test_default_runner_uses_the_frozen_checkout_and_the_workdir(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, cwd=None, capture_output=None, text=None):
        seen.update(cmd=cmd, cwd=cwd)
        return subprocess.CompletedProcess(cmd, 0, "out", "err")

    monkeypatch.setattr(P.subprocess, "run", fake_run)
    out = P.default_runner(P.INGEST_ARGS, tmp_path, ROOT)
    assert out.returncode == 0 and seen["cwd"] == tmp_path
    assert seen["cmd"][-len(P.INGEST_ARGS):] == list(P.INGEST_ARGS) and "from implied.cli import main" in seen["cmd"][2]
    assert repr(str(ROOT / "src")) in seen["cmd"][2]


def test_no_december_snapshot_file_was_created_by_these_tests():
    """Last line of defence: the real December file (and any file of that name) must not exist."""
    assert not Path("E:/priced-in-pc/pm-2027-01.db").exists()
    assert not list(ROOT.rglob("pm-2027-01*.db"))
