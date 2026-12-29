"""D-92.2 and D-93.1: the pilot scripts run only in the one pilot checkout, on the pinned code, with today's plan."""

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("pilot_guard", ROOT / "scripts" / "method" / "pilot_guard.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
NOW = datetime(2026, 12, 20, 3, 0, 5, tzinfo=timezone.utc)      # Sun 20 Dec 14:00:05 in Melbourne


def git(d, *a):
    p = subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                        "-c", "core.autocrlf=false", *a], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def commit(d, files: dict, msg="x") -> str:
    for rel, text in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    git(d, "add", "-A")
    git(d, "commit", "-q", "-m", msg)
    return git(d, "rev-parse", "HEAD")


PIN1 = {"eval/method_v1/pilot/pilot_pull_1.json": "A" * 64}
SEAL = {"pinned_candidates": PIN1, "max_looks_per_unit": 1}


@pytest.fixture
def repo(tmp_path):
    d = tmp_path / "launch"
    d.mkdir()
    git(d, "init", "-q", "-b", "pilot")
    (d / "runs" / "method" / "sealed").mkdir(parents=True)
    (d / "runs" / "method" / "sealed" / "STORE.json").write_text("{}", encoding="utf-8")
    sha = commit(d, {".gitignore": "runs/\n", "src/a.py": "x = 1\n", G.SEAL: json.dumps(SEAL)})
    return d, sha


def check(d, sha, **kw):
    return G.check_checkout(d, sha, **{"launch": d, "here": d, **kw})


def seal_with(**kw):
    return json.dumps({**SEAL, **kw})


LIVE = "eval/method_v1/pilot/live/pilot_pull_1_20261220T010000Z.json"


def test_the_pinned_commit_passes_and_so_do_the_pilots_own_data_commits(repo):
    d, sha = repo
    assert check(d, sha) == sha
    commit(d, {LIVE: "{}", G.SEAL: seal_with(pinned_candidates={**PIN1, LIVE: "B" * 64})})
    head = commit(d, {"eval/method_v1/chain_heads/pilot-1-3.json": "{}"})
    assert check(d, sha) == head


@pytest.mark.parametrize("files, why", [
    ({"src/a.py": "x = 2\n"}, "src/a.py"),
    ({"scripts/method/new.ps1": "x"}, "new.ps1"),
    ({G.SEAL: seal_with(max_looks_per_unit=9)}, "more than new live pins"),
    ({G.SEAL: seal_with(pinned_candidates={})}, "more than new live pins"),
    ({G.SEAL: seal_with(pinned_candidates={"eval/method_v1/pilot/pilot_pull_1.json": "C" * 64})}, "more than new live pins"),
    ({G.SEAL: seal_with(pinned_candidates={**PIN1, "eval/method_v1/pilot/x.json": "C" * 64})}, "more than new live pins")])
def test_any_other_change_since_the_pinned_commit_is_refused(repo, files, why):
    d, sha = repo
    commit(d, files)
    with pytest.raises(G.Refused, match=why):
        check(d, sha)


def test_an_edited_live_packet_is_refused(repo):
    d, _ = repo
    sha = commit(d, {LIVE: "{}"})
    commit(d, {LIVE: '{"edited": 1}'})
    with pytest.raises(G.Refused, match="M eval/method_v1/pilot/live"):
        check(d, sha)


def test_a_change_that_was_reverted_later_is_still_seen(repo):
    d, sha = repo
    commit(d, {"src/a.py": "x = 2\n"})
    commit(d, {"src/a.py": "x = 1\n"})
    with pytest.raises(G.Refused, match="src/a.py"):
        check(d, sha)


def test_another_checkout_a_missing_store_or_a_dirty_tree_is_refused(repo, tmp_path):
    d, sha = repo
    with pytest.raises(G.Refused, match="not the pilot checkout"):
        check(d, sha, launch=tmp_path / "other")
    with pytest.raises(G.Refused, match="not in the pilot checkout"):
        check(d, sha, here=tmp_path)
    for bad in ("", None, sha[:9], "HEAD"):
        with pytest.raises(G.Refused, match="no pinned commit"):
            check(d, bad)
    (d / "src" / "a.py").write_text("x = 3\n", encoding="utf-8")
    with pytest.raises(G.Refused, match="uncommitted"):
        check(d, sha)
    (d / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (d / "src" / "b.py").write_text("y = 1\n", encoding="utf-8")
    with pytest.raises(G.Refused, match="untracked code"):
        check(d, sha)
    (d / "src" / "b.py").rename(tmp_path / "b.py")
    assert check(d, sha) == sha
    (d / "runs" / "method" / "sealed" / "STORE.json").rename(tmp_path / "STORE.json")
    with pytest.raises(G.Refused, match="no sealed store"):
        check(d, sha)


def test_a_commit_that_does_not_descend_from_the_pinned_one_is_refused(repo):
    d, sha = repo
    later = commit(d, {"eval/method_v1/chain_heads/a.json": "{}"})
    git(d, "checkout", "-q", "-b", "side", sha)
    commit(d, {"eval/method_v1/chain_heads/b.json": "{}"})
    with pytest.raises(G.Refused, match="does not descend"):
        check(d, later)
    git(d, "checkout", "-q", "--detach")
    with pytest.raises(G.Refused, match="detached"):
        check(d, sha)


def test_the_real_pilot_checkout_is_the_default():
    assert G.LAUNCH == Path(r"E:\priced-in-pc\priced-in-launch74")


# ------------------------------------------------------------------ plans
def plan(tmp_path, name="day-20261220.json", as_of="2026-12-20T01:00:05Z", **kw):
    (tmp_path / name).write_text(json.dumps({"as_of_utc": as_of, "midweek": False, "head": "h", "checkout": "c", **kw}),
                                 encoding="utf-8-sig")     # PowerShell 5 writes a BOM
    return tmp_path


def test_a_14_00_run_waits_out_the_rest_of_the_lag_of_a_12_00_pull(tmp_path):
    got = G.todays_plan(plan(tmp_path), "day", NOW)
    assert got["path"].endswith("day-20261220.json") and got["head"] == "h"
    assert got["wait_s"] == 15 * 60 - 5                         # as_of 12:00:05 -> slot 12:15 -> ready 14:15
    assert G.todays_plan(tmp_path, "day", NOW + timedelta(minutes=20))["wait_s"] == 0


@pytest.mark.parametrize("kw, now, why", [
    ({}, NOW - timedelta(minutes=16), "under 2 h old"),
    ({"as_of": "2026-12-20T02:30:00Z"}, NOW, "under 2 h old"),
    ({"as_of": "2026-12-19T01:00:05Z"}, NOW, "not today"),
    ({"as_of": "2026-12-20T05:00:00Z"}, NOW, "future"),
    ({"as_of": "2026-12-19T13:30:00Z"}, NOW, "older than 12 h"),
    ({"midweek": True}, NOW, "not a day plan"),
    ({"as_of": "2026-12-20T01:00:05"}, NOW, "not a plan"),
    ({}, NOW + timedelta(days=1), "no plan for today"), ({"name": "midweek-20261220.json"}, NOW, "no plan for today")])
def test_a_missing_old_young_or_wrong_plan_is_refused(tmp_path, kw, now, why):
    with pytest.raises(G.Refused, match=why):
        G.todays_plan(plan(tmp_path, **kw), "day", now)


def test_dates_are_melbourne_dates():
    late = datetime(2026, 12, 19, 13, 30, tzinfo=timezone.utc)  # 00:30 on the 20th in Melbourne
    assert G.plan_path("p", "day", late).name == "day-20261220.json"
    assert G.plan_path("p", "day", late, 3).name == "day-20261217.json"


def test_the_command_prints_one_json_line_and_exits_1_on_a_refusal(tmp_path, capsys):
    assert G.main(["plan", "--plans", str(plan(tmp_path)), "--kind", "day"], now=NOW) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert G.main(["plan", "--plans", str(tmp_path), "--kind", "midweek"], now=NOW) == 1
    assert "no plan" in json.loads(capsys.readouterr().out)["refused"]


# ------------------------------------------------------------------ the PowerShell scripts
@pytest.mark.skipif(sys.platform != "win32" or not Path(r"E:\priced-in-pc\priced-in\.venv\Scripts\python.exe").exists(),
                    reason="the scripts run on the pilot PC only")
def test_the_scripts_dry_run_and_refuse(tmp_path):
    def ps(script, *a):
        p = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            str(ROOT / "scripts" / "method" / script), *a, "-PlansDir", str(tmp_path)], capture_output=True, text=True)
        return p.returncode, " ".join((p.stdout + p.stderr).split())
    code, out = ps("pilot_asof.ps1", "-DryRun")
    assert code == 0 and "priced-in-launch74" in out and str(tmp_path / "day-") in out
    code, out = ps("pilot_asof.ps1", "-Midweek", "-DryRun")
    assert code == 0 and str(tmp_path / "midweek-") in out and str(tmp_path / "day-") in out
    for script in ("pilot_day.ps1", "midweek.ps1"):
        code, out = ps(script, "-PlanFile", "auto", "-DryRun")
        assert code == 0 and "no plan for today" in out
        code, out = ps(script, "-PlanFile", "auto")
        assert code == 1 and "Refused: no plan for today" in out
    code, out = ps("pilot_asof.ps1")
    assert code == 1 and "Refused" in out and not list(tmp_path.iterdir())
    code, out = ps("pilot_day.ps1", "-Bank", "b", "-AsOfUtc", "2026-12-20T01:00:00Z", "-Batch", "x", "-Checkout", "c")
    assert code == 1 and "needs a plan file" in out
