"""scripts/method/live_weekly.ps1 (D-80, D-97) end to end in a throwaway live-log checkout with its own bare "origin". The programs it
starts are stubs that answer like the real ones: nothing is pulled, no model is called, nothing is pushed anywhere."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts/method/live_weekly.ps1"
SID = "20261229T000003Z"
LOGGED = '''
import json, os, sys
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as f: f.write(json.dumps([os.path.basename(sys.argv[0]), *sys.argv[1:]]) + "\\n")
'''
# the lines of the real run of 22 Dec 2026: progress first, then one JSON object over several lines
SNAPSHOT = LOGGED + f'''
print("kalshi page 25: 5000 events, 11014 in scope")
print("kalshi page 50: 10000 events, 31339 in scope")
mode = os.environ.get("STUB_SNAPSHOT", "")
tries = sum('"snapshot.py"' in x for x in open(os.environ["STUB_LOG"], encoding="utf-8"))
if mode == "crash":
    sys.exit(1)
if mode == "stop" or mode == "hiccup" and tries < 3:
    print("STOP: no market was collected from any venue; nothing is written to live.db"); sys.exit(2)
if mode == "noid":
    print(json.dumps({{"markets": 3}}, indent=1)); sys.exit(0)
pm = {{"status": "ok", "events": 7}} if mode == "polymarket" else {{"status": "skipped"}}
print(json.dumps({{"snapshot_id": "{SID}", "markets": 46361, "venues": {{"kalshi": {{"events": 16135, "status": "ok"}}, "polymarket": pm}},
                  "manifest_sha256": "AB", "raw_files": 82, "raw_bytes": 1}}, indent=None if mode == "oneline" else 1))
if mode == "after":
    print("a late line {{ after the JSON")
'''
FORECAST = LOGGED + 'print("[2026-12-29 10:20:00] forecasts"); sys.exit(int(os.environ.get("STUB_FORECAST_RC", "0")))\n'
TOOLS = LOGGED + '''
import pathlib
if sys.argv[1] == "check":
    print(json.dumps({"ok": True})); print(os.environ.get("STUB_PROBLEM", ""))
if sys.argv[1] == "head":
    p = pathlib.Path("runs/live/CHAIN_HEAD.txt"); p.parent.mkdir(parents=True, exist_ok=True); p.write_text("2026-12-29 seq 81 head AB\\n")
'''


class Weekly:
    def __init__(self, tmp):
        self.live, self.log, self.origin = tmp / "live", tmp / "calls.jsonl", tmp / "origin.git"
        here, tools = tmp / "fixed copy", self.live / "scripts/live"
        here.mkdir()
        tools.mkdir(parents=True)
        self.script = here / "live_weekly.ps1"
        text = SCRIPT.read_text(encoding="utf-8")
        real = r"$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'"
        assert text.count(real) == 1
        self.script.write_text(text.replace(real, f"$py = '{sys.executable}'"), encoding="utf-8")
        (here / "resolve_live_kalshi.py").write_text(LOGGED + 'sys.exit(int(os.environ.get("STUB_RESOLVE_RC", "0")))\n', encoding="utf-8")
        for name, body in (("snapshot.py", SNAPSHOT), ("forecast.py", FORECAST), ("weekly_tools.py", TOOLS)):
            (tools / name).write_text(body, encoding="utf-8")
        subprocess.run(["git", "init", "-q", "--bare", str(self.origin)], check=True)
        self.git("init", "-q", "-b", "live-log")
        for k, v in (("user.name", "t"), ("user.email", "t@example.com"), ("commit.gpgsign", "false"), ("core.autocrlf", "false")):
            self.git("config", k, v)
        self.git("remote", "add", "origin", str(self.origin))
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "live-log")

    def git(self, *a):
        p = subprocess.run(["git", "-C", str(self.live), *a], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return p.stdout.strip()

    def run(self, *a, **env):
        p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(self.script),
                            "-Checkout", str(self.live), "-RetrySeconds", "0", *a], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
                           env={**os.environ, "STUB_LOG": str(self.log), **env})
        return p.returncode, " ".join((p.stdout + p.stderr).split())

    def calls(self):
        return [json.loads(x) for x in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []


@pytest.fixture
def weekly(tmp_path):
    if not shutil.which("powershell.exe"):
        pytest.skip("no Windows PowerShell")
    return Weekly(tmp_path)


@pytest.mark.parametrize("mode", ["", "oneline", "after"])
def test_the_snapshot_id_is_read_behind_the_progress_lines(weekly, mode):
    """22 Dec 2026: ConvertFrom-Json got the progress lines too and the week made no forecast."""
    rc, out = weekly.run(STUB_SNAPSHOT=mode)
    assert rc == 0, out
    names = [c[:2] for c in weekly.calls()]
    assert names == [["snapshot.py", "--venues"], ["forecast.py", "--snapshot"], ["weekly_tools.py", "check"], ["resolve_live_kalshi.py"],
                     ["weekly_tools.py", "head"], ["weekly_tools.py", "notes"]]
    assert weekly.calls()[1] == ["forecast.py", "--snapshot", SID, "--limit", "300"] and "--status" in weekly.calls()[-1]
    assert weekly.calls()[-1][-1] == "ok" and "kalshi page 50" in out
    pushed = subprocess.run(["git", "-C", str(weekly.origin), "show", "live-log:runs/live/CHAIN_HEAD.txt"], capture_output=True, text=True)
    assert pushed.stdout == "2026-12-29 seq 81 head AB\n"


def test_only_kalshi_is_asked_for_and_a_polymarket_read_stops_the_run(weekly):
    """D-85: no Polymarket read before the G3 pull of 4 Jan 2027."""
    rc, out = weekly.run(STUB_SNAPSHOT="polymarket")
    assert weekly.calls()[0] == ["snapshot.py", "--venues", "kalshi"]
    assert rc == 1 and "Polymarket" in out and not any(c[0] == "forecast.py" for c in weekly.calls())


@pytest.mark.parametrize("mode, said, tries", [("stop", "Weekly snapshot failed", 3), ("crash", "Weekly snapshot failed", 1),
                                               ("noid", "no snapshot id", 1)])
def test_a_failed_snapshot_stops_before_the_forecasts_and_leaves_a_note(weekly, mode, said, tries):
    """Only exit code 2 (nothing collected, nothing written to live.db) is tried again; a lost week is recorded (D-80)."""
    rc, out = weekly.run(STUB_SNAPSHOT=mode)
    assert rc == 1 and said in out and [c[0] for c in weekly.calls()] == ["snapshot.py"] * tries + ["weekly_tools.py"]
    note = weekly.calls()[-1]
    assert note[1] == "notes" and "--snapshot" not in note and "no snapshot" in note[-1]


def test_a_network_hiccup_does_not_lose_the_week(weekly):
    rc, out = weekly.run(STUB_SNAPSHOT="hiccup")
    assert rc == 0, out
    assert [c[0] for c in weekly.calls()][:4] == ["snapshot.py"] * 3 + ["forecast.py"] and weekly.calls()[-1][-1] == "ok"


def test_a_week_is_resumed_without_a_second_snapshot(weekly):
    rc, out = weekly.run(STUB_FORECAST_RC="1")
    assert rc == 1 and f"-Snapshot {SID}" in out and weekly.calls()[-1][-1] == "failed"
    weekly.log.unlink()
    rc, out = weekly.run("-Snapshot", SID)
    assert rc == 0 and weekly.calls()[0] == ["forecast.py", "--snapshot", SID, "--limit", "300"]


def test_the_skipped_week_is_not_made_up(weekly):
    """D-97.1: 22 Dec is skipped, not run late."""
    rc, out = weekly.run("-Snapshot", "20261221T230004Z")
    assert rc == 1 and "D-97" in out and weekly.calls() == []


@pytest.mark.parametrize("env", [{"STUB_PROBLEM": "PROBLEM: no HP forecast is logged"}, {"STUB_RESOLVE_RC": "1"}])
def test_an_incomplete_week_pushes_its_head_and_says_so(weekly, env):
    rc, out = weekly.run(**env)
    assert rc == 2 and weekly.calls()[-1][-1] == "incomplete"
    assert "live-log" in subprocess.run(["git", "-C", str(weekly.origin), "branch"], capture_output=True, text=True).stdout


def test_other_branches_staged_files_and_dry_runs_start_nothing(weekly):
    assert weekly.run("-DryRun")[0] == 0 and weekly.calls() == []
    (weekly.live / "x.txt").write_text("x", encoding="utf-8")
    weekly.git("add", "x.txt")
    rc, out = weekly.run()
    assert rc == 1 and "staged changes" in out and weekly.calls() == []
    weekly.git("reset", "-q")
    weekly.git("checkout", "-q", "-b", "other")
    rc, out = weekly.run()
    assert rc == 1 and "live-log checkout" in out and weekly.calls() == []
