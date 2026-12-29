"""scripts/method/pilot_tasks.ps1 without touching a real task: the scheduler's cmdlets are replaced by functions."""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell")
ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40
NAMES = ("PricedInPilotPull", "PricedInPilotDay", "PricedInPilotMidweekPull", "PricedInPilotMidweek")
FAKES = r"""
$global:T = @{}
foreach ($n in %s) { $global:T[$n] = [pscustomobject]@{ State = 'Ready'; Settings = [pscustomobject]@{ Priority = 7 }
    Actions = @([pscustomobject]@{ Execute = 'cmd'; Arguments = 'old' }) } }
function Get-ScheduledTask { param($TaskName) if (!$global:T[$TaskName]) { throw "no task $TaskName" }; $global:T[$TaskName] }
function Get-ScheduledTaskInfo { param($TaskName) [pscustomobject]@{ NextRunTime = 'soon' } }
function New-ScheduledTaskAction { param($Execute, $Argument) [pscustomobject]@{ Execute = $Execute; Arguments = $Argument } }
function Set-ScheduledTask { param($TaskName, $Action, $Settings) Write-Output "CHANGED $TaskName" | Out-Host
    $global:T[$TaskName].Actions = @($Action); $global:T[$TaskName].Settings = $Settings }
"""


def run(tmp_path, *args, guard='{"ok": true}', names=NAMES, extra=""):
    """The script in a throwaway checkout, with a stub guard and fake scheduler cmdlets."""
    here = tmp_path / "launch" / "scripts" / "method"
    here.mkdir(parents=True, exist_ok=True)
    (here / "run_hidden.py").write_text("", encoding="utf-8")
    (here / "pilot_guard.py").write_text(f"print('''{guard}''')", encoding="utf-8")
    fakes = FAKES % ", ".join(f"'{n}'" for n in names)
    cmd = f"{fakes}\n{extra}\n& '{ROOT / 'scripts' / 'method' / 'pilot_tasks.ps1'}' -Checkout '{tmp_path / 'launch'}' {' '.join(args)}"
    f = tmp_path / "t.ps1"
    f.write_text(cmd, encoding="utf-8-sig")
    p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(f)],
                       capture_output=True, text=True, timeout=90)
    return p.returncode, p.stdout + p.stderr


def test_dry_run_prints_the_four_commands_and_changes_nothing(tmp_path):
    rc, out = run(tmp_path, "-SignedOff", SHA, "-DryRun")
    assert rc == 0 and "CHANGED" not in out
    lines = [x for x in out.splitlines() if x.startswith("PricedIn")]
    assert [x.split(" | ")[0] for x in lines] == list(NAMES)
    assert all("pythonw.exe" in x and 'scripts\\method\\run_hidden.py"' in x for x in lines)
    assert lines[0].endswith(f"asof.log pilot_asof.ps1 -SignedOff {SHA}")
    assert lines[1].endswith("day.log pilot_day.ps1 -PlanFile auto -NewsCapGb 20")
    assert lines[2].endswith(f"asof.log pilot_asof.ps1 -Midweek -SignedOff {SHA}")
    assert lines[3].endswith("day.log midweek.ps1 -PlanFile auto -NewsCapGb 20")


def test_all_four_are_changed_and_read_back(tmp_path):
    rc, out = run(tmp_path, "-SignedOff", SHA)
    assert rc == 0, out
    assert out.count("CHANGED") == 4 and out.count("OK  PricedIn") == 4


@pytest.mark.parametrize("kw, said", [
    ({"guard": '{"ok": false, "refused": "uncommitted changes"}'}, "uncommitted changes"),
    ({"names": NAMES[:3]}, "no task PricedInPilotMidweek"),
    ({"extra": "$global:T['PricedInPilotDay'].State = 'Running'"}, "PricedInPilotDay is running")])
def test_nothing_is_changed_when_one_thing_is_wrong(tmp_path, kw, said):
    rc, out = run(tmp_path, "-SignedOff", SHA, **kw)
    assert rc != 0 and said in " ".join(out.split()) and "CHANGED" not in out


def test_a_change_that_did_not_take_is_reported(tmp_path):
    rc, out = run(tmp_path, "-SignedOff", SHA, extra="function Set-ScheduledTask { param($TaskName, $Action, $Settings) }")
    assert rc != 0 and out.count("BAD PricedIn") == 4 and "do not start the pilot" in " ".join(out.split())


def test_a_short_commit_is_refused(tmp_path):
    rc, out = run(tmp_path, "-SignedOff", "81083a5")
    assert "Cannot validate argument on parameter 'SignedOff'" in " ".join(out.split()) and "CHANGED" not in out and "OK  " not in out
