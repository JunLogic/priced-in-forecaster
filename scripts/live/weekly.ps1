# Weekly live-log job (D-80). One run, in this order:
#   snapshot -> forecast (select, label, arms, append) -> verify the hash chain -> resolve -> write CHAIN_HEAD.txt
#   -> commit it and push origin live-log.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\live\weekly.ps1 -Limit 300
#
#   -DryRun       print every step and touch nothing
#   -Snapshot ID  finish a failed run on its own snapshot (no second snapshot in a week)
#   -NoLlm        only the arms that need no model (B, P0); NOT a D-80 run
#
# Exit code: 0 complete; 1 a step failed and the run stopped; 2 the chain head was pushed but something is incomplete.
# Start, finish and "late" (finish more than 24 h after the snapshot) go to runs\live\RUN_NOTES.txt.
# score.py is never run here: scoring happens only at the pre-stated looks.
# WARNING: the forecast step calls Claude Haiku through `claude -p` and uses your Claude quota. Nothing registers itself.
param(
    [switch]$NoLlm,
    [int]$Limit = 300,
    [switch]$DryRun,
    [string]$Snapshot = "",
    [string]$Python = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # the live-log worktree
$runs = Join-Path $root "runs\live"
$log = Join-Path $runs "weekly.log"
$head = "runs/live/CHAIN_HEAD.txt"
$tools = "scripts\live\weekly_tools.py"
$env:CUDA_VISIBLE_DEVICES = "-1"                                 # the GPU belongs to the local model
$env:PYTHONPATH = Join-Path $root "src"
$env:PYTHONIOENCODING = "utf-8"
$env:GIT_TERMINAL_PROMPT = "0"                                   # an unattended run must fail, not wait for a password
if (-not $env:GIT_SSH -and -not $env:GIT_SSH_COMMAND) { $env:GIT_SSH_COMMAND = "ssh -o BatchMode=yes" }

$sid = $Snapshot
$start = [DateTimeOffset]::Now.ToString("o")
$script:step = "preflight"

function Say([string]$text) {
    $line = "[{0}] {1}" -f (Get-Date -Format s), $text
    Write-Host $line
    if (-not $DryRun) { Add-Content -Path $log -Value $line -Encoding utf8 }
}

# Run one external command; return its output lines. Under -DryRun only print it.
function Step([string]$name, [string]$exe, [string[]]$argv, [int[]]$ok = @(0)) {
    $script:step = $name
    $shown = ($argv | ForEach-Object { if ($_ -match "\s") { "`"$_`"" } else { $_ } }) -join " "
    Say "step: $name :: $(Split-Path -Leaf $exe) $shown"
    if ($DryRun) { return }
    $ErrorActionPreference = "Continue"   # PowerShell 5.1: stderr (git progress) must not abort; the exit code decides
    $out = @(& $exe @argv 2>&1 | ForEach-Object {
        $line = if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message } else { "$_" }
        Say "  $line"
        $line
    })
    $script:code = $LASTEXITCODE
    if ($ok -notcontains $script:code) { throw "exit code $script:code" }
    return $out
}

function Write-Note([string]$status) {
    $a = @($tools, "notes", "--start", $start, "--finish", [DateTimeOffset]::Now.ToString("o"), "--status", $status)
    if ($sid) { $a += @("--snapshot", $sid) }
    Step "run notes" $Python $a | Out-Null
}

Set-Location $root
if (-not $DryRun) { New-Item -ItemType Directory -Force $runs | Out-Null }
if ($DryRun) { Say "DRY RUN: nothing is run, written, committed or pushed" }
$problems = @()
try {
    $branch = Step "preflight: branch" "git" @("rev-parse", "--abbrev-ref", "HEAD")
    if (-not $DryRun -and "$branch" -ne "live-log") { throw "the worktree is on '$branch', not live-log" }

    if ($sid) {
        Say "step: snapshot :: skipped, finishing snapshot $sid"
    } else {
        $out = Step "snapshot" $Python @("scripts\live\snapshot.py")
        if ($DryRun) {
            $sid = "<snapshot id>"
        } else {
            $m = [regex]::Match(($out -join "`n"), '"snapshot_id":\s*"(\d{8}T\d{6}Z)"')
            if (-not $m.Success) { throw "snapshot.py printed no snapshot_id" }
            $sid = $m.Groups[1].Value
        }
    }

    $fa = @("scripts\live\forecast.py", "--snapshot", $sid, "--limit", "$Limit")
    if ($NoLlm) { $fa += "--no-llm" }
    Step "forecast (select with D-54 exclusions, label, arms, append)" $Python $fa | Out-Null

    $ca = @($tools, "check", "--snapshot", $sid)
    if ($NoLlm) { $ca += "--no-llm" }
    $problems += @(Step "verify the hash chain" $Python $ca | Where-Object { $_ -like "PROBLEM:*" })

    $out = Step "resolve" $Python @("scripts\live\resolve.py")
    $m = [regex]::Match(($out -join "`n"), '"errors":\s*(\d+)')
    if ($m.Success -and [int]$m.Groups[1].Value -gt 0) {
        $problems += "PROBLEM: resolve.py had $($m.Groups[1].Value) fetch errors (those markets are tried again next run)"
    }

    Step "write CHAIN_HEAD.txt" $Python @($tools, "head") | Out-Null

    Step "git add" "git" @("add", "-f", $head) | Out-Null
    Step "git diff (is there a new head?)" "git" @("diff", "--cached", "--quiet", "--", $head) @(0, 1) | Out-Null
    if ($DryRun -or $script:code -eq 1) {
        $msg = "live log chain head $(Get-Date -Format yyyy-MM-dd)"
        Step "git commit" "git" @("commit", "-m", $msg, "--", $head) | Out-Null
    } else {
        Say "CHAIN_HEAD.txt is unchanged: nothing to commit"
    }
    Step "git push" "git" @("push", "origin", "live-log") | Out-Null

    $status = if ($problems) { "incomplete" } else { "ok" }
    if ($NoLlm) { $status += "-no-llm" }
    Write-Note $status
} catch {
    $failed = $script:step
    $why = "$($_.Exception.Message)"
    Say "FAILED at step '$failed': $why"
    if ($sid) {
        Say "Do NOT run weekly.ps1 again without -Snapshot $sid (that would take a second snapshot this week)."
        Say "To finish this run: powershell -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath -Limit $Limit -Snapshot $sid"
    }
    try { Write-Note "failed at '$failed'" } catch { Say "the run notes could not be written either: $($_.Exception.Message)" }
    exit 1
}
if ($problems) {
    $problems | ForEach-Object { Say $_ }
    Say "FINISHED WITH PROBLEMS (chain head pushed). To retry the missing part: -Snapshot $sid"
    exit 2
}
if ($DryRun) { Say "DRY RUN complete" } else { Say "run complete" }
exit 0
