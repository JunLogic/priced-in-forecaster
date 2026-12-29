# Daily data for the /forecast skill: a fresh Kalshi price snapshot and the offline news index, under E:\priced-in-pc\skill_data.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\skill\refresh_skill_data.ps1 [-DryRun]
#
# Public, read-only data. No model is called. Nothing is deleted: the last 3 snapshots stay, older ones move to skill_data\_old.
# It registers nothing. Exit codes: 0 done, 1 a step failed (see skill_data\refresh.log), 3 another refresh or a pilot task runs.
param([switch]$DryRun, [switch]$NoNews, [string]$Root = "", [string]$Python = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe")

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path $repo "src"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:PYTHONIOENCODING = "utf-8"

if (-not $DryRun) {
    # The pilot goes first: both jobs read the same public API at a polite pace.
    $busy = @(Get-ScheduledTask -TaskName "PricedInPilot*" -ErrorAction SilentlyContinue | Where-Object { $_.State -eq "Running" })
    if ($busy.Count -gt 0) {
        Write-Output ("A pilot task is running (" + $busy[0].TaskName + "): no refresh now.")
        exit 3
    }
}
$a = @("-m", "implied.method", "skill-refresh")
if ($DryRun) { $a += "--dry-run" }
if ($NoNews) { $a += "--no-news" }
if ($Root -ne "") { $a += @("--root", $Root) }
Set-Location $repo
& $Python @a
exit $LASTEXITCODE
