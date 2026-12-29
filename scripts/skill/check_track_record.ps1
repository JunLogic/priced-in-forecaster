# Score whatever has resolved: asks Kalshi's public API for the answers of the logged questions that are still open, scores the
# resolved ones and rewrites E:\priced-in-pc\DEMO\scoreboard.html (the track-record batches have their own card there).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\skill\check_track_record.ps1 [-Open]
#
# Public, read-only data; no model is called; an answer, once known, is kept in skill_data\outcomes.json and never asked for again.
# It registers nothing. Exit codes: 0 done, 1 some answers could not be fetched (shown on the page; tried again next time),
# 3 a pilot task is running (the pilot goes first).
param([switch]$Open, [string]$Python = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe")

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path $repo "src"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:PYTHONIOENCODING = "utf-8"

$busy = @(Get-ScheduledTask -TaskName "PricedInPilot*" -ErrorAction SilentlyContinue | Where-Object { $_.State -eq "Running" })
if ($busy.Count -gt 0) {
    Write-Output ("A pilot task is running (" + $busy[0].TaskName + "): no check now.")
    exit 3
}
$log = "E:\priced-in-pc\skill_data\track_record\check.log"
Set-Location $repo
$out = & $Python -m implied.method scoreboard 2>&1
$code = $LASTEXITCODE
$stamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
try { Add-Content -Path $log -Value ("$stamp exit=$code " + (($out | Out-String) -replace "\s+", " ").Substring(0, [Math]::Min(600, (($out | Out-String) -replace "\s+", " ").Length))) -Encoding utf8 } catch { }
$out | Write-Output
if ($Open) { Start-Process "E:\priced-in-pc\DEMO\scoreboard.html" }
exit $code
