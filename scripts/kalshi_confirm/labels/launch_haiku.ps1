# Starts the Kalshi pair labelling (Claude Haiku only, D-60) as a detached process. Windows PC.
# Run:    powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\priced-in-kconfirm\scripts\kalshi_confirm\labels\launch_haiku.ps1
# Resumable: after a stop or a reboot run the same line again; labelled pairs are skipped. A lock file stops a
# second copy. On a usage limit it sleeps 30 minutes and tries again (72 hours of waiting at most).
# It draws on the Claude subscription.

$repo = "E:\priced-in-pc\priced-in-kconfirm"
$py = "E:\priced-in-pc\priced-in\.venv\Scripts\pythonw.exe"
$script = "$repo\scripts\kalshi_confirm\labels\run_haiku_kalshi.py"

if (-not (Test-Path $py)) { Write-Host "STOP: python not found at $py"; exit 1 }
if (Test-Path "E:\priced-in-pc\kalshi_labels_haiku_done.json") { Write-Host "Already done: kalshi_labels_haiku_done.json exists"; exit 0 }

$p = Start-Process -FilePath $py -ArgumentList "-I", "-B", "-X", "utf8", $script -WorkingDirectory $repo -PassThru
Write-Host "Started. Launcher PID $($p.Id). The runner's own PID is in E:\priced-in-pc\kalshi_labels_progress_haiku.json"
