# Starts the Kalshi confirmation forecast worker (Claude Haiku, HP and HP0) as a detached process. Windows PC.
# NOT TO BE RUN BEFORE THE FREEZE: the worker refuses without docs/build/SIGNAL_CONFIRM_FREEZE.md committed on its own,
# eval/signal_confirm/smoke.json and eval/signal_confirm/b_fit.json. PR 6 built it; Prompt 17 points it at the signal-confirm worktree (priced-in-confirm).
# Run:    powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\priced-in-confirm\scripts\kalshi_confirm\launch_forecast.ps1
# Resumable: after a stop or a reboot run the same line again; finished batches are not repeated. A lock file stops a
# second copy. On a usage limit it sleeps 30 minutes and repeats the call. It draws on the Claude subscription.

$repo = "E:\priced-in-pc\priced-in-confirm"
$py = "E:\priced-in-pc\priced-in\.venv\Scripts\pythonw.exe"
$script = "$repo\scripts\kalshi_confirm\run_forecast.py"

if (-not (Test-Path $py)) { Write-Host "STOP: python not found at $py"; exit 1 }
if (Test-Path "E:\priced-in-pc\signal_confirm_done.json") { Write-Host "Already done: signal_confirm_done.json exists"; exit 0 }

$p = Start-Process -FilePath $py -ArgumentList "-I", "-B", "-X", "utf8", $script -WorkingDirectory $repo -PassThru
Write-Host "Started. Launcher PID $($p.Id). Progress: E:\priced-in-pc\signal_confirm_progress.json; log: $repo\runs\signal_confirm\worker.log"
