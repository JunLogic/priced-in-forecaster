# Starts the Kalshi TRAINING pair labelling (Claude Haiku, PR 5 prompt unchanged) as two detached workers. Windows PC.
# Copy of scripts\kalshi_confirm\labels\launch_haiku.ps1 pointed at this worktree (Prompt 21).
# Run:    powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\priced-in-ktrain\scripts\kalshi_train\labels\launch_haiku_ktrain.ps1
# Resumable: after a stop or a reboot run the same line again; labelled pairs are skipped. A lock file per worker stops
# a second copy of that worker. On a usage limit a worker sleeps 30 minutes and tries again (72 hours of waiting at
# most). The second worker to finish joins the halves, writes E:\priced-in-pc\ktrain_labels_done.json and runs the merge.
# It draws on the Claude subscription.

$repo = "E:\priced-in-pc\priced-in-ktrain"
$py = "E:\priced-in-pc\priced-in\.venv\Scripts\pythonw.exe"
$script = "$repo\scripts\kalshi_train\labels\run_haiku_ktrain.py"

if (-not (Test-Path $py)) { Write-Host "STOP: python not found at $py"; exit 1 }
if (Test-Path "E:\priced-in-pc\ktrain_labels_done.json") { Write-Host "Already done: ktrain_labels_done.json exists"; exit 0 }

$env:CUDA_VISIBLE_DEVICES = ""
foreach ($k in 0, 1) {
    $p = Start-Process -FilePath $py -ArgumentList "-I", "-B", "-X", "utf8", $script, "--worker", $k -WorkingDirectory $repo -PassThru
    Write-Host "Started worker $k. Launcher PID $($p.Id). The worker's own PID is in E:\priced-in-pc\ktrain_labels_progress_w$k.json"
}
