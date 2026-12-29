# Starts the Haiku teacher-forecast pipeline (Prompt 22) detached. Windows PC. Draws on the Claude subscription.
# Run:    powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\priced-in-teacher\scripts\teacher\launch_teacher.ps1
# The pipeline waits for ktrain_labels_done.json + labels_merged.json (checks every 15 min, up to 10 h), builds the
# TRAIN+TUNE contexts, runs one smoke batch, then chains HP and HP0 (HP0 starts only after teacher_done_HP.json exists),
# exports per-task records, describes them, and checks the database hashes once at the end.
# Resumable: after a stop or a reboot run the same line again; every stage skips what is already done. A lock file stops
# a second copy. A usage limit is slept out for 30 minutes and the call repeated.

$repo = "E:\priced-in-pc\priced-in-teacher"
$py = "E:\priced-in-pc\priced-in\.venv\Scripts\pythonw.exe"
$script = "$repo\scripts\teacher\run_teacher.py"

if (-not (Test-Path $py)) { Write-Host "STOP: python not found at $py"; exit 1 }
if ((Test-Path "E:\priced-in-pc\teacher_done_HP.json") -and (Test-Path "E:\priced-in-pc\teacher_done_HP0.json")) { Write-Host "Already done: both teacher done markers exist"; exit 0 }

$env:CUDA_VISIBLE_DEVICES = "-1"
$p = Start-Process -FilePath $py -ArgumentList "-I", "-B", "-X", "utf8", $script, "--pipeline" -WorkingDirectory $repo -PassThru
Write-Host "Started the teacher pipeline. Launcher PID $($p.Id). Status: E:\priced-in-pc\teacher_pipeline_status.json (its own PID); progress: teacher_progress_HP.json / teacher_progress_HP0.json; log: $repo\runs\teacher\teacher.log"
