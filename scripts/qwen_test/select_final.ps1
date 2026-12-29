<#
 Prompt 58: the final TUNE selection (D-73), after every candidate has a committed report or a committed not_run.json.
 Reads the five committed reports (C1: eval\qwen_train1\c1_tune_eval.json; C2..C5: eval\qwen_select\<id>_tune_eval.json
 or <id>_not_run.json), applies the registered rule (scripts\qwen_test\select_final.py -> implied.qwen_test.select) and
 writes eval\qwen_test\selection.json once, logged in eval\qwen_train1\tune_looks.log, then commits both. Reads no truth.
 CPU only. Machine: Arjun's PC. Folder: E:\priced-in-pc\priced-in-sel.

   .\scripts\qwen_test\select_final.ps1 -Cleared <full 40-character SHA> -DryRun   # prints the selection; writes nothing
   .\scripts\qwen_test\select_final.ps1 -Cleared <full 40-character SHA>
 -Cleared is required (also for -DryRun): the commit an independent review cleared, with no code change since (S2). The
 selection runs once: it refuses when the looks log already holds selection_written.
 Exit: 0 OK, 2 refused (a report or not_run.json missing or uncommitted, HEAD not pushed, the looks log not committed or
 not holding exactly one truth read and one evaluate per evaluated candidate, a hash chain broken, the rule refused).
 D-78: the v1.2 Kalshi transfer may run only after selection.json is committed.
#>
param([string]$Cleared = "", [switch]$DryRun, [string]$Repo = "E:\priced-in-pc\priced-in-sel", [string]$C1Root = "E:\priced-in-pc\priced-in-ddata")
$ErrorActionPreference = "Stop"
$Py = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"
Set-Location $Repo
$env:PYTHONPATH = "$Repo\src"
$env:PYTHONUTF8 = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"   # NOT empty: an empty value does not hide the GPU on Windows
$a = @("-B", "scripts\qwen_test\select_final.py", "--c1-root", $C1Root, "--cleared", $Cleared)
if ($DryRun) { $a += "--dry-run" }
$ErrorActionPreference = "Continue"
& $Py @a
$code = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($code -ne 0) { Write-Host "REFUSED (exit $code): nothing written"; exit 2 }
if ($DryRun) { Write-Host "dry run: nothing written, logged or committed"; exit 0 }
$files = @("eval\qwen_test\selection.json", "eval\qwen_train1\tune_looks.log")
& git add -- @files
& git commit -m "Qwen TUNE selection (D-73; TUNE, model selection, not a test)" -- @files
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: git commit failed"; exit 3 }
Write-Host "Push: git push origin qwen-select"
exit 0
