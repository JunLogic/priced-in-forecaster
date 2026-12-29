<#
 qwen_train1 (Prompt 31 STEP 2): the K = 3 event-fold OOF runs for lambda (D-71, D-73 C1: fold_seed 0), the C1 command of
 scripts\distill\train.ps1 plus --fold k --folds 3 --fold-seed 0, one after another. Waits for the main run's done.json.
 GPU gate before each fold (Arjun, 7 Dec): no other compute process holding memory and free >= 8192 MiB; else wait
 15 min, give up after 6 h. Resume: run again; a fold with done.json is skipped, an unfinished one resumes.
#>
param([string]$Repo = "E:\priced-in-pc\priced-in-ddata",
      [string]$Data = "E:\priced-in-pc\priced-in-ddata\runs\distill_data\dataset.jsonl",
      [string]$Main = "E:\priced-in-pc\priced-in-ddata\runs\distill_data\v1_17b_soft_realised")
$ErrorActionPreference = "Stop"
$Py = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"
Set-Location $Repo
$env:PYTHONPATH = "$Repo\src"; $env:HF_HOME = "E:\priced-in-pc\hf-cache"; $env:HF_HUB_OFFLINE = "1"; $env:PYTHONUTF8 = "1"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
function Test-Gate {
    $free = [int](& nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
    $busy = @(& nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | Where-Object { $_ -notmatch "\[N/A\]" })
    Write-Host ("{0} gate: free {1} MiB, other compute processes holding memory: {2}" -f (Get-Date -Format "HH:mm:ss"), $free, $busy.Count)
    return (($busy.Count -eq 0) -and ($free -ge 8192))
}
while (-not (Test-Path "$Main\done.json")) {
    if (Test-Path "$Main\supervisor.json") { Write-Host "STOP: main run ended without done.json"; exit 3 }
    Start-Sleep -Seconds 60
}
foreach ($k in 0, 1, 2) {
    $Out = "$Main`_oof$k"
    if (Test-Path "$Out\done.json") { Write-Host "fold $k already done"; continue }
    $t0 = Get-Date
    while (-not (Test-Gate)) {
        if (((Get-Date) - $t0).TotalHours -ge 6) { Write-Host "STOP: GPU gate not passed for 6 h (fold $k)"; exit 2 }
        Start-Sleep -Seconds 900
    }
    $Cmd = @("-B", "scripts\distill\train.py", "supervise",
             "--model", "Qwen/Qwen3-1.7B", "--data", $Data, "--out", $Out,
             "--target-mode", "soft", "--target-source", "realised_t7",
             "--seed", "0", "--lora-r", "16", "--lr", "1e-4", "--head-lr", "1e-3", "--epochs", "2",
             "--micro-batch", "1", "--grad-accum", "16", "--warmup-steps", "10", "--save-every", "50",
             "--max-prompt-tokens", "4096", "--min-free-gib", "8",
             "--fold", "$k", "--folds", "3", "--fold-seed", "0")
    Write-Host "fold ${k}: $Py $($Cmd -join ' ')"
    & $Py @Cmd
    $code = $LASTEXITCODE
    Write-Host "fold $k supervisor exit $code"
    if (-not (Test-Path "$Out\done.json")) { Write-Host "STOP: fold $k did not finish"; exit $code }
}
Write-Host "all folds done"
exit 0
