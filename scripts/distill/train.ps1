<#
 First real distillation run: Qwen3-1.7B, LoRA, soft-label (value head), target_source realised_t7.

 ONLY WHEN ARJUN'S GPU IS FREE. Nothing here has been run on the GPU. Do not start it while the local model, Ollama or
 any other CUDA job holds the card (the run needs about 8.5 GiB free of the RTX 3080's 10 GiB).

 Machine: Arjun's Windows PC. Folder: E:\priced-in-pc\priced-in-distill  (branch distill).
 Prerequisites (CPU, any time):
   A. Prompt 21's TRAIN and TUNE clue-only contexts exist (contexts_train.json, contexts_tune.json: the
      implied.confirm.contexts.build_rows output of the kalshi-train tasks and labels_merged).
   B. The dataset is built:
        $env:CUDA_VISIBLE_DEVICES = ''
        E:\priced-in-pc\priced-in\.venv\Scripts\python.exe -I scripts\distill\build_dataset.py `
          --contexts-train <contexts_train.json> --contexts-tune <contexts_tune.json> `
          --b-fit eval\signal_confirm\b_fit.json --kalshi-db E:\priced-in-pc\kalshi.db --out runs\distill\dataset.jsonl
      (hash kalshi.db before and after: 552FBEE6CB1F8400A6B0D66E5150ABC504C5765191D9C835B0C832967AB65106)
   C. Token check on TRAIN rows (CPU):  ... train.py stats --data runs\distill\dataset.jsonl   -> max must be <= 4096.

 Usage:   .\scripts\distill\train.ps1 -GpuIsFree            # real run
          .\scripts\distill\train.ps1 -DryRun               # print the checks and the command, run nothing
 Resume after a crash or reboot: run the same command again; the supervisor continues from the latest checkpoint
 (every 50 steps) in -Out. A finished run has <Out>\done.json and <Out>\run_manifest.json.
#>
param(
    [switch]$GpuIsFree,
    [switch]$DryRun,
    [string]$Data = "runs\distill\dataset.jsonl",
    [string]$Out = "runs\distill\v1_17b_soft_realised",
    [double]$MinFreeGiB = 8.5,
    [string]$Repo = "E:\priced-in-pc\priced-in-distill"   # qwen_train1: the checkout whose src/ and train.py run
)
$ErrorActionPreference = "Stop"
$Py = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"
Set-Location $Repo
$env:PYTHONPATH = "$Repo\src"
$env:HF_HOME = "E:\priced-in-pc\hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONUTF8 = "1"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue   # the GPU is wanted here (CPU runs set it empty)

# the exact command of the first real run (the supervisor writes UTF-8 logs and restarts from checkpoints)
$Cmd = @("-B", "scripts\distill\train.py", "supervise",
         "--model", "Qwen/Qwen3-1.7B", "--data", $Data, "--out", $Out,
         "--target-mode", "soft", "--target-source", "realised_t7",
         "--seed", "0", "--lora-r", "16", "--lr", "1e-4", "--head-lr", "1e-3", "--epochs", "2",
         "--micro-batch", "1", "--grad-accum", "16", "--warmup-steps", "10", "--save-every", "50",
         "--max-prompt-tokens", "4096", "--min-free-gib", "$MinFreeGiB")
Write-Host "command: $Py $($Cmd -join ' ')"

# VRAM pre-check (also repeated inside train.py): free memory on GPU 0, and nothing else holding the card
$free = $null
try { $free = [double](& nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) / 1024 } catch { }
if ($null -eq $free) { Write-Host "nvidia-smi gave no answer: no GPU visible" ; if (-not $DryRun) { exit 2 } }
else {
    Write-Host ("free VRAM: {0:N2} GiB (need {1} GiB)" -f $free, $MinFreeGiB)
    if (($free -lt $MinFreeGiB) -and (-not $DryRun)) {
        Write-Host "STOP: the GPU is in use. Close the other GPU user first, then run this again."; exit 2
    }
}
try { $ps = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/ps" -TimeoutSec 3
      if ($ps.models.Count -gt 0) { Write-Host "STOP: Ollama holds $($ps.models.name -join ', '); run 'ollama stop <model>'"; if (-not $DryRun) { exit 2 } } } catch { }
if (-not (Test-Path $Data)) { Write-Host "STOP: $Data does not exist (build it first, see the header)"; if (-not $DryRun) { exit 2 } }
if ($DryRun) { Write-Host "dry run: nothing started"; exit 0 }
if (-not $GpuIsFree) { Write-Host "STOP: pass -GpuIsFree to confirm that Arjun's GPU is free"; exit 2 }

& $Py @Cmd
$code = $LASTEXITCODE
Write-Host "supervisor exit code: $code"
if ((Test-Path "$Out\done.json")) { Write-Host "done: $Out\run_manifest.json"; exit 0 }
exit $code
