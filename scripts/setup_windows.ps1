# Windows (RTX 3080) setup for forecaster training. Written on the Mac; run and corrected on the PC (29 Nov 2026).
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -DbPath .\pm.db [-PullModels] [-CudaTag cu134]
#
# What it does, in order (stops at the first hard failure):
#   1. checks git, Python 3.12 (py launcher), the NVIDIA driver (nvidia-smi), Ollama and the cache variables;
#   2. creates .venv with Python 3.12 (reuses it if present) and upgrades pip;
#   3. installs CUDA PyTorch from the official wheel index, then the repo with [dev,train], then re-checks CUDA;
#   4. installs bitsandbytes and runs a 4-bit CUDA matmul test; on failure prints the WSL fallback;
#   5. verifies pm.db's SHA-256 if -DbPath is given (copies nothing, writes nothing to it);
#   6. optionally pulls the -Models into Ollama for LLM traces (-PullModels);
#   7. runs pytest, including the tiny-cpu SFT and GRPO smoke tests that skip without torch.
# It changes no system settings and installs nothing outside .venv except Ollama models (opt-in).
# Set HF_HOME, PIP_CACHE_DIR and OLLAMA_MODELS yourself first (docs/WINDOWS_SETUP.md), or caches land on C:.

param(
    [string]$DbPath = "",
    [string]$CudaTag = "cu134",          # newest PyTorch CUDA tag <= the CUDA version nvidia-smi reports
    [string[]]$Models = @("qwen3:8b"),   # add qwen3:1.7b / qwen3:4b if needed
    [switch]$PullModels,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$ExpectedDb = "1add9857231e88d4a045a86ad362a73c11d434c39d2d476ed58e62aea8be8bf5"
$CudaCheck = "import torch; assert torch.cuda.is_available(), 'CUDA not available to torch (CPU-only wheel?)'; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), 'bf16', torch.cuda.is_bf16_supported())"

function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "FAILED: $msg" -ForegroundColor Red; exit 1 }
function Run($exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { Fail "$exe $($argv -join ' ') (exit $LASTEXITCODE)" }
}

Step "1. Prerequisites"
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "git not found: winget install --id Git.Git -e" }
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { Fail "py launcher not found: winget install --id Python.Python.3.12 -e" }
& py -3.12 --version
if ($LASTEXITCODE -ne 0) { Fail "Python 3.12 not installed (py -3.12): winget install --id Python.Python.3.12 -e (3.13+ may lack wheels for bitsandbytes)" }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail "nvidia-smi not found: install the current NVIDIA Game Ready or Studio driver" }
Run nvidia-smi @("--query-gpu=name,memory.total,driver_version", "--format=csv")
# A shell opened before the variables were set does not see them: read the user-level values.
foreach ($v in "HF_HOME", "PIP_CACHE_DIR", "OLLAMA_MODELS") {
    $val = [Environment]::GetEnvironmentVariable($v, "User")
    if ($val) { Set-Item "env:$v" $val; Write-Host "$v=$val" }
    else { Write-Host "$v is not set: its cache goes to C: (see docs/WINDOWS_SETUP.md)" -ForegroundColor Yellow }
}
# winget does not refresh PATH in an open shell, so also look in Ollama's default install folder.
$Ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $Ollama -and (Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe")) { $Ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" }
if ($Ollama) { & $Ollama --version } else { Write-Host "Ollama not found: winget install --id Ollama.Ollama -e (needed only for LLM traces)" -ForegroundColor Yellow }
Write-Host "branch: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"

Step "2. Virtual environment (.venv, Python 3.12)"
if (-not (Test-Path ".venv\Scripts\python.exe")) { Run py @("-3.12", "-m", "venv", ".venv") }
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
Run $Py @("-m", "pip", "install", "--upgrade", "pip")

Step "3. CUDA PyTorch ($CudaTag), then the repo with [dev,train]"
Run $Py @("-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/$CudaTag")
Run $Py @("-c", $CudaCheck)
Run $Py @("-m", "pip", "install", "-e", ".[dev,train]")
# Re-check: a dependency that needs a newer torch than the CUDA index has would pull the CPU-only wheel from PyPI.
Run $Py @("-c", $CudaCheck)

Step "4. bitsandbytes (4-bit QLoRA for the rtx3080 and rtx3080-safe presets)"
& $Py -m pip install "bitsandbytes>=0.45"
$BnbOk = $false
if ($LASTEXITCODE -eq 0) {
    & $Py -c @"
import torch, bitsandbytes as bnb
lin = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.bfloat16, quant_type='nf4').cuda()
x = torch.randn(8, 64, device='cuda', dtype=torch.bfloat16)
y = lin(x); torch.cuda.synchronize()
assert y.shape == (8, 64) and torch.isfinite(y).all()
print('bitsandbytes', bnb.__version__, '4-bit CUDA matmul OK')
"@
    $BnbOk = ($LASTEXITCODE -eq 0)
}
if (-not $BnbOk) {
    Write-Host @"
bitsandbytes 4-bit test FAILED on native Windows (it passed with 0.50.2 on the RTX 3080 PC). Options:
  a) Use the rtx3080-1.7b preset (bf16 LoRA, no bitsandbytes) for the first run.
  b) WSL2 fallback for the 8B QLoRA run (see docs/WINDOWS_SETUP.md, section 'WSL fallback'):
       wsl --install -d Ubuntu-24.04     (one-time; needs admin and a reboot: do it yourself)
       then, inside Ubuntu: clone the repo, python3.12 -m venv .venv, pip install -e ".[dev,train]"
"@ -ForegroundColor Yellow
}

Step "5. pm.db"
if ($DbPath) {
    if (-not (Test-Path $DbPath)) { Fail "pm.db not found at $DbPath" }
    $h = (Get-FileHash -Algorithm SHA256 $DbPath).Hash.ToLower()
    if ($h -ne $ExpectedDb) { Fail "pm.db SHA-256 $h does not match $ExpectedDb" }
    Write-Host "pm.db SHA-256 OK ($($h.Substring(0,8))...$($h.Substring($h.Length-5)))"
} else { Write-Host "skipped (pass -DbPath .\pm.db to verify it)" -ForegroundColor Yellow }

Step "6. Ollama models (LLM traces)"
if ($PullModels -and $Ollama) {
    foreach ($m in $Models) { Run $Ollama @("pull", $m) }
    & $Ollama list
} else { Write-Host "skipped (pass -PullModels; needs Ollama running: if 'ollama list' fails, run 'ollama serve')" }

Step "7. Tests"
if (-not $SkipTests) {
    $env:IMPLIED_OFFLINE = ""   # the training smoke tests download a tiny model from the Hugging Face hub
    Run $Py @("-m", "pytest", "-q", "-rs")
    Run $Py @("-m", "pytest", "tests/test_train_presets.py", "-v", "-rs")
} else { Write-Host "skipped" }

Write-Host "`nDone. bitsandbytes 4-bit: $BnbOk. Next: the 'first hour' checklist in docs/WINDOWS_SETUP.md." -ForegroundColor Green
