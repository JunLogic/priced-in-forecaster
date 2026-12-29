[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Snapshot,
    [string]$M5Bank = 'E:\priced-in-pc\priced-in-m3\runs\method\bank\20261212T082147Z',
    [string]$Tag = ('smoke74-' + [DateTimeOffset]::UtcNow.ToString('yyyyMMddTHHmmssZ')),
    [string]$SonnetModel = 'claude-sonnet-5-5',
    [string]$LocalModel = 'qwen3:8b',
    [switch]$SkipSingle,
    [switch]$DryRun
)
# Equal-tools live smoke (D-90 item 5, SMOKE). Fresh live Kalshi bank -> 6 hidden_price tasks disjoint from every pilot
# candidate, the M5 bank and the base-rate refusal set -> 1 Sonnet task, then the same 5 tasks in B (Sonnet, comparison
# arm) and G0 (qwen3:8b via the running ollama, inference only), same registered news snapshot. Then leak-scan, L1 and
# hidden_price scoring per arm. Headless Claude runs: at most 1 + 5 (no repair). hidden_price must run within 2 h of the
# bank's as_of (D-88.4), so the bank is pulled here, right before the runs.
$ErrorActionPreference = 'Stop'
$repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
$root = Join-Path $repo "runs\method\$Tag"
$banks = Join-Path $root 'banks'
$smoke = Join-Path $root 'smoke_bank'
$common = @('--root', $root, '--no-repair', '--arm', 'comparison', '--news-snapshot', $Snapshot)
if ($Tag -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]*$') { throw 'Invalid tag' }
if ($DryRun) {
    Write-Output "Root: $root"
    Write-Output "1. Live Kalshi pull -> hidden_price bank in $banks (no model call)"
    Write-Output "2. Cut 6 tasks disjoint from pilot candidates, M5 ($M5Bank) and the refusal set -> $smoke"
    Write-Output "3. B single: $SonnetModel, 1 task, max-runs 1, snapshot $Snapshot"
    Write-Output "4. B pair: $SonnetModel, 5 tasks, max-runs 5; G0 pair: $LocalModel via http://127.0.0.1:11434, same 5 tasks"
    Write-Output "5. leak-scan + check (L1) + score --mode hidden_price per batch"
    exit 0
}
if ([DateTimeOffset]::UtcNow -lt [DateTimeOffset]::Parse('2026-12-15T03:15:00+11:00')) { throw 'Claude calls blocked before 15 Dec 03:15 AEDT' }
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = Join-Path $repo 'src'
Push-Location $repo
try {
    New-Item -ItemType Directory -Force $banks | Out-Null
    $pull = & $py -m implied.method sample --out $banks --chain (Join-Path $root 'chain\snapshots.jsonl') --n-hidden 40 --n-stale 0 --n-forecast 0 --no-stale | Out-String | ConvertFrom-Json
    if ($LASTEXITCODE -or !$pull.ok) { throw 'Live bank pull failed' }
    $cut = & $py (Join-Path $PSScriptRoot 'smoke_disjoint_bank.py') $pull.out $smoke --n 6 --m5 $M5Bank | Out-String | ConvertFrom-Json
    if ($LASTEXITCODE -or !$cut.ok) { throw 'Disjoint cut failed' }
    $ids = @($cut.task_ids)
    $single = $ids[0]; $pair = $ids[1..5]
    Set-Content -Encoding utf8 (Join-Path $root 'task_ids.json') ($cut | ConvertTo-Json -Depth 5)
    $batches = @()
    if (!$SkipSingle) {
        & $py -m implied.method run --batch "$Tag-sonnet1" --tasks $smoke --task-ids $single --max-runs 1 --model $SonnetModel --effort high --max-turns 30 --timeout 600 @common
        if ($LASTEXITCODE) { Write-Warning "Single Sonnet run exit $LASTEXITCODE" }
        $batches += "$Tag-sonnet1"
    }
    $g0 = Start-Job -ScriptBlock {
        param($py, $repo, $tag, $smoke, $pair, $model, $common)
        $env:CUDA_VISIBLE_DEVICES = '-1'; $env:PYTHONPATH = Join-Path $repo 'src'; Set-Location $repo
        & $py -m implied.method run-local --batch "$tag-g0" --tasks $smoke --task-ids @pair --max-runs 5 --model $model --api ollama --base-url http://127.0.0.1:11434 @common 2>&1
        "G0 exit $LASTEXITCODE"
    } -ArgumentList $py, $repo, $Tag, $smoke, $pair, $LocalModel, $common
    & $py -m implied.method run --batch "$Tag-b" --tasks $smoke --task-ids @pair --max-runs 5 --model $SonnetModel --effort high --max-turns 30 --timeout 600 @common
    if ($LASTEXITCODE) { Write-Warning "B pair exit $LASTEXITCODE" }
    Receive-Job -Wait $g0 | Out-File -Encoding utf8 (Join-Path $root 'g0_console.log')
    $batches += "$Tag-b", "$Tag-g0"
    foreach ($b in $batches) {
        $dir = Join-Path $root $b
        if (!(Test-Path (Join-Path $dir 'records.jsonl'))) { Write-Warning "$b has no records"; continue }
        & $py -m implied.method leak-scan $dir --targets $smoke --out (Join-Path $dir 'leaks.json')
        & $py -m implied.method check (Join-Path $dir 'records.jsonl') --tasks $smoke --runs $dir --out (Join-Path $dir 'l1.json')
        & $py -m implied.method score --mode hidden_price --records (Join-Path $dir 'records.jsonl') --targets $smoke --leaks (Join-Path $dir 'leaks.json') --batches $dir --out (Join-Path $dir 'score.json')
    }
    Write-Output (@{ root = $root; bank = $pull.out; smoke_bank = $smoke; single = $single; pair = $pair } | ConvertTo-Json)
} finally { Pop-Location }
